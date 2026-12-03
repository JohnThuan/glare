// glare_worker: TCP inference server.
//
//   accept thread ──▶ one reader thread per connection ──push──▶ Batcher
//                                                                   │ pop_batch
//                       N pipeline threads (default 1 per GPU) ◀────┘
//                         run batch, write each response back on its own connection
//
// With --pipelines 2 on a GPU, two batches are in flight: while one is in the
// TensorRT engine the other is being packed and copied, which hides copy time.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "glare/batcher.hpp"
#include "glare/pipeline.hpp"
#include "glare/protocol.hpp"

using namespace glare;
using Clock = std::chrono::steady_clock;

namespace {

std::atomic<bool> g_stop{false};
int g_listen_fd = -1;

struct Conn {
  int fd;
  std::mutex write_mu;
  std::atomic<bool> alive{true};
  explicit Conn(int f) : fd(f) {}
  ~Conn() { ::close(fd); }

  bool send_all(const std::vector<uint8_t>& buf) {
    std::lock_guard<std::mutex> lk(write_mu);
    size_t off = 0;
    while (off < buf.size()) {
      ssize_t k = ::send(fd, buf.data() + off, buf.size() - off, MSG_NOSIGNAL);
      if (k <= 0) { alive = false; return false; }
      off += size_t(k);
    }
    return true;
  }
};

bool read_exact(int fd, uint8_t* p, size_t n) {
  while (n) {
    ssize_t k = ::recv(fd, p, n, 0);
    if (k <= 0) return false;
    p += k;
    n -= size_t(k);
  }
  return true;
}

struct Job {
  std::shared_ptr<Conn> conn;
  Request req;
};

struct Stats {
  std::atomic<uint64_t> requests{0}, batches{0}, rejected{0}, bad{0};
};

void reply_status(Conn& c, uint32_t id, Status s) {
  Response r;
  r.id = id;
  r.status = s;
  c.send_all(encode_response(r));
}

void reader(std::shared_ptr<Conn> conn, Batcher<Job>& batcher, Stats& st) {
  uint8_t hdr[kReqHeader];
  while (!g_stop && conn->alive) {
    if (!read_exact(conn->fd, hdr, kReqHeader)) break;
    Request req;
    uint32_t len;
    try {
      len = parse_request_header(hdr, req);
    } catch (const std::exception&) {
      st.bad++;
      break;  // framing is lost: drop the connection
    }
    req.rgb.resize(len);
    if (len && !read_exact(conn->fd, req.rgb.data(), len)) break;
    if (req.op == kPing) { reply_status(*conn, req.id, kOk); continue; }
    if (req.op != kEmbed || req.w == 0 || req.h == 0) { st.bad++; reply_status(*conn, req.id, kBadRequest); continue; }
    const uint32_t id = req.id;
    if (!batcher.push(Job{conn, std::move(req)})) { st.rejected++; reply_status(*conn, id, kOverloaded); }
  }
  conn->alive = false;
}

void pipeline_loop(Pipeline& pipe, Batcher<Job>& batcher, Stats& st) {
  std::vector<PreItem> items;
  while (true) {
    auto batch = batcher.pop_batch();
    if (batch.empty()) return;  // closed
    const auto t0 = Clock::now();
    items.clear();
    for (auto& [job, _] : batch) {
      PreItem it{job.req.rgb.data(), job.req.w, job.req.h, {}};
      std::memcpy(it.m, job.req.inv_affine, sizeof(it.m));
      items.push_back(it);
    }
    std::vector<float> emb;
    bool ok = true;
    try {
      emb = pipe.run(items);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "pipeline error: %s\n", e.what());
      ok = false;
    }
    const auto t1 = Clock::now();
    const uint32_t infer_us = uint32_t(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    for (size_t i = 0; i < batch.size(); ++i) {
      auto& [job, enq] = batch[i];
      Response r;
      r.id = job.req.id;
      r.status = ok ? kOk : kInternal;
      r.queue_us = uint32_t(std::chrono::duration_cast<std::chrono::microseconds>(t0 - enq).count());
      r.infer_us = infer_us;
      if (ok) r.embedding.assign(emb.begin() + i * kEmbedDim, emb.begin() + (i + 1) * kEmbedDim);
      if (job.conn->alive) job.conn->send_all(encode_response(r));
    }
    st.requests += batch.size();
    st.batches++;
  }
}

void on_signal(int) {
  g_stop = true;
  if (g_listen_fd >= 0) ::shutdown(g_listen_fd, SHUT_RDWR);
}

const char* arg(int argc, char** argv, const char* name, const char* def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return def;
}
bool flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (flag(argc, argv, "--help")) {
    std::puts(
        "glare_worker [--port 7070] [--backend sim|trt] [--max-batch 32] [--max-wait-us 2000]\n"
        "             [--max-queue 4096] [--pipelines 1]\n"
        "  sim: [--sim-base-us 1500] [--sim-per-item-us 120] [--sim-preprocess gpu|cpu]\n"
        "  trt: --onnx model.onnx | --engine model.plan  [--fp16] [--int8] [--device 0]");
    return 0;
  }
  const int port = std::atoi(arg(argc, argv, "--port", "7070"));
  const std::string backend = arg(argc, argv, "--backend", "sim");
  const int max_batch = std::atoi(arg(argc, argv, "--max-batch", "32"));
  const int max_wait_us = std::atoi(arg(argc, argv, "--max-wait-us", "2000"));
  const int max_queue = std::atoi(arg(argc, argv, "--max-queue", "4096"));
  const int n_pipes = std::max(1, std::atoi(arg(argc, argv, "--pipelines", "1")));

  std::vector<std::unique_ptr<Pipeline>> pipes;
  try {
    for (int i = 0; i < n_pipes; ++i) {
      if (backend == "sim") {
        SimOptions so;
        so.base_us = std::atoi(arg(argc, argv, "--sim-base-us", "1500"));
        so.per_item_us = std::atoi(arg(argc, argv, "--sim-per-item-us", "120"));
        so.gpu_preprocess = std::string(arg(argc, argv, "--sim-preprocess", "gpu")) == "gpu";
        pipes.push_back(make_sim_pipeline(so));
      } else if (backend == "trt") {
#ifdef GLARE_WITH_TENSORRT
        TrtOptions to;
        to.onnx_path = arg(argc, argv, "--onnx", "");
        to.engine_path = arg(argc, argv, "--engine", "");
        to.fp16 = flag(argc, argv, "--fp16");
        to.int8 = flag(argc, argv, "--int8");
        to.max_batch = max_batch;
        to.device = std::atoi(arg(argc, argv, "--device", "0"));
        pipes.push_back(make_trt_pipeline(to));
#else
        std::fprintf(stderr, "built without TensorRT; rebuild with -DGLARE_WITH_TENSORRT=ON\n");
        return 2;
#endif
      } else {
        std::fprintf(stderr, "unknown backend %s\n", backend.c_str());
        return 2;
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "startup failed: %s\n", e.what());
    return 1;
  }

  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  g_listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(g_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(uint16_t(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // only the local gateway talks to us
  if (const char* h = std::getenv("GLARE_WORKER_BIND_ANY"); h && *h == '1') addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (::bind(g_listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(g_listen_fd, 128) < 0) {
    std::perror("bind/listen");
    return 1;
  }

  Batcher<Job> batcher{size_t(max_batch), std::chrono::microseconds(max_wait_us), size_t(max_queue)};
  Stats st;
  std::vector<std::thread> workers;
  for (auto& p : pipes) workers.emplace_back(pipeline_loop, std::ref(*p), std::ref(batcher), std::ref(st));
  std::fprintf(stderr, "glare_worker on 127.0.0.1:%d  backend=%s x%d  max_batch=%d max_wait=%dus\n", port,
               pipes[0]->describe().c_str(), n_pipes, max_batch, max_wait_us);

  std::thread stats_thread([&] {
    uint64_t last_req = 0, last_b = 0;
    while (!g_stop) {
      std::this_thread::sleep_for(std::chrono::seconds(5));
      const uint64_t r = st.requests, b = st.batches;
      if (r != last_req)
        std::fprintf(stderr, "[stats] %.0f req/s, avg batch %.1f, queue %zu, rejected %llu\n", (r - last_req) / 5.0,
                     b > last_b ? double(r - last_req) / double(b - last_b) : 0.0, batcher.size(),
                     (unsigned long long)st.rejected.load());
      last_req = r;
      last_b = b;
    }
  });

  while (!g_stop) {
    int fd = ::accept(g_listen_fd, nullptr, nullptr);
    if (fd < 0) break;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));  // small responses: don't let Nagle delay them
    // Detached: a reader owns its connection and exits when the peer hangs up.
    std::thread(reader, std::make_shared<Conn>(fd), std::ref(batcher), std::ref(st)).detach();
  }
  g_stop = true;
  batcher.close();
  for (auto& t : workers) t.join();
  stats_thread.join();
  std::fprintf(stderr, "served %llu requests in %llu batches\n", (unsigned long long)st.requests.load(),
               (unsigned long long)st.batches.load());
  return 0;
}
