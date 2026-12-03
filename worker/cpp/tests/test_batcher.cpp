#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "check.hpp"
#include "glare/batcher.hpp"

using namespace glare;
using namespace std::chrono;
using Ms = duration<double, std::milli>;

int main() {
  // 1. A full batch goes immediately, without waiting for max_wait.
  {
    Batcher<int> b(4, milliseconds(200), 100);
    for (int i = 0; i < 4; ++i) CHECK(b.push(i));
    auto t = steady_clock::now();
    auto out = b.pop_batch();
    CHECK(out.size() == 4);
    CHECK(Ms(steady_clock::now() - t).count() < 50);
    for (int i = 0; i < 4; ++i) CHECK(out[i].first == i);  // FIFO order
  }
  // 2. A partial batch waits ~max_wait, measured from the OLDEST item, then goes.
  {
    Batcher<int> b(8, milliseconds(30), 100);
    auto t = steady_clock::now();
    b.push(1);
    auto out = b.pop_batch();
    double waited = Ms(steady_clock::now() - t).count();
    CHECK(out.size() == 1);
    CHECK(waited >= 28 && waited < 150);
  }
  // 3. Items arriving during the wait join the batch; batch closes when it fills.
  {
    Batcher<int> b(3, milliseconds(500), 100);
    std::thread prod([&] {
      for (int i = 0; i < 3; ++i) { b.push(i); std::this_thread::sleep_for(milliseconds(5)); }
    });
    auto t = steady_clock::now();
    auto out = b.pop_batch();
    prod.join();
    CHECK(out.size() == 3);
    CHECK(Ms(steady_clock::now() - t).count() < 200);  // didn't sit out the full 500 ms
  }
  // 4. Never more than max_batch per pop; leftovers stay queued.
  {
    Batcher<int> b(2, milliseconds(1), 100);
    for (int i = 0; i < 5; ++i) b.push(i);
    CHECK(b.pop_batch().size() == 2);
    CHECK(b.size() == 3);
  }
  // 5. Queue limit: refuse instead of growing forever.
  {
    Batcher<int> b(4, milliseconds(1), 3);
    CHECK(b.push(1) && b.push(2) && b.push(3));
    CHECK(!b.push(4));
  }
  // 6. close() wakes a blocked consumer with an empty batch and refuses new work.
  {
    Batcher<int> b(4, milliseconds(1), 10);
    std::atomic<bool> got{false};
    std::thread c([&] { got = b.pop_batch().empty(); });
    std::this_thread::sleep_for(milliseconds(20));
    b.close();
    c.join();
    CHECK(got);
    CHECK(!b.push(1));
  }
  // 7. Many producers, two consumers: every item comes out exactly once.
  {
    Batcher<int> b(16, microseconds(500), 1 << 20);
    constexpr int P = 4, N = 5000;
    std::atomic<long> sum{0}, count{0};
    std::vector<std::thread> cons;
    for (int k = 0; k < 2; ++k)
      cons.emplace_back([&] {
        while (true) {
          auto out = b.pop_batch();
          if (out.empty()) return;
          CHECK(out.size() <= 16);
          for (auto& [v, _] : out) { sum += v; count++; }
        }
      });
    std::vector<std::thread> prods;
    for (int p = 0; p < P; ++p)
      prods.emplace_back([&, p] { for (int i = 0; i < N; ++i) CHECK(b.push(p * N + i)); });
    for (auto& t : prods) t.join();
    while (count < P * N) std::this_thread::sleep_for(milliseconds(1));
    b.close();
    for (auto& t : cons) t.join();
    const long n = long(P) * N;
    CHECK(count == n);
    CHECK(sum == n * (n - 1) / 2);
  }
  std::puts("test_batcher: all passed");
}
