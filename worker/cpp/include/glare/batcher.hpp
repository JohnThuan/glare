// Dynamic batcher: the core trick that makes one GPU serve many interviews.
//
// A GPU running a batch of 32 faces takes barely longer than a batch of 1, so we
// group requests from different candidates into one run. The trade-off is waiting:
// the first request in a batch waits for others to arrive. So we cap the wait:
//
//   pop_batch() returns as soon as EITHER
//     - max_batch items are waiting (GPU is busy, batch is full: go), OR
//     - max_wait has passed since the OLDEST item arrived (don't let anyone starve).
//
//   time ─────────────────────────────────────────────▶
//   req A arrives ┐
//   req B arrives │  wait ≤ max_wait (e.g. 5 ms)
//   req C arrives ┘──▶ run [A,B,C] together
//
// Same idea as NVIDIA Triton's dynamic batcher and vLLM's continuous batching.
// Also has a hard queue limit: past it, push() refuses and the caller replies
// "overloaded" right away (fail fast beats a 10-second timeout).
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

namespace glare {

template <typename T>
class Batcher {
 public:
  using Clock = std::chrono::steady_clock;

  Batcher(size_t max_batch, std::chrono::microseconds max_wait, size_t max_queue)
      : max_batch_(max_batch), max_wait_(max_wait), max_queue_(max_queue) {}

  // Returns false if the queue is full or shutting down (caller should reject).
  bool push(T item) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (closed_ || q_.size() >= max_queue_) return false;
      q_.push_back({std::move(item), Clock::now()});
    }
    cv_.notify_one();
    return true;
  }

  // Blocks until a batch is ready. Returns an empty vector only after close().
  // Each element comes with the time it was enqueued (to report queue latency).
  std::vector<std::pair<T, Clock::time_point>> pop_batch() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return {};
    const auto deadline = q_.front().second + max_wait_;
    cv_.wait_until(lk, deadline, [&] { return closed_ || q_.size() >= max_batch_; });
    std::vector<std::pair<T, Clock::time_point>> out;
    const size_t n = std::min(max_batch_, q_.size());
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      out.emplace_back(std::move(q_.front()));
      q_.pop_front();
    }
    return out;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return q_.size();
  }

 private:
  const size_t max_batch_;
  const std::chrono::microseconds max_wait_;
  const size_t max_queue_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::pair<T, Clock::time_point>> q_;
  bool closed_ = false;
};

}  // namespace glare
