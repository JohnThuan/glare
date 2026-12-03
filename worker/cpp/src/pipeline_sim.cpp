#include <chrono>
#include <cmath>
#include <thread>

#include "glare/pipeline.hpp"
#include "glare/protocol.hpp"

namespace glare {

void sim_embed(const float* chw, float* out) {
  // Sample every 73rd value (73 * 511 < 3*112*112), then L2-normalize.
  double norm = 0;
  for (int k = 0; k < kEmbedDim; ++k) {
    out[k] = chw[size_t(k) * 73];
    norm += double(out[k]) * out[k];
  }
  const float inv = norm > 0 ? float(1.0 / std::sqrt(norm)) : 0.f;
  for (int k = 0; k < kEmbedDim; ++k) out[k] *= inv;
}

void sim_embed_raw(const uint8_t* rgb, size_t n_bytes, float* out) {
  double norm = 0;
  for (int k = 0; k < kEmbedDim; ++k) {
    out[k] = n_bytes ? float(rgb[(size_t(k) * 7) % n_bytes]) - 127.5f : 0.f;
    norm += double(out[k]) * out[k];
  }
  const float inv = norm > 0 ? float(1.0 / std::sqrt(norm)) : 0.f;
  for (int k = 0; k < kEmbedDim; ++k) out[k] *= inv;
}

namespace {

class SimPipeline final : public Pipeline {
 public:
  explicit SimPipeline(SimOptions o) : o_(o) {}

  std::vector<float> run(const std::vector<PreItem>& items) override {
    const int n = int(items.size());
    constexpr size_t per = size_t(3) * kFaceSize * kFaceSize;
    std::vector<float> out(size_t(n) * kEmbedDim);
    if (!o_.gpu_preprocess) {
      tensor_.resize(per * n);
      preprocess_cpu(items.data(), n, tensor_.data());  // real work
    }
    // The accelerator: a GPU doesn't burn CPU while it computes, so sleep, don't spin.
    std::this_thread::sleep_for(std::chrono::microseconds(o_.base_us + o_.per_item_us * n));
    for (int i = 0; i < n; ++i) {
      float* dst = out.data() + size_t(i) * kEmbedDim;
      if (o_.gpu_preprocess)
        sim_embed_raw(items[i].rgb, size_t(items[i].w) * items[i].h * 3, dst);
      else
        sim_embed(tensor_.data() + per * i, dst);
    }
    return out;
  }

  std::string describe() const override {
    return "sim(base=" + std::to_string(o_.base_us) + "us, per_item=" + std::to_string(o_.per_item_us) +
           "us, preprocess=" + (o_.gpu_preprocess ? "gpu" : "cpu") + ")";
  }

 private:
  SimOptions o_;
  std::vector<float> tensor_;  // reused across batches: no allocation in steady state
};

}  // namespace

std::unique_ptr<Pipeline> make_sim_pipeline(const SimOptions& o) { return std::make_unique<SimPipeline>(o); }

}  // namespace glare
