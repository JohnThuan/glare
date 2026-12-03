// A Pipeline turns a batch of (frame, alignment matrix) into a batch of embeddings.
//
//   SimPipeline:  real CPU preprocessing + a SIMULATED accelerator (sleeps for
//                 base + per_item * batch). Lets us measure the server, batcher and
//                 preprocessing on any machine, and is identical in the Python worker,
//                 so C++ vs Python compares runtimes, not hardware.
//   TrtPipeline:  pinned host staging -> one H2D copy -> fused CUDA preprocess kernel
//                 -> TensorRT engine -> D2H copy. Needs a GPU (GLARE_WITH_TENSORRT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "glare/preprocess.hpp"

namespace glare {

class Pipeline {
 public:
  virtual ~Pipeline() = default;
  // Returns n * kEmbedDim floats, row i = L2-normalized embedding of items[i].
  virtual std::vector<float> run(const std::vector<PreItem>& items) = 0;
  virtual std::string describe() const = 0;
};

struct SimOptions {
  int base_us = 1500;     // fixed cost per batch (kernel launches, copies)
  int per_item_us = 120;  // extra cost per face
  // true: preprocessing happens "on the GPU" (folded into the simulated time), like the
  // real TensorRT deployment, so a benchmark measures only the server runtime.
  // false: real CPU preprocessing (used by the parity tests).
  bool gpu_preprocess = true;
};

struct TrtOptions {
  std::string onnx_path;    // build an engine from this ONNX file...
  std::string engine_path;  // ...or load/save a serialized engine here
  bool fp16 = false;        // allow FP16 kernels
  bool int8 = false;        // allow INT8 (the ONNX must contain QDQ nodes: explicit quantization)
  int max_batch = 64;
  int max_frame_w = 256, max_frame_h = 256;
  int device = 0;
};

std::unique_ptr<Pipeline> make_sim_pipeline(const SimOptions& o);
#ifdef GLARE_WITH_TENSORRT
std::unique_ptr<Pipeline> make_trt_pipeline(const TrtOptions& o);
#endif

// Shared by SimPipeline and the Python worker's sim mode: a deterministic stand-in
// "embedding" computed from the preprocessed tensor, so the two workers can be
// checked against each other end to end.
void sim_embed(const float* chw, float* out);
// Stand-in when preprocessing is simulated: built from raw frame bytes instead.
void sim_embed_raw(const uint8_t* rgb, size_t n_bytes, float* out);

}  // namespace glare
