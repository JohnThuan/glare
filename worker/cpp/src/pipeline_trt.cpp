// TensorRT pipeline (TensorRT 10 API). Built only with -DGLARE_WITH_TENSORRT=ON on a GPU box.
//
// Per batch:
//   1. pack all frames into ONE pinned host buffer (pinned = page-locked, so the copy
//      below is a true async DMA instead of a staged copy)
//   2. one cudaMemcpyAsync for frames + one each for offsets/dims/matrices
//   3. fused preprocess kernel writes the model input directly on the GPU
//   4. TensorRT enqueueV3 on the same stream (no host sync in between)
//   5. copy embeddings back, one sync
// Everything is allocated once at startup for max_batch: zero allocations per request.
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include "glare/pipeline.hpp"
#include "glare/protocol.hpp"

namespace glare {
namespace {

#define GLARE_CUDA(x)                                                                       \
  do {                                                                                      \
    cudaError_t e_ = (x);                                                                   \
    if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
  } while (0)

class Logger final : public nvinfer1::ILogger {
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING) std::fprintf(stderr, "[tensorrt] %s\n", msg);
  }
};
Logger g_logger;

template <typename T>
struct CudaFree { void operator()(T* p) const { cudaFree(p); } };
template <typename T>
struct HostFree { void operator()(T* p) const { cudaFreeHost(p); } };
template <typename T> using DevPtr = std::unique_ptr<T, CudaFree<T>>;
template <typename T> using PinPtr = std::unique_ptr<T, HostFree<T>>;

template <typename T> DevPtr<T> dev_alloc(size_t n) { T* p; GLARE_CUDA(cudaMalloc(&p, n * sizeof(T))); return DevPtr<T>(p); }
template <typename T> PinPtr<T> pin_alloc(size_t n) { T* p; GLARE_CUDA(cudaMallocHost(&p, n * sizeof(T))); return PinPtr<T>(p); }

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::string(std::istreambuf_iterator<char>(f), {});
}

std::string build_engine(const TrtOptions& o) {
  using namespace nvinfer1;
  std::unique_ptr<IBuilder> builder(createInferBuilder(g_logger));
  std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));  // explicit batch is the default in TRT 10
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, g_logger));
  if (!parser->parseFromFile(o.onnx_path.c_str(), int(ILogger::Severity::kWARNING)))
    throw std::runtime_error("failed to parse " + o.onnx_path);
  std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
  cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, size_t(1) << 30);
  cfg->setBuilderOptimizationLevel(2);  // default 3 tries more kernels; 2 builds with far less RAM on a laptop
  if (o.fp16) cfg->setFlag(BuilderFlag::kFP16);
  if (o.int8) cfg->setFlag(BuilderFlag::kINT8);  // QDQ nodes in the ONNX carry the scales: no calibrator needed
  IOptimizationProfile* prof = builder->createOptimizationProfile();
  const char* in = net->getInput(0)->getName();
  prof->setDimensions(in, OptProfileSelector::kMIN, Dims4{1, 3, kFaceSize, kFaceSize});
  prof->setDimensions(in, OptProfileSelector::kOPT, Dims4{std::max(1, o.max_batch / 2), 3, kFaceSize, kFaceSize});
  prof->setDimensions(in, OptProfileSelector::kMAX, Dims4{o.max_batch, 3, kFaceSize, kFaceSize});
  cfg->addOptimizationProfile(prof);
  std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*net, *cfg));
  if (!plan) throw std::runtime_error("TensorRT engine build failed");
  return std::string(static_cast<const char*>(plan->data()), plan->size());
}

class TrtPipeline final : public Pipeline {
 public:
  explicit TrtPipeline(TrtOptions o) : o_(std::move(o)) {
    GLARE_CUDA(cudaSetDevice(o_.device));
    std::string plan = o_.engine_path.empty() ? std::string() : read_file(o_.engine_path);
    if (plan.empty()) {
      if (o_.onnx_path.empty()) throw std::runtime_error("need --onnx or an existing --engine");
      std::fprintf(stderr, "building TensorRT engine from %s (fp16=%d int8=%d), this takes a minute...\n",
                   o_.onnx_path.c_str(), o_.fp16, o_.int8);
      plan = build_engine(o_);
      if (!o_.engine_path.empty()) std::ofstream(o_.engine_path, std::ios::binary).write(plan.data(), plan.size());
    }
    runtime_.reset(nvinfer1::createInferRuntime(g_logger));
    engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
    if (!engine_) throw std::runtime_error("failed to deserialize engine");
    ctx_.reset(engine_->createExecutionContext());
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
      const char* name = engine_->getIOTensorName(i);
      if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
        in_name_ = name;
        in_half_ = engine_->getTensorDataType(name) == nvinfer1::DataType::kHALF;
      } else {
        out_name_ = name;
        if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
          throw std::runtime_error("expected float embeddings out");
      }
    }
    const size_t B = o_.max_batch, frame_bytes = size_t(o_.max_frame_w) * o_.max_frame_h * 3;
    h_frames_ = pin_alloc<uint8_t>(B * frame_bytes);
    h_offsets_ = pin_alloc<uint64_t>(B);
    h_dims_ = pin_alloc<int>(2 * B);
    h_mats_ = pin_alloc<float>(6 * B);
    h_out_ = pin_alloc<float>(B * kEmbedDim);
    d_frames_ = dev_alloc<uint8_t>(B * frame_bytes);
    d_offsets_ = dev_alloc<uint64_t>(B);
    d_dims_ = dev_alloc<int>(2 * B);
    d_mats_ = dev_alloc<float>(6 * B);
    d_input_ = dev_alloc<uint8_t>(B * 3 * kFaceSize * kFaceSize * (in_half_ ? 2 : 4));
    d_out_ = dev_alloc<float>(B * kEmbedDim);
    GLARE_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  }

  ~TrtPipeline() override { cudaStreamDestroy(stream_); }

  std::vector<float> run(const std::vector<PreItem>& items) override {
    const int n = int(items.size());
    if (n > o_.max_batch) throw std::runtime_error("batch larger than engine max");
    uint64_t off = 0;
    for (int i = 0; i < n; ++i) {
      const PreItem& it = items[i];
      if (it.w > o_.max_frame_w || it.h > o_.max_frame_h) throw std::runtime_error("frame larger than max_frame");
      const size_t bytes = size_t(it.w) * it.h * 3;
      std::memcpy(h_frames_.get() + off, it.rgb, bytes);
      h_offsets_.get()[i] = off;
      h_dims_.get()[2 * i] = it.w;
      h_dims_.get()[2 * i + 1] = it.h;
      std::memcpy(h_mats_.get() + 6 * i, it.m, 6 * sizeof(float));
      off += bytes;
    }
    GLARE_CUDA(cudaMemcpyAsync(d_frames_.get(), h_frames_.get(), off, cudaMemcpyHostToDevice, stream_));
    GLARE_CUDA(cudaMemcpyAsync(d_offsets_.get(), h_offsets_.get(), n * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
    GLARE_CUDA(cudaMemcpyAsync(d_dims_.get(), h_dims_.get(), 2 * n * sizeof(int), cudaMemcpyHostToDevice, stream_));
    GLARE_CUDA(cudaMemcpyAsync(d_mats_.get(), h_mats_.get(), 6 * n * sizeof(float), cudaMemcpyHostToDevice, stream_));
    preprocess_cuda(d_frames_.get(), d_offsets_.get(), d_dims_.get(), d_mats_.get(), d_input_.get(), in_half_, n, stream_);
    GLARE_CUDA(cudaGetLastError());
    ctx_->setInputShape(in_name_.c_str(), nvinfer1::Dims4{n, 3, kFaceSize, kFaceSize});
    ctx_->setTensorAddress(in_name_.c_str(), d_input_.get());
    ctx_->setTensorAddress(out_name_.c_str(), d_out_.get());
    if (!ctx_->enqueueV3(stream_)) throw std::runtime_error("enqueueV3 failed");
    GLARE_CUDA(cudaMemcpyAsync(h_out_.get(), d_out_.get(), size_t(n) * kEmbedDim * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    GLARE_CUDA(cudaStreamSynchronize(stream_));
    std::vector<float> out(h_out_.get(), h_out_.get() + size_t(n) * kEmbedDim);
    for (int i = 0; i < n; ++i) {  // ArcFace outputs unnormalized vectors
      float* r = out.data() + size_t(i) * kEmbedDim;
      double s = 0;
      for (int k = 0; k < kEmbedDim; ++k) s += double(r[k]) * r[k];
      const float inv = s > 0 ? float(1.0 / std::sqrt(s)) : 0.f;
      for (int k = 0; k < kEmbedDim; ++k) r[k] *= inv;
    }
    return out;
  }

  std::string describe() const override {
    return std::string("tensorrt(") + (o_.int8 ? "int8" : o_.fp16 ? "fp16" : "fp32") +
           ", input " + (in_half_ ? "fp16" : "fp32") + ", max_batch=" + std::to_string(o_.max_batch) + ")";
  }

 private:
  TrtOptions o_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx_;
  std::string in_name_, out_name_;
  bool in_half_ = false;
  cudaStream_t stream_{};
  PinPtr<uint8_t> h_frames_;
  PinPtr<uint64_t> h_offsets_;
  PinPtr<int> h_dims_;
  PinPtr<float> h_mats_, h_out_;
  DevPtr<uint8_t> d_frames_, d_input_;
  DevPtr<uint64_t> d_offsets_;
  DevPtr<int> d_dims_;
  DevPtr<float> d_mats_, d_out_;
};

}  // namespace

std::unique_ptr<Pipeline> make_trt_pipeline(const TrtOptions& o) { return std::make_unique<TrtPipeline>(o); }

}  // namespace glare
