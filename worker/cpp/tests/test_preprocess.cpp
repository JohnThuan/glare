// Compares the C++ preprocessing against golden outputs produced by the Python
// reference (glare/align.py::warp_bilinear + ArcFace normalization). If this passes,
// the C++ worker, Python worker and research harness all see identical model inputs.
// On a GPU build it also checks the CUDA kernel against the same golden data.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "check.hpp"
#include "glare/preprocess.hpp"
#include "glare/protocol.hpp"

#ifdef GLARE_WITH_CUDA
#include <cuda_runtime.h>
#endif

using namespace glare;

int main() {
  std::ifstream f("tests/golden_preprocess.bin", std::ios::binary);
  if (!f) {
    std::puts("test_preprocess: golden file missing; run: python3 tests/make_golden.py");
    return 1;
  }
  auto rd = [&](void* p, size_t n) { f.read(static_cast<char*>(p), std::streamsize(n)); CHECK(bool(f)); };
  int32_t n;
  rd(&n, 4);
  std::vector<std::vector<uint8_t>> frames(n);
  std::vector<PreItem> items(n);
  for (int i = 0; i < n; ++i) {
    int32_t w, h;
    rd(&w, 4);
    rd(&h, 4);
    items[i].w = w;
    items[i].h = h;
    rd(items[i].m, 24);
    frames[i].resize(size_t(w) * h * 3);
    rd(frames[i].data(), frames[i].size());
    items[i].rgb = frames[i].data();
  }
  const size_t per = size_t(3) * kFaceSize * kFaceSize;
  std::vector<float> expect(per * n), got(per * n);
  rd(expect.data(), expect.size() * 4);

  preprocess_cpu(items.data(), n, got.data());
  double worst = 0;
  for (size_t k = 0; k < got.size(); ++k) worst = std::max(worst, double(std::fabs(got[k] - expect[k])));
  std::printf("cpu  vs python reference: max abs diff %.2e over %d faces\n", worst, n);
  CHECK(worst < 1e-4);

#ifdef GLARE_WITH_CUDA
  int devices = 0;
  if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0) {
    std::vector<uint64_t> offs(n);
    std::vector<int> dims(2 * n);
    std::vector<float> mats(6 * n);
    std::vector<uint8_t> packed;
    for (int i = 0; i < n; ++i) {
      offs[i] = packed.size();
      packed.insert(packed.end(), frames[i].begin(), frames[i].end());
      dims[2 * i] = items[i].w;
      dims[2 * i + 1] = items[i].h;
      for (int j = 0; j < 6; ++j) mats[6 * i + j] = items[i].m[j];
    }
    uint8_t* d_frames; uint64_t* d_offs; int* d_dims; float *d_mats, *d_out;
    cudaMalloc(&d_frames, packed.size()); cudaMalloc(&d_offs, n * 8); cudaMalloc(&d_dims, n * 8);
    cudaMalloc(&d_mats, n * 24); cudaMalloc(&d_out, per * n * 4);
    cudaMemcpy(d_frames, packed.data(), packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_offs, offs.data(), n * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dims, dims.data(), n * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mats, mats.data(), n * 24, cudaMemcpyHostToDevice);
    preprocess_cuda(d_frames, d_offs, d_dims, d_mats, d_out, false, n, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(got.data(), d_out, per * n * 4, cudaMemcpyDeviceToHost);
    worst = 0;
    for (size_t k = 0; k < got.size(); ++k) worst = std::max(worst, double(std::fabs(got[k] - expect[k])));
    std::printf("cuda vs python reference: max abs diff %.2e\n", worst);
    CHECK(worst < 1e-4);  // GPU floorf/FMA can differ in the last bits; never more
    cudaFree(d_frames); cudaFree(d_offs); cudaFree(d_dims); cudaFree(d_mats); cudaFree(d_out);
  } else {
    std::puts("no CUDA device: skipped GPU check");
  }
#endif
  std::puts("test_preprocess: all passed");
}
