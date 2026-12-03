// CUDA version of preprocess_cpu: one thread per output pixel, one launch per batch.
//
// Layout: grid = (ceil(112*112 / 256), batch). blockIdx.y picks the face, each thread
// one of its 12,544 output pixels and writes all 3 channels. Reads are scattered
// (it's a warp, so neighbouring threads read neighbouring-ish source pixels) and go
// through the read-only cache via __ldg. Writes are fully coalesced: consecutive
// threads write consecutive addresses in each channel plane.
//
// Output can be FP16 directly when the engine runs in FP16, which halves the bytes
// written and skips a separate cast kernel.
//
// -DGLARE_STANDALONE_KERNEL compiles just the kernels (no host code), which is how
// the build is checked to PTX on machines without nvcc/a GPU, and how CuPy could load it.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef GLARE_FACE
#define GLARE_FACE 112
#endif

namespace {

__device__ __forceinline__ float tap(const uint8_t* __restrict__ img, int w, int h, int x, int y, int c) {
  if (x < 0 || y < 0 || x >= w || y >= h) return 0.f;
  return float(__ldg(img + ((size_t)y * w + x) * 3 + c));
}

__device__ __forceinline__ void store(float* p, float v) { *p = v; }
__device__ __forceinline__ void store(__half* p, float v) { *p = __float2half(v); }

template <typename OutT>
__device__ __forceinline__ void warp_normalize_px(const uint8_t* __restrict__ frames,
                                                  const uint64_t* __restrict__ offsets,
                                                  const int* __restrict__ dims, const float* __restrict__ mats,
                                                  OutT* __restrict__ out) {
  constexpr int S = GLARE_FACE, plane = S * S;
  const int face = blockIdx.y;
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= plane) return;
  const int x = p % S, y = p / S;

  const uint8_t* img = frames + offsets[face];
  const int w = dims[2 * face], h = dims[2 * face + 1];
  const float* m = mats + 6 * face;
  const float sx = m[0] * x + m[1] * y + m[2];
  const float sy = m[3] * x + m[4] * y + m[5];
  const int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
  const float fx = sx - x0, fy = sy - y0;
  const float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;

  OutT* dst = out + (size_t)face * 3 * plane;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float v = tap(img, w, h, x0, y0, c) * w00 + tap(img, w, h, x0 + 1, y0, c) * w10 +
                    tap(img, w, h, x0, y0 + 1, c) * w01 + tap(img, w, h, x0 + 1, y0 + 1, c) * w11;
    store(dst + c * plane + p, (v - 127.5f) * (1.f / 127.5f));
  }
}

}  // namespace

// extern "C" so CuPy can find them by name (C++ templates get mangled names).
extern "C" __global__ void glare_warp_normalize_f32(const uint8_t* frames, const uint64_t* offsets, const int* dims,
                                                    const float* mats, float* out) {
  warp_normalize_px(frames, offsets, dims, mats, out);
}

extern "C" __global__ void glare_warp_normalize_f16(const uint8_t* frames, const uint64_t* offsets, const int* dims,
                                                    const float* mats, __half* out) {
  warp_normalize_px(frames, offsets, dims, mats, out);
}

#ifndef GLARE_STANDALONE_KERNEL
#include "glare/preprocess.hpp"

namespace glare {

void preprocess_cuda(const uint8_t* frames, const uint64_t* offsets, const int* dims, const float* mats, void* out,
                     bool out_fp16, int n, void* stream) {
  if (n <= 0) return;
  constexpr int threads = 256;
  const dim3 grid((GLARE_FACE * GLARE_FACE + threads - 1) / threads, n);
  auto s = static_cast<cudaStream_t>(stream);
  if (out_fp16)
    glare_warp_normalize_f16<<<grid, threads, 0, s>>>(frames, offsets, dims, mats, static_cast<__half*>(out));
  else
    glare_warp_normalize_f32<<<grid, threads, 0, s>>>(frames, offsets, dims, mats, static_cast<float*>(out));
}

}  // namespace glare
#endif
