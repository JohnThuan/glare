// CPU preprocessing. Same math as the CUDA kernel and glare/align.py (tests check it).
//
// v1 was a direct transcription of the math: 286 us/face, 5.5x slower than OpenCV
// called from Python (52 us). Measured, not guessed. What v2 changes:
//   - fast path: when all 4 bilinear taps are inside the frame (nearly every pixel of
//     a face crop) read them straight from one base pointer, no bounds checks
//   - bilinear weights computed once per pixel and shared by the 3 channels
//   - row terms hoisted; per pixel it's one multiply-add per coordinate. (Stepping
//     incrementally with += drifted by 1e-3 over a row and broke parity with the
//     GPU/Python versions, so it's exact per pixel instead.)
//   - floor() replaced by an int cast plus a correction (std::floor is a libcall at -O2)
//   - multiply by 1/127.5 instead of dividing
#include <cmath>

#include "glare/preprocess.hpp"
#include "glare/protocol.hpp"

namespace glare {

namespace {

inline int fast_floor(float v) {
  const int i = int(v);
  return i - (v < float(i));  // int() truncates toward zero; fix up negatives
}

inline float tap(const PreItem& it, int x, int y, int c) {
  if (x < 0 || y < 0 || x >= it.w || y >= it.h) return 0.f;
  return float(it.rgb[(size_t(y) * it.w + x) * 3 + c]);
}

}  // namespace

void preprocess_cpu(const PreItem* items, int n, float* out) {
  constexpr int S = kFaceSize, plane = S * S;
  constexpr float kScale = 1.f / 127.5f;
  for (int i = 0; i < n; ++i) {
    const PreItem& it = items[i];
    const uint8_t* img = it.rgb;
    const int stride = it.w * 3;
    float* d0 = out + size_t(i) * 3 * plane;
    float* d1 = d0 + plane;
    float* d2 = d1 + plane;
    for (int y = 0; y < S; ++y) {
      const float bx = it.m[1] * y + it.m[2], by = it.m[4] * y + it.m[5];
      for (int x = 0; x < S; ++x) {
        const float sx = it.m[0] * x + bx, sy = it.m[3] * x + by;
        const int x0 = fast_floor(sx), y0 = fast_floor(sy);
        const float fx = sx - x0, fy = sy - y0;
        const float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        const int o = y * S + x;
        float v0, v1, v2;
        if (x0 >= 0 && y0 >= 0 && x0 + 1 < it.w && y0 + 1 < it.h) {
          const uint8_t* p = img + size_t(y0) * stride + x0 * 3;  // top-left tap
          const uint8_t* q = p + stride;                           // bottom-left tap
          v0 = p[0] * w00 + p[3] * w10 + q[0] * w01 + q[3] * w11;
          v1 = p[1] * w00 + p[4] * w10 + q[1] * w01 + q[4] * w11;
          v2 = p[2] * w00 + p[5] * w10 + q[2] * w01 + q[5] * w11;
        } else {  // border: rare, keep it simple
          v0 = tap(it, x0, y0, 0) * w00 + tap(it, x0 + 1, y0, 0) * w10 + tap(it, x0, y0 + 1, 0) * w01 + tap(it, x0 + 1, y0 + 1, 0) * w11;
          v1 = tap(it, x0, y0, 1) * w00 + tap(it, x0 + 1, y0, 1) * w10 + tap(it, x0, y0 + 1, 1) * w01 + tap(it, x0 + 1, y0 + 1, 1) * w11;
          v2 = tap(it, x0, y0, 2) * w00 + tap(it, x0 + 1, y0, 2) * w10 + tap(it, x0, y0 + 1, 2) * w01 + tap(it, x0 + 1, y0 + 1, 2) * w11;
        }
        d0[o] = (v0 - 127.5f) * kScale;
        d1[o] = (v1 - 127.5f) * kScale;
        d2[o] = (v2 - 127.5f) * kScale;
      }
    }
  }
}

}  // namespace glare
