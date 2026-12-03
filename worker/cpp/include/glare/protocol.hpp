// Wire protocol between the gateway and an inference worker (C++ or Python; both
// speak exactly this). Little-endian, fixed headers, one TCP connection carries many
// requests and responses can come back out of order (matched by id), so a slow batch
// never blocks the connection.
//
// Why not gRPC: one message type, and gRPC's C++ build is heavier than this whole
// worker. The cost is that we hand-roll framing, which is ~60 lines and tested.
//
//   Request  (44-byte header + w*h*3 bytes of RGB)
//     u32 magic 'GLR1' | u32 id | u8 op | u8 pad | u16 w | u16 h | u16 pad
//     f32[6] inverse affine (112x112 output pixel -> input pixel) | u32 payload_len
//   Response (24-byte header + dim floats)
//     u32 magic 'GLR1' | u32 id | u8 status | u8[3] pad | u32 queue_us | u32 infer_us | u32 dim
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace glare {

constexpr uint32_t kMagic = 0x31524C47;  // "GLR1"
constexpr int kFaceSize = 112;
constexpr int kEmbedDim = 512;
constexpr size_t kReqHeader = 44;
constexpr size_t kRespHeader = 24;
constexpr uint32_t kMaxPayload = 640 * 640 * 3;  // refuse anything bigger: a bad client can't OOM us

enum Op : uint8_t { kEmbed = 1, kPing = 2 };
enum Status : uint8_t { kOk = 0, kBadRequest = 1, kOverloaded = 2, kInternal = 3 };

struct Request {
  uint32_t id = 0;
  uint8_t op = kEmbed;
  uint16_t w = 0, h = 0;
  float inv_affine[6] = {0};
  std::vector<uint8_t> rgb;  // w*h*3
};

struct Response {
  uint32_t id = 0;
  uint8_t status = kOk;
  uint32_t queue_us = 0, infer_us = 0;
  std::vector<float> embedding;
};

namespace detail {
template <typename T> inline void put(uint8_t*& p, T v) { std::memcpy(p, &v, sizeof(T)); p += sizeof(T); }
template <typename T> inline T get(const uint8_t*& p) { T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
}  // namespace detail

// Parses a request header. Returns payload length to read next. Throws on garbage.
inline uint32_t parse_request_header(const uint8_t* buf, Request& r) {
  using namespace detail;
  const uint8_t* p = buf;
  if (get<uint32_t>(p) != kMagic) throw std::runtime_error("bad magic");
  r.id = get<uint32_t>(p);
  r.op = get<uint8_t>(p);
  get<uint8_t>(p);
  r.w = get<uint16_t>(p);
  r.h = get<uint16_t>(p);
  get<uint16_t>(p);
  for (float& f : r.inv_affine) f = get<float>(p);
  uint32_t len = get<uint32_t>(p);
  if (len > kMaxPayload) throw std::runtime_error("payload too large");
  // 64-bit math on purpose: in 32 bits, a crafted w*h*3 can overflow to a small number
  // that matches a tiny payload, and the preprocessor would then read past the buffer.
  if (r.op == kEmbed && uint64_t(len) != uint64_t(r.w) * uint64_t(r.h) * 3u)
    throw std::runtime_error("payload size != w*h*3");
  return len;
}

inline std::vector<uint8_t> encode_request(const Request& r) {
  using namespace detail;
  std::vector<uint8_t> out(kReqHeader + r.rgb.size());
  uint8_t* p = out.data();
  put(p, kMagic); put(p, r.id); put(p, r.op); put<uint8_t>(p, 0);
  put(p, r.w); put(p, r.h); put<uint16_t>(p, 0);
  for (float f : r.inv_affine) put(p, f);
  put(p, uint32_t(r.rgb.size()));
  if (!r.rgb.empty()) std::memcpy(p, r.rgb.data(), r.rgb.size());
  return out;
}

inline std::vector<uint8_t> encode_response(const Response& r) {
  using namespace detail;
  std::vector<uint8_t> out(kRespHeader + r.embedding.size() * sizeof(float));
  uint8_t* p = out.data();
  put(p, kMagic); put(p, r.id); put(p, r.status);
  put<uint8_t>(p, 0); put<uint8_t>(p, 0); put<uint8_t>(p, 0);
  put(p, r.queue_us); put(p, r.infer_us); put(p, uint32_t(r.embedding.size()));
  if (!r.embedding.empty()) std::memcpy(p, r.embedding.data(), r.embedding.size() * sizeof(float));
  return out;
}

inline uint32_t parse_response_header(const uint8_t* buf, Response& r) {
  using namespace detail;
  const uint8_t* p = buf;
  if (get<uint32_t>(p) != kMagic) throw std::runtime_error("bad magic");
  r.id = get<uint32_t>(p);
  r.status = get<uint8_t>(p);
  p += 3;
  r.queue_us = get<uint32_t>(p);
  r.infer_us = get<uint32_t>(p);
  return get<uint32_t>(p);  // dim
}

}  // namespace glare
