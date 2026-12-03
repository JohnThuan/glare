#include <cstdio>

#include "check.hpp"
#include "glare/protocol.hpp"

using namespace glare;

int main() {
  // round trip
  Request r;
  r.id = 42;
  r.w = 4;
  r.h = 3;
  for (int i = 0; i < 6; ++i) r.inv_affine[i] = 0.5f * i - 1;
  r.rgb.assign(4 * 3 * 3, 7);
  auto buf = encode_request(r);
  CHECK(buf.size() == kReqHeader + 36);
  Request back;
  CHECK(parse_request_header(buf.data(), back) == 36);
  CHECK(back.id == 42 && back.w == 4 && back.h == 3 && back.op == kEmbed);
  for (int i = 0; i < 6; ++i) CHECK(back.inv_affine[i] == r.inv_affine[i]);

  // rejects garbage
  auto bad = buf;
  bad[0] ^= 0xFF;
  bool threw = false;
  try { parse_request_header(bad.data(), back); } catch (...) { threw = true; }
  CHECK(threw);

  // rejects a payload length that doesn't match w*h*3 (would desync the stream)
  Request lie = r;
  lie.rgb.resize(10);
  auto lbuf = encode_request(lie);
  threw = false;
  try { parse_request_header(lbuf.data(), back); } catch (...) { threw = true; }
  CHECK(threw);

  // rejects absurd sizes before allocating anything
  Request huge;
  huge.w = 60000;
  huge.h = 60000;
  auto hbuf = encode_request(huge);  // header claims 0 bytes but w*h*3 is huge
  threw = false;
  try { parse_request_header(hbuf.data(), back); } catch (...) { threw = true; }
  CHECK(threw);

  // 32-bit overflow attack: 41887 * 34179 * 3 = 2^32 + 23, so in 32-bit math it
  // "equals" a 23-byte payload, and the preprocessor would read ~4 GB past it.
  {
    Request evil;
    evil.w = 41887;
    evil.h = 34179;
    evil.rgb.assign(23, 0);  // matches the WRAPPED size
    auto ebuf = encode_request(evil);
    threw = false;
    try { parse_request_header(ebuf.data(), back); } catch (...) { threw = true; }
    CHECK(threw);
  }

  // response round trip
  Response resp;
  resp.id = 9;
  resp.queue_us = 100;
  resp.infer_us = 2000;
  resp.embedding.assign(kEmbedDim, 0.25f);
  auto rb = encode_response(resp);
  Response rback;
  CHECK(parse_response_header(rb.data(), rback) == kEmbedDim);
  CHECK(rback.id == 9 && rback.queue_us == 100 && rback.infer_us == 2000 && rback.status == kOk);

  std::puts("test_protocol: all passed");
}
