# Design notes and things we measured

Decisions, the alternatives we rejected, and the results that surprised us. Each
section is a 2-minute interview answer.

## 1. Dynamic batching (worker)

A GPU runs a batch of 32 faces in barely more time than 1. The batcher groups requests
from different candidates and releases a batch when it's **full** or when the **oldest**
request has waited `max_wait` (default 2 ms), whichever comes first. A hard queue limit
turns overload into an immediate "overloaded" reply instead of a 10-second timeout.

Alternatives: batch-per-connection (wastes the GPU when candidates are few); fixed batch
size (starves at low load); time-only windows (adds latency at high load for no reason).
Same policy as NVIDIA Triton's dynamic batcher. `test_batcher.cpp` checks the timing rules
and runs 20,000 items through 4 producers and 2 consumers under ThreadSanitizer.

## 2. Fused preprocessing kernel

Align (affine warp) + normalize + HWC→CHW in one CUDA kernel, one launch per batch,
one thread per output pixel, writes coalesced per channel plane, reads through the
read-only cache, optional direct FP16 output. The naive version is 3 passes per face
with two intermediate buffers.

Correctness: the C++ CPU version, the CUDA kernel and the Python reference
(`glare/align.py::warp_bilinear`) are checked against shared golden data. The C++ CPU path
is within 4e-5 of the reference (0.005 grey levels; the fast path reorders float ops), test
tolerance 1e-4.

## 3. Measured surprises

**Hand-written C++ lost to Python + OpenCV.** v1 of the CPU preprocessing was a direct
transcription of the math: 286 µs/face. OpenCV from Python: 52 µs (SIMD fixed-point,
same speed single-threaded). v2 (branch-free interior fast path, shared weights, hoisted
row terms) reached 150 µs. Matching OpenCV would mean reimplementing OpenCV; instead,
on a GPU the kernel does this work and the CPU path is only a reference. Lesson:
"rewrite it in C++" isn't a speedup until it's measured.

**An "optimization" broke correctness.** Stepping the source coordinate with `+=` along each
row instead of computing it per pixel drifted by 1e-3 over 112 pixels (0.14 grey levels).
The parity test caught it; reverted to an exact multiply-add per pixel.

**INT8 was slower on this CPU, and my first explanation was wrong.** On the 2-vCPU Xeon,
MobileFaceNet INT8 ran at 36 faces/s (batch 32) vs 65 for FP32. I first assumed the CPU lacked
fast INT8 instructions; checking `/proc/cpuinfo` showed it has VNNI and AMX. Switching
activations from signed to unsigned INT8 (ONNX Runtime's preferred x86 format) helped
(46 faces/s) but didn't close the gap. Unconfirmed hypothesis, not profiled: MobileFaceNet is
mostly depthwise convolutions, which get little from INT8 matrix-multiply hardware, so the
quantize/dequantize overhead dominates. We keep *signed* INT8 anyway: TensorRT only accepts
symmetric signed INT8, and one QDQ file serving both CPU and GPU is worth a CPU penalty.
Lesson: a speedup belongs to model + precision + hardware together; measure on the target.

**C++ earned its place in the worker, by a margin you can state.** With preprocessing on the
(simulated) GPU, the C++ worker sustained 5,000 req/s at p99 < 50 ms vs 4,000 for the Python
worker, with half the p99 at equal load (9.9 vs 20.8 ms at 4,000 req/s). The simulated GPU
saturates near 6,000/s at batch 32, so C++ gets close to the hardware and Python stops at ~75%.
The likely cost is Python's per-request overhead (framing, object allocation, event-loop
hops); a profile on the GPU box would pin it down.

**A 32-bit overflow would have been a memory-safety bug.** The protocol checks
`payload_len == w * h * 3`. In 32-bit math, w=41887, h=34179 gives 2^32 + 23, which "equals"
a 23-byte payload, and the preprocessor would read ~4 GB past the buffer. Computed in 64-bit;
`test_protocol.cpp` keeps the attack values as a regression test.

**My first analysis score was useless on real faces.** A happiness-only "enthusiasm" score sat
at 100 for a smiling face and 0 for a neutral one under every condition. The two-sided score
(positive minus negative emotions, 50 = neutral) exposed the real effect: same neutral face,
27 under a dim lamp, 43 with glasses.

**The most important bug: a fake demographic gap.** The first LFW run showed Black faces
falsely rejected 3.7x as often as Asian faces, with non-overlapping confidence intervals: a
"finding." Before believing it, we looked at the failures: almost all involved photos with
several people, scoring ~0 (different people). The loader picked the biggest face; LFW's
labelled subject is the centred one. Fixing the face choice collapsed the false-reject gap
from 4.87 to 0.39 points. An audit tool that produces a bias finding from its own bug is
worse than no tool, so `pick_subject` now has a regression test and RESULTS_LFW.md keeps the
story. A second bug: INT8 models were cached by config name only, so one calibrated on the
synthetic set was silently reused on LFW. The cache key now includes a hash of the
calibration faces.

## 4. Calibration-set composition (the new experiment)

INT8 quantization picks number ranges from a few hundred sample faces. If those come mostly
from one group, does the quantized model get worse specifically for everyone else? The sweep
includes INT8 models calibrated on each single group vs. balanced, and reports the change in
per-group false rejects. On LFW (proxy labels): no measurable effect; differences between
calibration sets were 1-3 false accepts. A harder, balanced set (RFW) is the real test.

## 5. Privacy as architecture

| Requirement | Mechanism |
|---|---|
| Consent before any face processing (MD L&E §3-717) | `POST /api/sessions` requires the waiver fields; declining routes to a human ID check, recorded as normal, not an error |
| Don't keep faces | Edge mode: nothing leaves the device. Server mode: templates in memory only, never on disk |
| Delete on schedule, prove it | TTL + delete on session end + delete all on shutdown; every create/delete in a hash-chained audit log (`verify()` detects edits) |
| A copied template is useless | AES-256-GCM, random nonce, session id as authenticated data |
| Unfair false rejects can't cost someone the job | No auto-reject: after 8 consecutive low frames, status becomes `needs_review` (sticky; only a person clears it). Decisions use the median of 5 frames |
| Minimize what the GPU tier sees | Browser detects; gateway sends only a ≤192 px face crop and the alignment matrix |

## 6. Fairness gate (`glare gate`)

A speed change (FP16, INT8, a smaller backbone) only ships if no group gets measurably worse,
the same way a change that blew the p99 budget wouldn't ship. Each config is compared with its
backbone's FP32 model, both at their own threshold calibrated to the same false-match rate.

- **McNemar, not a two-sample test.** Both configs score the *same* pairs, so most pairs get
  the same decision from both and carry no information. Only the flips matter: pairs the new
  config gets wrong that the old one got right, and the reverse. A two-sample test throws that
  pairing away and needs far more data to see the same change.
- **Two conditions to fail:** the error count rose by more than 10% (and by at least 2), *and*
  the flips are unlikely to be a coin toss (one-sided exact test, Bonferroni over every
  group x error type). Significance alone blocks changes too small to matter on big datasets;
  size alone blocks noise on small ones.
- Raw scores are saved per config (`results/<run>_scores/*.npz`) so the gate and the browser
  threshold explorer can recompute errors at any threshold without re-running models.

## 7. Things deliberately not built

- **Liveness / anti-spoofing.** Hard to do credibly in a student project; use an ISO 30107-3
  tested vendor. Documented, not faked.
- **gRPC between gateway and worker.** One message type; gRPC's C++ build outweighs the worker.
  Custom framing is ~60 lines with tests, including adversarial ones.
- **WebRTC.** Verification needs ~3 fps, not smooth video. WebSocket + JPEG avoids STUN/TURN/SRTP.
