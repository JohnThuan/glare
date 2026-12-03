# Glare

**What AI hiring sees when the lights change.**

Glare is an audit harness and a real-time serving stack for facial recognition in hiring.
It answers the question a board actually has to decide, *should we use facial recognition
when we hire?*, with measurements instead of opinions.

**Headline results** (details and caveats: [RESULTS_LFW.md](RESULTS_LFW.md))

- **One "neutral" threshold isn't neutral.** On 76K real face pairs (LFW, *proxy* demographic
  labels), Asian impostors were falsely accepted **~4x as often** as White ones at a single
  shared threshold (16/4,915 vs 46/56,745, p = 2e-5). 89% of the pairs that set the threshold
  were White.
- **Speed tricks didn't change it.** FP16, INT8 and INT8 calibration-set choice moved the
  disparity by noise-level amounts: the gap lives in the model and threshold, not in the optimization.
- **Facial "analysis" scores the camera.** The same neutral face scored 27/100 under a dim lamp
  and 43 with glasses on a vendor-style affect score.
- **We audited our own audit.** The first run showed a large false-reject gap (6.7% vs 1.8%).
  It was our bug (picking a bystander's face in group photos); fixed, it fell from 4.87 to 0.39 points.

![False-accept rate by group](results/lfw_fmr.png)

| Board question | How Glare answers it |
|---|---|
| Does facial *analysis* (emotion/"enthusiasm" scoring) work? | Lamp test: same face, different lighting/camera/glasses → the score moves. A neutral face swings **27 → 43** (out of 100) from capture conditions alone, and "anger" nearly doubles under a dim lamp (0.21 → 0.39). |
| Is face *verification* fair? | One threshold for everyone, false-reject rate per demographic group with bootstrap CIs, on Racial Faces in the Wild. |
| What does making it fast cost? | Speed-vs-fairness sweep: backbone × precision (FP32/FP16/INT8) × INT8 calibration method × **calibration-set composition** × input resolution → a Pareto chart. |
| Can we run it at our scale? | Real-time serving stack: dynamic GPU batching, a fused CUDA preprocessing kernel, TensorRT, load-tested with an open-loop generator. |
| Can we do it without storing faces? | On-device verification in the browser (WebGPU/WASM): **0 bytes leave the device.** Server mode keeps templates encrypted, memory-only, auto-deleted, with a tamper-evident audit log. |

**The recommendation it supports:** no to facial analysis; a narrow yes to
consent-based, on-device identity verification that never auto-rejects (it hands
off to a human), and only in a configuration the sweep shows is fair.

## Architecture

```
  candidate's browser                         server (only in "server mode")
 ┌──────────────────────────┐   WebSocket   ┌──────────────────────┐  TCP   ┌──────────────────────────┐
 │ camera → face detect     │  JPEG + 5     │ gateway (Python)     │ binary │ inference worker          │
 │ (SCRFD 2.5 MB, on device)│──landmarks──▶ │ consent · crop       │──────▶ │ (C++ or Python, same      │
 │                          │               │ encrypted templates  │        │  protocol)                │
 │ edge mode: embed + match │◀── decision ──│ TTL delete · audit   │◀───────│ dynamic batcher           │
 │ on device, sends nothing │               │ human-review handoff │        │ CUDA preprocess → TensorRT│
 └──────────────────────────┘               └──────────────────────┘        └──────────────────────────┘

 research harness (Python): datasets → model variants (fp32/fp16/int8, calibration sets)
                            → latency + per-group false rejects → Pareto chart → board table
```

## Language choices (and the measurements behind them)

| Part | Language | Why |
|---|---|---|
| Experiments | Python | The ML tooling lives there; nothing to gain elsewhere. |
| Inference worker | **C++ / CUDA**, with a Python twin | TensorRT and CUDA kernels are native C++. Kept only because it *measured* better (below). |
| Gateway | Python (FastAPI) | ~3k small messages/s at 1,000 candidates is easy for async Python; the bottleneck is the GPU, not here. |
| Browser | TypeScript + onnxruntime-web | The only option in a browser. |

The C++ worker had to earn its place against a Python worker with the same protocol
and batching policy, under the same load (simulated GPU, 2-vCPU box shared with the
load generator, so treat these as indicative; `scripts/gpu_run.sh` repeats it on a GPU):

| | C++ worker | Python worker |
|---|---|---|
| Preprocessing on the GPU (real deployment): max load at p99 < 50 ms | **5,000 req/s** | 4,000 req/s |
| p99 latency at 4,000 req/s | **9.9 ms** | 20.8 ms |
| Preprocessing on the CPU: max load at p99 < 50 ms | 2,000 req/s | **3,000 req/s** |

The C++ worker nearly saturates the simulated GPU (~6,000 faces/s at batch 32);
Python's runtime caps at ~75% of it. But hand-written C++ preprocessing lost to
OpenCV called from Python (150 vs 52 µs/face): the GPU kernel is what makes C++
win, not "C++ is fast". See [DESIGN.md](DESIGN.md) for these and other findings.

## Quick start (CPU, no GPU needed)

```bash
pip install -r requirements-dev.txt
python -m glare fetch                       # models (~350 MB) + patches
python -m pytest -q tests                   # 21 Python tests (incl. C++ worker if built)

# C++ worker + its tests (ASan/UBSan: add -DGLARE_SANITIZE=ON)
cmake -S worker/cpp -B worker/cpp/build && cmake --build worker/cpp/build -j
(cd worker/cpp/build && ctest)

# research pipeline on synthetic data (real data: request RFW, then `python -m glare rfw ...`)
python -m glare synthetic data/synth
python -m glare sweep data/synth --out results/synth.jsonl
python -m glare report results/synth.jsonl --web

# the demo
(cd web && npm install && npm run build)
python -m glare.serving.worker --backend ort --model models/buffalo_s/w600k_mbf.onnx --port 7071 &
GLARE_WORKER=127.0.0.1:7071 uvicorn glare.gateway.app:app --port 8000
# open http://localhost:8000
```

On a GPU: `scripts/gpu_run.sh` (TensorRT container; about an hour and ~$1 on a rented A10G/L4).

### Real faces tonight, no access request: LFW as a proxy

RFW needs an access request. Until then, Labeled Faces in the Wild plus Columbia's LFW
attribute scores give real verification numbers with **proxy** demographic labels:

```bash
# download LFW (deep-funneled or plain) and lfw_attributes.txt (Kumar et al., Columbia)
python -m glare lfw path/to/lfw path/to/lfw_attributes.txt data/lfw
python -m glare sweep data/lfw --out results/lfw.jsonl --only mbf_fp32 mbf_fp16 mbf_int8_minmax_calib-balanced
python -m glare report results/lfw.jsonl --web
```

Caveats that travel with every LFW number: groups are a classifier's guesses, not
self-reported identity; LFW is mostly white, mostly men, mostly well-lit celebrity photos, so
the smaller groups get wide confidence intervals. Charts are labelled as proxy results.

## What's measured vs. pending

- **Done and tested:** every component above; C++ ↔ Python ↔ reference preprocessing parity
  (C++ within 4e-5 of the Python reference, 0.005 grey levels); the gateway end to end with a real face model;
  the browser demo end to end in Chrome (fake webcam), zero console errors.
- **Proxy results on real faces:** [RESULTS_LFW.md](RESULTS_LFW.md). On LFW, Asian impostors are
  falsely accepted ~4x as often as White ones at one shared threshold (p = 2e-5), already in the
  FP32 model; FP16/INT8/calibration choices did not measurably change it. RFW, once access is
  granted, gives non-proxy numbers. **Every chart from synthetic data is stamped
  SYNTHETIC** and LFW charts say "proxy". Don't present either as a final finding.
- **Pending a GPU:** TensorRT latency, the CUDA kernel on hardware (it compiles to PTX for
  sm_80 here), and the C++ vs Python run on real hardware.
- **Not implemented:** liveness / presentation-attack detection. Use a certified vendor (ISO
  30107-3 tested); the demo's "hold up a photo" works only because a printed photo matches
  poorly, which is not a security control.

## Layout

```
glare/            research harness: align, models, variants, sweep, metrics, robustness, report
glare/serving/    worker protocol, Python worker, client, open-loop load generator
glare/gateway/    FastAPI gateway: consent, encrypted TTL templates, audit chain, decisions
worker/cpp/       C++ worker: batcher, protocol, CPU + CUDA preprocessing, TensorRT pipeline, tests
web/              browser demo (TypeScript): lamp test, on-device verify, speed dial
scripts/          gpu_run.sh
tests/            Python tests
```

## Data and ethics notes

- Test faces are scikit-image's public-domain samples (the NASA astronaut portrait and "cameraman").
- RFW and FairFace are research datasets with their own access terms; request them, don't scrape.
- The emotion model is used only to *show* instability. Glare never scores candidates.
- Synthetic results are watermarked. Real results should be reported with their confidence intervals.
