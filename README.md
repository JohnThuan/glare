# Glare

Should a company use face recognition to screen job candidates? I wanted to answer that with numbers instead of opinions, so I built the system a company would actually run and then audited it.

There are two parts:

- **The audit.** It measures how often the model gets each demographic group wrong, and whether making the model faster (FP16, INT8) changes who it fails on.
- **The serving stack.** A browser demo, a Python gateway, and a C++ inference worker, so the audit runs against something realistic instead of a notebook.

## What I found

All numbers are on LFW, using Columbia's attribute scores as demographic labels. Those labels are a classifier's guesses, not self-reported, so treat this as a proxy. Full details are in [RESULTS_LFW.md](RESULTS_LFW.md).

**The model falsely matches Asian faces about 4x as often as White faces** at the same threshold: 16 of 4,915 impostor pairs vs 46 of 56,745 (Fisher's exact p = 2e-5). The threshold is basically tuned on White faces, since 89% of the impostor pairs are White.

**Speeding the model up didn't make it worse.** FP16, INT8, and different INT8 calibration sets barely moved that gap. The bias comes from the model and the threshold, not the optimizations.

**Emotion scoring mostly measures the camera.** The same neutral face scored 27/100 under a dim lamp and 43 with glasses on.

**My first result was wrong.** I initially saw a big false-reject gap (6.7% vs 1.8%). It turned out that in group photos I was picking the biggest face, which was sometimes a bystander. After fixing that, the gap shrank from 4.87 points to 0.39. If I hadn't dug into it, I would have reported a bias that was really my bug.

![False-accept rate by group](results/lfw_fmr.png)

## How it works

```
  candidate's browser                         server (only in "server mode")
 ┌──────────────────────────┐   WebSocket   ┌──────────────────────┐  TCP   ┌──────────────────────────┐
 │ camera → face detect     │  JPEG + 5     │ gateway (Python)     │ binary │ inference worker          │
 │ (SCRFD 2.5 MB, on device)│──landmarks──▶ │ consent · crop       │──────▶ │ (C++ or Python, same      │
 │                          │               │ encrypted templates  │        │  protocol)                │
 │ edge mode: embed + match │◀── decision ──│ TTL delete · audit   │◀───────│ dynamic batcher           │
 │ on device, sends nothing │               │ human-review handoff │        │ CUDA preprocess → TensorRT│
 └──────────────────────────┘               └──────────────────────┘        └──────────────────────────┘

 audit (Python): datasets → model variants (fp32/fp16/int8) → latency + per-group error rates → charts
```

In edge mode, nothing leaves the browser. In server mode, face templates are encrypted, kept only in memory, and deleted after a timeout. Every decision is written to a hash-chained audit log that refuses to store biometric data.

## Why the worker is C++

Everything else is Python, because that's where the ML tools are. I only kept a C++ worker because it beat a Python worker using the same protocol and batching:

| | C++ worker | Python worker |
|---|---|---|
| Max load at p99 < 50 ms (GPU preprocessing) | **5,000 req/s** | 4,000 req/s |
| p99 at 4,000 req/s | **9.9 ms** | 20.8 ms |
| Max load at p99 < 50 ms (CPU preprocessing) | 2,000 req/s | **3,000 req/s** |

These ran on a 2-vCPU box with a simulated GPU, so take them as rough. The last row surprised me: my hand-written C++ preprocessing was slower than OpenCV called from Python (150 vs 52 µs per face). C++ only pulls ahead once preprocessing moves into the CUDA kernel. [DESIGN.md](DESIGN.md) has this and the other things that didn't go as planned.

## Running it

No GPU needed:

```bash
pip install -r requirements-dev.txt
python -m glare fetch                       # downloads models (~350 MB)
python -m pytest -q tests

# C++ worker + tests (add -DGLARE_SANITIZE=ON for ASan/UBSan)
cmake -S worker/cpp -B worker/cpp/build && cmake --build worker/cpp/build -j
(cd worker/cpp/build && ctest)

# browser demo
(cd web && npm install && npm run build)
python -m glare.serving.worker --backend ort --model models/buffalo_s/w600k_mbf.onnx --port 7071 &
GLARE_WORKER=127.0.0.1:7071 uvicorn glare.gateway.app:app --port 8000
# open http://localhost:8000
```

To reproduce the LFW results, download LFW and `lfw_attributes.txt` (Kumar et al., Columbia), then:

```bash
python -m glare lfw path/to/lfw path/to/lfw_attributes.txt data/lfw
python -m glare sweep data/lfw --out results/lfw.jsonl --only mbf_fp32 mbf_fp16 mbf_int8_minmax_calib-balanced
python -m glare report results/lfw.jsonl --web
```

`python -m glare synthetic` tests the pipeline without real faces. Charts from synthetic data are stamped SYNTHETIC.

For the GPU parts, `scripts/gpu_run.sh` runs everything inside NVIDIA's TensorRT container on any NVIDIA GPU (sm_75 or newer).

## Status

- **Working:** everything above, with tests. The C++, Python and reference preprocessing agree to within 4e-5, and the browser demo works end to end.
- **Not benchmarked on a real GPU yet:** TensorRT latency and the CUDA kernel. That's next.
- **Would make the results stronger:** RFW (Racial Faces in the Wild), which has real demographic labels but needs an access request. LFW is mostly White, mostly male, well-lit celebrity photos, so the smaller groups have wide confidence intervals, and Indian faces had too few pairs to include.
- **Left out on purpose:** liveness / anti-spoofing. Use a certified vendor (ISO 30107-3) for that. The demo rejecting a held-up photo is luck, not security.

## Layout

```
glare/            audit: align, models, variants, sweep, metrics, robustness, report
glare/serving/    worker protocol, Python worker, client, load generator
glare/gateway/    FastAPI gateway: consent, encrypted templates, audit log
worker/cpp/       C++ worker: batcher, protocol, CPU + CUDA preprocessing, TensorRT, tests
web/              browser demo (TypeScript): lamp test, on-device verify
scripts/          gpu_run.sh
tests/            Python tests
```

The demo's sample faces are public-domain images from scikit-image. The emotion model is only there to show how unstable it is; Glare never scores candidates. RFW and FairFace have their own terms, so request access instead of scraping them.
