# Glare

I built this for the Isenberg AI ethics case competition. The case asked whether a company
should use facial recognition in hiring. Instead of arguing from articles, I wanted to run the
models myself and see where they break.

Glare has two halves:

1. An audit harness that measures error rates per demographic group, and checks whether
   making a model faster (FP16, INT8) changes who it fails on.
2. A small but realistic serving stack (browser demo, Python gateway, C++/CUDA inference
   worker) so the audit runs on the kind of system a company would actually deploy.

## Results so far

Full numbers and caveats are in [RESULTS_LFW.md](RESULTS_LFW.md).

I used LFW with Columbia's attribute scores for demographic labels. Those labels are a
classifier's guesses, not self-reported, so treat everything below as a proxy result.

- At one shared match threshold, Asian impostor pairs were falsely accepted about 4x as often
  as White ones: 16 of 4,915 vs 46 of 56,745 (Fisher's exact p = 2e-5). The threshold is
  basically tuned on White faces, since 89% of the impostor pairs are White.
- FP16, INT8, and changing the INT8 calibration set barely moved that gap. The bias is in the
  model and the threshold, not in the speed optimizations.
- Emotion scoring mostly measures the camera. The same neutral face scored 27/100 under a dim
  lamp and 43 with glasses on.
- My first run showed a big false-reject gap (6.7% vs 1.8%). That was my bug: in group photos
  I was picking the biggest face, which was sometimes a bystander. After the fix the gap went
  from 4.87 points to 0.39. More on this in RESULTS_LFW.md.

![False-accept rate by group](results/lfw_fmr.png)

What I recommended to the board: don't use facial analysis (emotion, "enthusiasm") at all.
Identity verification can be OK, but only with consent, only on-device, never auto-rejecting
anyone (a person reviews it instead), and only after a per-group audit like this one.

## How it fits together

```
  candidate's browser                         server (only in "server mode")
 ┌──────────────────────────┐   WebSocket   ┌──────────────────────┐  TCP   ┌──────────────────────────┐
 │ camera → face detect     │  JPEG + 5     │ gateway (Python)     │ binary │ inference worker          │
 │ (SCRFD 2.5 MB, on device)│──landmarks──▶ │ consent · crop       │──────▶ │ (C++ or Python, same      │
 │                          │               │ encrypted templates  │        │  protocol)                │
 │ edge mode: embed + match │◀── decision ──│ TTL delete · audit   │◀───────│ dynamic batcher           │
 │ on device, sends nothing │               │ human-review handoff │        │ CUDA preprocess → TensorRT│
 └──────────────────────────┘               └──────────────────────┘        └──────────────────────────┘

 audit harness (Python): datasets → model variants (fp32/fp16/int8, calibration sets)
                         → latency + per-group error rates → charts
```

In edge mode nothing leaves the browser. In server mode, face templates are encrypted, kept
only in memory, and deleted after a timeout. Every decision goes into a hash-chained audit log
that refuses to store biometric data.

## Why C++ for the worker

Most of this is Python because that's where the ML tooling is. The worker is the exception,
and I only kept the C++ version because it beat a Python worker that uses the same protocol
and batching logic:

| | C++ worker | Python worker |
|---|---|---|
| Max load at p99 < 50 ms, preprocessing on GPU | **5,000 req/s** | 4,000 req/s |
| p99 latency at 4,000 req/s | **9.9 ms** | 20.8 ms |
| Max load at p99 < 50 ms, preprocessing on CPU | 2,000 req/s | **3,000 req/s** |

These ran on a 2-vCPU box with a simulated GPU, so they're indicative only. The last row
surprised me: my hand-written C++ preprocessing was slower than OpenCV called from Python
(150 vs 52 µs per face). C++ only wins once preprocessing moves into the CUDA kernel.
[DESIGN.md](DESIGN.md) covers this and the other things that didn't go as expected.

## Running it

CPU only, no GPU needed:

```bash
pip install -r requirements-dev.txt
python -m glare fetch                       # downloads models (~350 MB)
python -m pytest -q tests

# C++ worker and its tests (add -DGLARE_SANITIZE=ON for ASan/UBSan)
cmake -S worker/cpp -B worker/cpp/build && cmake --build worker/cpp/build -j
(cd worker/cpp/build && ctest)

# demo
(cd web && npm install && npm run build)
python -m glare.serving.worker --backend ort --model models/buffalo_s/w600k_mbf.onnx --port 7071 &
GLARE_WORKER=127.0.0.1:7071 uvicorn glare.gateway.app:app --port 8000
# then open http://localhost:8000
```

To reproduce the LFW results, download LFW and `lfw_attributes.txt` (Kumar et al., Columbia):

```bash
python -m glare lfw path/to/lfw path/to/lfw_attributes.txt data/lfw
python -m glare sweep data/lfw --out results/lfw.jsonl --only mbf_fp32 mbf_fp16 mbf_int8_minmax_calib-balanced
python -m glare report results/lfw.jsonl --web
```

There's also `python -m glare synthetic` for testing the pipeline without real faces. Charts
from synthetic data are stamped SYNTHETIC.

For a GPU, `scripts/gpu_run.sh` runs everything in the TensorRT container. It takes about an
hour on a rented A10G or L4.

## What's done and what isn't

- Done: every piece above, with tests. The C++, Python and reference preprocessing agree to
  within 4e-5. The gateway and browser demo work end to end.
- Not run yet: the GPU parts (TensorRT latency, the CUDA kernel on real hardware). I don't
  have a GPU; the kernel compiles to PTX for sm_80, but I haven't benchmarked it.
- Would make the numbers stronger: RFW (Racial Faces in the Wild), which has real demographic
  labels but needs an access request. LFW is mostly White, mostly male, well-lit celebrity
  photos, so the smaller groups have wide confidence intervals and Indian faces had too few
  pairs to include.
- Not built on purpose: liveness / anti-spoofing. Use a certified vendor (ISO 30107-3) for
  that. The demo rejecting a held-up photo is luck, not security.

## Layout

```
glare/            audit harness: align, models, variants, sweep, metrics, robustness, report
glare/serving/    worker protocol, Python worker, client, open-loop load generator
glare/gateway/    FastAPI gateway: consent, encrypted templates, audit log, decisions
worker/cpp/       C++ worker: batcher, protocol, CPU + CUDA preprocessing, TensorRT pipeline, tests
web/              browser demo (TypeScript): lamp test, on-device verify, speed dial
scripts/          gpu_run.sh
tests/            Python tests
```

## Notes

- The demo's sample faces are public-domain images from scikit-image.
- The emotion model is only there to show how unstable it is. Glare never scores candidates.
- Datasets like RFW and FairFace have their own terms. Request access; don't scrape them.
