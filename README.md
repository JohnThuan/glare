# Glare

Should a company use face recognition to screen job candidates? I wanted to answer that with numbers instead of opinions, so I built the system a company would actually run and then audited it.

There are two parts:

- **The audit.** It measures how often the model gets each demographic group wrong, and whether making the model faster (FP16, INT8) changes who it fails on.
- **The serving stack.** A browser demo, a Python gateway, and a C++ inference worker, so the audit runs against something realistic instead of a notebook.
- **The gate.** `python -m glare gate` blocks any speed-up that makes some group's error rate measurably worse, like a latency SLO but for fairness. It runs in CI.

## What I found

Measured on [Casual Conversations](#datasets): about 800 people who consented to fairness testing, with self-reported age and gender and annotated skin type (Fitzpatrick I-VI), using 10 of the dataset's 38 parts. Every group has at least 50,000 impostor pairs. Intervals are 95% and resample **people**, not pairs, since one person's pairs aren't independent. Hardware: RTX 4070 Laptop GPU, TensorRT 10.5. Full tables: [results/cc_v2.md](results/cc_v2.md), [results/cc_light.md](results/cc_light.md).

**1. Darker-skinned people get falsely matched to someone else 2-3x as often.** With one threshold for everyone (false-match rate 1 in 1,000 overall), ResNet-50:

| Skin type | Bright | Low light |
|---|---|---|
| I-II | 0.060% [0.029-0.097] | 0.090% [0.052-0.134] |
| III-IV | 0.044% [0.018-0.074] | 0.070% [0.039-0.104] |
| **V-VI** | **0.156% [0.120-0.198]** | **0.178% [0.136-0.223]** |

The V-VI intervals don't overlap the others. Same pattern with MobileFaceNet, and again in a separate set of pairs (the lighting test below: 0.17-0.23% vs about 0.05%).

**2. Low light makes the system reject real people 3-5x as often.** Same people, compared with themselves (743 people who have both a bright and a dark video):

| Skin type | Bright | Low light | Change [95% CI] |
|---|---|---|---|
| I-II | 1.34% | 3.97% | +2.6 pts [+0.5, +4.9] |
| III-IV | 0.85% | 4.23% | +3.4 pts [+1.4, +5.5] |
| V-VI | 1.28% | 2.78% | +1.5 pts [+0.0, +3.1] |

Low light hurt everyone. It did **not** hurt darker skin more here; V-VI is borderline.

**3. Emotion scores mostly measure the camera.** Rank 200 faces by an emotion model's score, then re-rank the same faces through a simulated cheap webcam: the average face moves 34 places, one moves 172.

**4. Making the model 3x faster didn't change who it fails.** FP16 under TensorRT took ResNet-50 from 957 to 3,136 faces/s (batch 32) and from 9.5 to 3.8 ms per face. Compared on the same pairs, at most one decision in 50,000 changed in any group, and the fairness gate passed.

![False-accept rate by group](results/cc_v2_fmr.png)

**What this doesn't show.** This is face *verification* (same person or not), not judging candidates from their faces, which is the weaker idea. Bright-light false-reject rates rest on only about 20 people per group, so I don't claim skin-type differences in false rejects. The data is US-only. An earlier run on LFW with proxy labels is in [RESULTS_LFW.md](RESULTS_LFW.md); its first result was wrong because of a face-selection bug I found and fixed.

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

Everything else is Python. I kept a C++ worker only because it measured faster, and only in one regime. Same model (ResNet-50), same protocol, same dynamic batching, 2 pipelines each, RTX 4070 Laptop, open-loop load:

| | Max load at p99 < 50 ms | Peak throughput | p99 at 750 req/s |
|---|---|---|---|
| **C++ + TensorRT, FP16** | **2,000 req/s** | **2,571 req/s** | **10.2 ms** |
| Python + ORT-TensorRT, FP16 | 750 req/s | 1,710 req/s | 42.5 ms |
| C++ + TensorRT, FP32 | 500 req/s | 763 req/s | 99.7 ms |
| Python + ORT-TensorRT, FP32 | 500 req/s | 843 req/s | 112.2 ms |

At FP32 the GPU is the bottleneck, and the two tie. FP16 cuts GPU time about 3x, and then the per-request work around the model dominates: at full load a batch of 32 takes 12 ms in C++ against 30 ms in Python. The C++ worker does crop, resize and normalize in one fused CUDA kernel and has no GIL; the Python one preprocesses on the CPU. So the C++ worker serves 2.7x more traffic within a 50 ms p99, and its peak is 82% of what the model alone does.

Two things that didn't go as planned: my hand-written C++ CPU preprocessing was slower than OpenCV from Python (150 vs 52 µs per face), so C++ only wins once preprocessing is on the GPU. And at low load half the latency is the batching window (2 ms), a deliberate tradeoff between latency and batch size. [DESIGN.md](DESIGN.md) has more.

## Running it

No GPU needed:

```bash
pip install -r requirements-dev.txt
python -m glare fetch                       # downloads models (~350 MB)
python -m pytest -q tests

# C++ worker + tests (add -DGLARE_SANITIZE=ON for ASan/UBSan)
cmake -S worker/cpp -B worker/cpp/build && cmake --build worker/cpp/build -j
(cd worker/cpp/build && ctest)

# browser demo (tab 4 is the threshold explorer: drag the threshold, see who gets it wrong)
(cd web && npm install && npm run build)
python -m glare.serving.worker --backend ort --model models/buffalo_s/w600k_mbf.onnx --port 7071 &
GLARE_WORKER=127.0.0.1:7071 uvicorn glare.gateway.app:app --port 8000
# open http://localhost:8000
```

## Datasets

**Casual Conversations (Meta), recommended.** Participants consented to being used for fairness
testing, age and gender are self-reported, skin type is labelled by trained annotators
(Fitzpatrick I-VI), and low-light videos are marked, which turns the lamp test into a measurement.
Its license allows evaluating models, not training them; Glare only evaluates.

1. Go to Meta's Casual Conversations page (ai.meta.com/datasets/casual-conversations-dataset),
   click Download, and accept the data use agreement yourself.
2. Download `CC_annotations.zip` and some **"Mini Dataset (Sampled Frames)"** parts
   (`CC_miniframes_part_*`, 2-4 GB each). Each part is a uniform sample of participants, so a
   few parts give a representative subset. Skip the video releases (20-120 GB per file).
3. Unzip everything into `data/raw/cc/`, then:

```bash
python -m glare cc data/raw/cc data/raw/cc/<annotations>.json data/cc
python -m glare sweep data/cc --out results/cc.jsonl --only mbf_fp32 mbf_fp16
python -m glare report results/cc.jsonl --web
python -m glare gate results/cc.jsonl
```

The license allows showing at most 10 of its images per publication, so the repo, charts and
demo never show dataset faces, and `data/` is git-ignored.

Groups are Fitzpatrick I-II / III-IV / V-VI, each split into bright and low-light pairs.

**LFW (proxy labels).** Download LFW and `lfw_attributes.txt` (Kumar et al., Columbia), then:

```bash
python -m glare lfw path/to/lfw path/to/lfw_attributes.txt data/lfw
python -m glare sweep data/lfw --out results/lfw.jsonl --only mbf_fp32 mbf_fp16 mbf_int8_minmax_calib-balanced
python -m glare report results/lfw.jsonl --web
```

**RFW** is the usual benchmark, but its images come from MS-Celeb-1M, which Microsoft withdrew
over privacy problems. For an audit about consent, Casual Conversations is the better choice.

`python -m glare synthetic` tests the pipeline without real faces. Charts from synthetic data are stamped SYNTHETIC.

For the GPU parts, `scripts/gpu_run.sh` runs everything inside NVIDIA's TensorRT container on any NVIDIA GPU (sm_75 or newer): it converts whichever dataset is in `data/raw/`, sweeps FP32/FP16 under TensorRT, runs the gate, checks the CUDA kernel against the Python reference, and load-tests the C++ and Python workers.

## Status

- **Working, with tests:** the audit, the gate (in CI), the serving stack and the browser demo. The CUDA kernel matches the Python reference to within 4e-5 on a real GPU.
- **Measured on a real GPU:** everything above, on an RTX 4070 Laptop.
- **Could be stronger:** more of Casual Conversations (10 of 38 parts used) would tighten the bright-light false-reject rates. INT8 isn't run on Casual Conversations, since calibrating on its faces would go beyond its evaluation-only license.
- **Left out on purpose:** liveness / anti-spoofing. Use a certified vendor (ISO 30107-3) for that. The demo rejecting a held-up photo is luck, not security.

## Layout

```
glare/            audit: align, models, variants, sweep, metrics, robustness, report, gate
glare/serving/    worker protocol, Python worker, client, load generator
glare/gateway/    FastAPI gateway: consent, encrypted templates, audit log
worker/cpp/       C++ worker: batcher, protocol, CPU + CUDA preprocessing, TensorRT, tests
web/              browser demo (TypeScript): lamp test, on-device verify
scripts/          gpu_run.sh
tests/            Python tests
```

The demo's sample faces are public-domain images from scikit-image. The emotion model is only there to show how unstable it is; Glare never scores candidates. Casual Conversations, RFW and FairFace have their own terms, so get them from their owners instead of scraping them.
