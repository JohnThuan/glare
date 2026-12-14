# Glare

Should a company use face recognition to screen job candidates? Our team had to answer that for an AI ethics case competition, and I didn't want to answer it with opinions. So I built the kind of system a vendor would actually ship, ran it on a real GPU, and measured who it gets wrong.

![The threshold explorer: error rates by skin type and lighting at the threshold a vendor would ship](docs/img/explorer.png)

*The demo's "Who gets it wrong" tab, running on the real results. Drag the threshold and watch who pays for it.*

## What I found

I tested two face-verification models (ResNet-50 and MobileFaceNet) on about 800 people from Meta's [Casual Conversations](#datasets) dataset. Everyone in it agreed to be used for fairness testing, reported their own age and gender, and has their skin type labeled on the Fitzpatrick scale. Error bars are 95% intervals that resample people rather than pairs, because nine photos of one person aren't nine independent data points.

**Darker-skinned people get mistaken for someone else 2-3x as often.** With one threshold for everyone, set so 1 in 1,000 strangers get matched overall, Type V-VI faces were falsely matched 0.16-0.18% of the time. Types I-II and III-IV were at 0.04-0.09%. The intervals don't overlap, it holds for both models, and it showed up again in a second, separate set of pairs. In hiring terms: the people the system confuses with someone else are disproportionately the darker-skinned ones.

![False-accept rate by skin type and lighting, four model configurations](results/cc_v2_fmr.png)

**Bad lighting gets real people rejected 3-5x as often.** I took the 743 people who had both a bright and a dim video and compared each person against themselves. False rejects went from 1.3% to 4.0% for Type I-II and from 0.9% to 4.2% for Type III-IV. Type V-VI went from 1.3% to 2.8%, which is borderline. So low light hurt everyone. It did not hurt darker skin more, and I'm not going to claim it did.

**Emotion scores mostly measure the camera.** I ranked 200 faces with an emotion model, the kind of "interview affect" score some vendors used to sell, then ran the same faces through a simulated cheap webcam. The average person moved 34 places in the ranking. One moved 172.

**Speeding the model up didn't change who it fails.** Running ResNet-50 in FP16 instead of FP32 made it 3.3x faster (957 to 3,136 faces per second). On the same 300,000 pairs, at most one decision per group changed. So the bias above comes from the model itself, not from the optimization.

### What this doesn't show

This is face verification: is this the same person as the ID photo? It says nothing about judging candidates *from* their faces, which is a much shakier idea and the stronger reason not to do it at all. The data is US-only. In bright light some groups have only about 20 people, so I don't make claims about false rejects by skin type there. And this is one dataset and two models, not every vendor.

## How fast it runs

I built a serving stack so the audit runs against something realistic: dynamic batching, TensorRT, and a C++ worker with a CUDA kernel that crops and normalizes faces on the GPU. I load-tested it against a Python twin that uses the same protocol and batching.

![p99 latency vs throughput for the C++ and Python workers at FP16 and FP32](docs/img/serving.png)

| Worker | Most traffic with p99 under 50 ms | Peak |
|---|---|---|
| C++ + TensorRT, FP16 | **2,000 req/s** | 2,571 req/s |
| Python + ONNX Runtime/TensorRT, FP16 | 750 req/s | 1,710 req/s |
| C++ + TensorRT, FP32 | 500 req/s | 763 req/s |
| Python + ONNX Runtime/TensorRT, FP32 | 500 req/s | 843 req/s |

At FP32 the two tie, because the GPU is the bottleneck and the language around it doesn't matter. FP16 makes the GPU about 3x faster, and then everything around the model starts to show. At full load a batch of 32 takes 12 ms in C++ and about 30 ms in Python, which does its preprocessing on the CPU and runs its request handling under the GIL. So the C++ worker handles 2.7x more traffic within the same latency budget, and its peak is 82% of what the model can do on its own. I didn't expect C++ to win only in one regime, but it makes sense once you see where the time goes.

## The fairness gate

`python -m glare gate` compares a faster model (FP16, INT8, a smaller backbone) against the original on the exact same pairs and blocks it if any group gets measurably worse. It uses a paired McNemar test, since only the pairs where the two models disagree carry information. It runs in CI, the same way a latency budget would. It's what cleared FP16 above.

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

 audit (Python): datasets → model variants (fp32/fp16/int8) → latency + per-group error rates → gate → charts
```

In edge mode nothing leaves the browser. In server mode, face templates are encrypted, kept only in memory, and deleted after a timeout. Every decision goes into a hash-chained audit log that refuses to store biometric data.

## Things I got wrong along the way

- **My first result was a bug.** On LFW I saw a big false-reject gap between groups. It turned out I was sometimes picking a bystander's face out of group photos. Fixing that shrank the gap from 4.87 points to 0.39. ([RESULTS_LFW.md](RESULTS_LFW.md))
- **My first lighting comparison mixed up people and lighting.** The "bright" and "dim" groups turned out to contain completely different people. I redesigned it so each person is compared against themselves.
- **My hand-written C++ preprocessing lost to OpenCV called from Python** (150 vs 52 µs per face). C++ only pulls ahead once preprocessing moves into the CUDA kernel.
- **My load generator froze the laptop.** It kept raising the request rate after the server was already saturated, piling up hundreds of thousands of requests in memory. Now it caps requests in flight and stops at saturation.

More detail on design decisions is in [DESIGN.md](DESIGN.md).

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

## What's left

- **More data.** I used 10 of the dataset's 38 parts. The rest would tighten the bright-light numbers.
- **INT8 on Casual Conversations.** INT8 needs calibration faces, and calibrating on this dataset would go past its evaluation-only license. A calibration-free version (round-to-nearest) would get around that.
- **Liveness / anti-spoofing is left out on purpose.** Use a certified vendor (ISO 30107-3) for that. The demo rejecting a held-up photo is luck, not security.

## Layout

```
glare/            audit: align, models, variants, sweep, metrics, robustness, report, gate
glare/serving/    worker protocol, Python worker, client, load generator
glare/gateway/    FastAPI gateway: consent, encrypted templates, audit log
worker/cpp/       C++ worker: batcher, protocol, CPU + CUDA preprocessing, TensorRT, tests
web/              browser demo (TypeScript): lamp test, on-device verify, threshold explorer
docs/img/         README images
scripts/          gpu_run.sh
tests/            Python tests
```

The demo's sample faces are public-domain images from scikit-image. The emotion model is only there to show how unstable it is; Glare never scores candidates. Casual Conversations, RFW and FairFace have their own terms, so get them from their owners instead of scraping them.
