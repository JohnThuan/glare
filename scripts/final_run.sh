#!/usr/bin/env bash
# Upgraded fairness run on Casual Conversations, inside the TensorRT container:
#   A. main sweep again, now with person-level intervals (new results file, nothing overwritten)
#   B. the controlled lighting test: same people, bright-vs-bright against dark-vs-dark
#   C. robustness on the GPU, if it isn't there yet
# Serving (C++ vs Python) doesn't depend on the faces, so it's in serve_only.sh, run once.
set -euo pipefail
LABEL="${GLARE_HW_LABEL:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}"
HW="${LABEL//_/ }, TensorRT"
pip install -q -r requirements.txt certifi
pip uninstall -q -y onnxruntime && pip install -q "onnxruntime-gpu==1.20.2"
export SSL_CERT_FILE="$(python -c "import certifi; print(certifi.where())")"
python -m glare fetch
META=data/raw/cc/CasualConversations_mini.json

echo "== A. main sweep with person-level intervals"
python -m glare sweep data/cc --gpu --det-size 320 --out results/cc_v2.jsonl --only r50_fp32 r50_fp16 mbf_fp32 mbf_fp16
python -m glare report results/cc_v2.jsonl --web --hardware "$HW"
python -m glare gate results/cc_v2.jsonl | tee results/cc_v2_gate.txt || true

echo "== B. lighting, same people"
[ -d data/cc_light/pairs ] || python -m glare cc data/raw/cc "$META" data/cc_light --frames 5 --design lighting
python -m glare sweep data/cc_light --gpu --det-size 320 --out results/cc_light.jsonl --only r50_fp32 mbf_fp32
python -m glare report results/cc_light.jsonl --hardware "$HW"

echo "== C. robustness"
[ -f results/robustness_cc.json ] || python -m glare robustness data/cc --gpu --out results/robustness_cc.json

echo "== done. Send: results/cc_v2.md, results/cc_v2_gate.txt, results/cc_light.md, results/serve_gpu_*.json"
