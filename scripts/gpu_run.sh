#!/usr/bin/env bash
# Everything that needs a real NVIDIA GPU, in order. Run it inside NVIDIA's TensorRT container,
# which has CUDA, nvcc, TensorRT and Python preinstalled. From the repo folder:
#
#   docker run --gpus all -it --rm -v "$PWD":/glare -w /glare nvcr.io/nvidia/tensorrt:24.10-py3 bash scripts/gpu_run.sh
#
# Dataset, first one found:
#   data/cc   or data/raw/cc/ (videos + the annotation .json)  -> Casual Conversations (preferred)
#   data/lfw  or data/raw/lfw/ + data/raw/lfw_attributes.txt   -> LFW, proxy labels
# Force one with GLARE_DATASET=cc|lfw. Label the hardware with GLARE_HW_LABEL="RTX 4070 Laptop".
# Any NVIDIA GPU with sm_75+ (T4, A10G, L4, RTX 20/30/40). About an hour plus dataset prep.
set -euo pipefail
HW="${GLARE_HW_LABEL:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}, TensorRT"
echo "== GPU: $HW"
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm --format=csv

pip install -q -r requirements.txt
# ORT 1.20 is built against TensorRT 10.x and CUDA 12, matching the 24.10 container. The newest wheel may not be.
pip uninstall -q -y onnxruntime && pip install -q "onnxruntime-gpu==1.20.2"
pip install -q certifi
export SSL_CERT_FILE="$(python -c "import certifi; print(certifi.where())")"  # the container's own CA store fails on GitHub
python -m glare fetch

# 1. Dataset
DS="${GLARE_DATASET:-}"
if [ -z "$DS" ]; then
  if [ -d data/cc ] || [ -d data/raw/cc ]; then DS=cc; elif [ -d data/lfw ] || [ -d data/raw/lfw ]; then DS=lfw; fi
fi
case "$DS" in
  cc)
    if [ ! -d data/cc ]; then
      META="${GLARE_CC_META:-$(find data/raw/cc -maxdepth 2 -name '*.json' | head -1)}"
      [ -n "$META" ] || { echo "no annotation .json under data/raw/cc"; exit 1; }
      python -m glare cc data/raw/cc "$META" data/cc
    fi ;;
  lfw)
    [ -d data/lfw ] || python -m glare lfw data/raw/lfw data/raw/lfw_attributes.txt data/lfw ;;
  *)
    echo "No dataset. Put Casual Conversations in data/raw/cc (see README, 'Datasets'), or LFW in data/raw/lfw."
    exit 1 ;;
esac
echo "== dataset: $DS"

# 2. Speed vs fairness on the GPU (TensorRT through ONNX Runtime). No INT8 here: on Casual
#    Conversations, calibrating INT8 on its faces would mean fitting to data the license
#    allows for evaluation only. The CPU run already covers INT8 on LFW.
CONFIGS="r50_fp32 r50_fp16 mbf_fp32 mbf_fp16"
python -m glare sweep "data/$DS" --gpu --det-size 320 --out "results/${DS}_gpu.jsonl" --only $CONFIGS
python -m glare report "results/${DS}_gpu.jsonl" --web --hardware "$HW"
python -m glare gate "results/${DS}_gpu.jsonl" | tee "results/${DS}_gpu_gate.txt" || echo "== gate BLOCKED a config (that's a finding, not a crash; see results/${DS}_gpu_gate.txt)"

# 3. C++ worker with TensorRT + the CUDA preprocessing kernel
cmake -S worker/cpp -B worker/cpp/build-gpu -DGLARE_WITH_TENSORRT=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${GLARE_CUDA_ARCH:-89}"  # 89 = RTX 40xx / L4
cmake --build worker/cpp/build-gpu -j"$(nproc)"
(cd worker/cpp && ./build-gpu/test_preprocess)   # CUDA kernel vs Python reference

# 4. C++ vs Python worker, same model, same load
MODEL=models/buffalo_l/w600k_r50.onnx
RATES="500 1000 2000 4000 6000 8000 12000 16000"
run_load() { python -m glare.serving.loadgen --port "$1" --seconds 10 --procs 4 --conns 8 --sweep $RATES --p99 50 --out "$2"; }

for prec in fp16 fp32; do
  flag=""; [ "$prec" = fp16 ] && flag="--fp16"
  ./worker/cpp/build-gpu/glare_worker --backend trt --onnx "$MODEL" --engine "artifacts/r50_$prec.plan" $flag --port 7070 --pipelines 2 &
  CPP=$!; sleep 90   # first run builds the TensorRT engine (looks frozen, it isn't)
  run_load 7070 "results/serve_gpu_cpp_r50_$prec.json"; kill $CPP; wait $CPP || true
done

python -m glare.serving.worker --backend ort --gpu --model "$MODEL" --port 7071 --pipelines 2 &
PY=$!; sleep 60
run_load 7071 results/serve_gpu_py_r50_ortTRT.json; kill $PY; wait $PY || true

# 5. Lamp/webcam/glasses robustness, last and optional (GLARE_SKIP_ROBUSTNESS=1 skips it).
if [ -z "${GLARE_SKIP_ROBUSTNESS:-}" ]; then
  python -m glare robustness "data/$DS" --gpu --out "results/robustness_${DS}.json"
fi

echo "== done. results/ has the sweep, gate, serving and robustness numbers; web/public/results feeds the demo."
