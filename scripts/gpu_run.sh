#!/usr/bin/env bash
# Everything that needs a real NVIDIA GPU, in order. Run inside NVIDIA's TensorRT
# container, which has CUDA, nvcc, TensorRT headers/libs and Python preinstalled:
#
#   docker run --gpus all -it --rm -v "$PWD":/glare -v /path/to/RFW:/rfw -w /glare \
#     nvcr.io/nvidia/tensorrt:24.10-py3 bash scripts/gpu_run.sh
#
# Rough cost on a rented A10G/L4 (~$1/hr): under an hour, so ~$1.
set -euo pipefail
HW="${GLARE_HW_LABEL:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), TensorRT}"
echo "== GPU: $HW"

pip install -q -r requirements.txt onnxruntime-gpu
python -m glare fetch

# 1. Real data (RFW must be requested from its authors; mounted at /rfw)
[ -d data/rfw ] || python -m glare rfw /rfw/test data/rfw

# 2. Speed vs fairness sweep on the GPU (TensorRT through ONNX Runtime)
python -m glare sweep data/rfw --gpu --out results/rfw_gpu.jsonl
python -m glare report results/rfw_gpu.jsonl --web --hardware "$HW"
python -m glare robustness data/rfw --out results/robustness_rfw.json

# 3. C++ worker with TensorRT + the CUDA preprocessing kernel
cmake -S worker/cpp -B worker/cpp/build-gpu -DGLARE_WITH_TENSORRT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build worker/cpp/build-gpu -j"$(nproc)"
(cd worker/cpp && ./build-gpu/test_preprocess)   # CUDA kernel vs Python reference, on the GPU

# 4. C++ vs Python worker, same model, same load
MODEL=models/buffalo_l/w600k_r50.onnx
RATES="500 1000 2000 4000 6000 8000 12000 16000"
run_load() { python -m glare.serving.loadgen --port "$1" --seconds 10 --procs 4 --conns 8 --sweep $RATES --p99 50 --out "$2"; }

for prec in fp16 fp32; do
  flag=""; [ "$prec" = fp16 ] && flag="--fp16"
  ./worker/cpp/build-gpu/glare_worker --backend trt --onnx "$MODEL" --engine "artifacts/r50_$prec.plan" $flag --port 7070 --pipelines 2 &
  CPP=$!; sleep 90   # first run builds the engine
  run_load 7070 "results/serve_gpu_cpp_r50_$prec.json"; kill $CPP; wait $CPP || true
done

python -m glare.serving.worker --backend ort --gpu --model "$MODEL" --port 7071 --pipelines 2 &
PY=$!; sleep 60
run_load 7071 results/serve_gpu_py_r50_ortTRT.json; kill $PY; wait $PY || true

echo "== done. results/ has the sweep, robustness and serving numbers; web/public/results feeds the demo."
