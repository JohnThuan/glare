#!/usr/bin/env bash
# Steps 3-4 of gpu_run.sh only: build the C++ worker, check the CUDA kernel, C++ vs Python load test.
set -euo pipefail
pip install -q -r requirements.txt
pip uninstall -q -y onnxruntime && pip install -q "onnxruntime-gpu==1.20.2"
# 3. C++ worker with TensorRT + the CUDA preprocessing kernel
rm -rf worker/cpp/build-gpu
cmake -S worker/cpp -B worker/cpp/build-gpu -DGLARE_WITH_TENSORRT=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${GLARE_CUDA_ARCH:-89}"  # 89 = RTX 40xx / L4
cmake --build worker/cpp/build-gpu -j"$(nproc)"
(cd worker/cpp && ./build-gpu/test_preprocess)   # CUDA kernel vs Python reference

# 4. C++ vs Python worker, same model, same load
MODEL=models/buffalo_l/w600k_r50.onnx
# Build both TensorRT engines up front with trtexec, one at a time and with capped memory,
# so the worker just loads them. Building inside the worker took WSL down on a 16 GB laptop.
TRTEXEC="$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)"
mkdir -p artifacts
for prec in fp16 fp32; do
  [ -s "artifacts/r50_$prec.plan" ] && continue
  echo "== building artifacts/r50_$prec.plan (a few minutes, looks frozen)"
  extra=""; [ "$prec" = fp16 ] && extra="--fp16"
  ok=""
  for attempt in 1 2 3; do  # GPU memory from the previous build can take a moment to come back on WSL
    sleep 15
    if "$TRTEXEC" --onnx="$MODEL" --saveEngine="artifacts/r50_$prec.plan" $extra --skipInference \
        --minShapes=input.1:1x3x112x112 --optShapes=input.1:16x3x112x112 --maxShapes=input.1:32x3x112x112 \
        --memPoolSize=workspace:1024M --builderOptimizationLevel=2 > "artifacts/r50_$prec.build.log" 2>&1; then
      ok=1; break
    fi
    echo "   attempt $attempt failed: $(grep -m1 'Error' "artifacts/r50_$prec.build.log")"
  done
  [ -n "$ok" ] || { tail -20 "artifacts/r50_$prec.build.log"; nvidia-smi; exit 1; }
done
RATES="250 500 750 1000 1500 2000 3000 4000 6000"
# Wait until a worker accepts connections, instead of sleeping a fixed time: the first
# TensorRT engine build can take minutes. Gives up after 15 minutes.
wait_ready() {
  for _ in $(seq 900); do
    python -c "import socket,sys; socket.create_connection(('127.0.0.1', int(sys.argv[1])), 1)" "$1" 2>/dev/null && return 0
    sleep 1
  done
  echo "worker on port $1 never came up"; return 1
}
# Skip a run whose results already exist (SERVE_FORCE=1 reruns everything).
done_already() { [ -z "${SERVE_FORCE:-}" ] && [ -s "$1" ] && echo "== $1 exists, skipping"; }
run_load() { python -m glare.serving.loadgen --port "$1" --seconds 10 --procs 2 --conns 8 --sweep $RATES --p99 50 --out "$2"; }

for prec in fp16 fp32; do
  out="results/serve_gpu_cpp_r50_$prec.json"; done_already "$out" && continue
  flag=""; [ "$prec" = fp16 ] && flag="--fp16"
  ./worker/cpp/build-gpu/glare_worker --backend trt --onnx "$MODEL" --engine "artifacts/r50_$prec.plan" $flag --port 7070 --pipelines 2 &
  CPP=$!; wait_ready 7070
  run_load 7070 "$out"; kill $CPP; wait $CPP || true
done

for prec in fp16 fp32; do
  out="results/serve_gpu_py_r50_$prec.json"; done_already "$out" && continue
  flag=""; [ "$prec" = fp16 ] && flag="--fp16"
  python -m glare.serving.worker --backend ort --gpu $flag --model "$MODEL" --port 7071 --pipelines 2 &
  PY=$!; echo "== waiting for the Python worker (first FP16 start builds a TensorRT engine: minutes)"
  wait_ready 7071
  run_load 7071 "$out"; kill $PY; wait $PY || true
done
echo "== done. serving results are in results/serve_gpu_*.json"
