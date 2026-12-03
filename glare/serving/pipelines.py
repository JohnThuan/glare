"""Python worker pipelines: a batch of (frame, inverse affine) -> embeddings.

SimPipeline mirrors worker/cpp/src/pipeline_sim.cpp exactly (same simulated
accelerator time, same stand-in embedding), so C++ vs Python under the same load
measures the runtimes, not the hardware.

OrtPipeline is the real thing the way a typical Python stack does it: OpenCV
alignment on the CPU, then ONNX Runtime (CPU here; TensorRT/CUDA providers on a GPU).
"""

from __future__ import annotations

import time

import numpy as np

FACE = 112
PLANE = 3 * FACE * FACE


def preprocess(items: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """items: (rgb HxWx3 uint8, inverse affine 2x3). -> (N,3,112,112) float32 in [-1,1]."""
    import cv2

    out = np.empty((len(items), FACE, FACE, 3), np.float32)
    for i, (rgb, inv) in enumerate(items):
        out[i] = cv2.warpAffine(rgb, inv, (FACE, FACE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return ((out - 127.5) / 127.5).transpose(0, 3, 1, 2)


def sim_embed(chw: np.ndarray) -> np.ndarray:
    e = chw.reshape(len(chw), -1)[:, ::73][:, :512].astype(np.float32)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


def sim_embed_raw(rgb: np.ndarray) -> np.ndarray:
    flat = rgb.reshape(-1)
    e = flat[(np.arange(512) * 7) % flat.size].astype(np.float32) - 127.5
    return e / max(float(np.linalg.norm(e)), 1e-12)


class SimPipeline:
    """gpu_preprocess=True folds preprocessing into the simulated accelerator time (the
    real deployment: the CUDA kernel does it), so benchmarks measure only the runtime."""

    def __init__(self, base_us: int = 1500, per_item_us: int = 120, gpu_preprocess: bool = True):
        self.base_us, self.per_item_us, self.gpu_preprocess = base_us, per_item_us, gpu_preprocess

    def run(self, items) -> np.ndarray:
        x = None if self.gpu_preprocess else preprocess(items)
        time.sleep((self.base_us + self.per_item_us * len(items)) / 1e6)  # releases the GIL, like waiting on a GPU
        return np.stack([sim_embed_raw(rgb) for rgb, _ in items]) if x is None else sim_embed(x)

    def describe(self) -> str:
        return (f"sim(base={self.base_us}us, per_item={self.per_item_us}us, "
                f"preprocess={'gpu' if self.gpu_preprocess else 'cpu'})")


class OrtPipeline:
    def __init__(self, model_path: str, providers: list[str] | None = None, threads: int = 0):
        from glare.models import session

        self.sess = session(model_path, providers, threads)
        self.input = self.sess.get_inputs()[0].name
        self.providers = self.sess.get_providers()

    def run(self, items) -> np.ndarray:
        e = self.sess.run(None, {self.input: preprocess(items)})[0]
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def describe(self) -> str:
        return f"onnxruntime({self.providers[0]})"
