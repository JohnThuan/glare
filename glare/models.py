"""ONNX model wrappers: face detector (SCRFD), face embedder (ArcFace), emotion model.

Everything goes through ONNX Runtime so the same model files run on CPU here,
on CUDA/TensorRT on a GPU box, and in the browser (onnxruntime-web).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"


def session(path: str | Path, providers: list[str] | None = None, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # errors only
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=_with_trt_options(path, providers or ["CPUExecutionProvider"]))


def _with_trt_options(path: str | Path, providers: list) -> list:
    """TensorRT builds an engine for exact input shapes. Without a profile, every new batch size
    (1, 8, 32, then a leftover 7) means a rebuild mid-run, which is slow and can fail. One profile
    covering batch 1..32, plus an on-disk engine cache, means one build per model."""
    if "TensorrtExecutionProvider" not in providers:
        return providers
    import onnx

    inp = onnx.load(str(path), load_external_data=False).graph.input[0]
    c, h, w = (d.dim_value for d in inp.type.tensor_type.shape.dim[1:])
    if not (c and h and w):
        return providers  # not a fixed-size image model (the detector): let TensorRT handle it
    shape = lambda n: f"{inp.name}:{n}x{c}x{h}x{w}"
    fp16 = os.environ.get("GLARE_TRT_FP16") == "1"
    # separate caches per precision: ORT reuses a cached engine without checking the fp16 setting
    cache = Path(path).resolve().parent.parent / "artifacts" / ("trt_cache_fp16" if fp16 else "trt_cache")
    cache.mkdir(parents=True, exist_ok=True)
    trt = {"trt_profile_min_shapes": shape(1), "trt_profile_opt_shapes": shape(32), "trt_profile_max_shapes": shape(32),
           "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache), "trt_fp16_enable": fp16,
           "trt_max_workspace_size": 2 << 30}  # 2 GB: the default can exhaust RAM on a laptop/WSL
    return [("TensorrtExecutionProvider", trt) if p == "TensorrtExecutionProvider" else p for p in providers]


@dataclass
class Face:
    box: np.ndarray  # x1, y1, x2, y2
    score: float
    landmarks: np.ndarray  # 5x2


class Detector:
    """SCRFD (InsightFace). Outputs, per stride 8/16/32: scores, box distances, 5-point
    landmark offsets, 2 anchors per location."""

    STRIDES = (8, 16, 32)

    def __init__(self, path: str | Path, size: int = 640, providers=None):
        self.sess = session(path, providers)
        self.size = size
        self.input = self.sess.get_inputs()[0].name

    def detect(self, img_rgb: np.ndarray, threshold: float = 0.5) -> list[Face]:
        import cv2

        h, w = img_rgb.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((self.size, self.size, 3), dtype=np.float32)
        canvas[:nh, :nw] = cv2.resize(img_rgb, (nw, nh))
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.sess.run(None, {self.input: blob})
        n = len(self.STRIDES)
        boxes, scores, kpss = [], [], []
        for i, stride in enumerate(self.STRIDES):
            sc, bb, kp = outs[i][:, 0], outs[i + n] * stride, outs[i + 2 * n] * stride
            g = self.size // stride
            cy, cx = np.mgrid[:g, :g]
            centers = np.stack([cx, cy], -1).reshape(-1, 2).astype(np.float32) * stride
            centers = np.repeat(centers, 2, axis=0)  # 2 anchors
            keep = sc >= threshold
            c, bb, kp = centers[keep], bb[keep], kp[keep]
            boxes.append(np.hstack([c - bb[:, :2], c + bb[:, 2:]]))
            kpss.append((c[:, None, :] + kp.reshape(-1, 5, 2)))
            scores.append(sc[keep])
        boxes, scores, kpss = np.vstack(boxes), np.concatenate(scores), np.vstack(kpss)
        keep = _nms(boxes, scores, 0.4)
        return [Face(boxes[k] / scale, float(scores[k]), kpss[k] / scale) for k in keep]


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        o = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][o <= iou]
    return keep


def preprocess_arcface(faces_rgb_u8: np.ndarray) -> np.ndarray:
    """(N,112,112,3) uint8 RGB -> (N,3,112,112) float32 in [-1, 1]. Same math as the CUDA kernel."""
    x = faces_rgb_u8.astype(np.float32)
    return ((x - 127.5) / 127.5).transpose(0, 3, 1, 2).copy()


class Embedder:
    """ArcFace: aligned 112x112 face -> 512-d unit vector. Same person => high cosine."""

    def __init__(self, path: str | Path, providers=None, threads: int = 0):
        self.sess = session(path, providers, threads)
        self.input = self.sess.get_inputs()[0].name
        self.path = Path(path)

    def embed(self, faces_rgb_u8: np.ndarray, batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(faces_rgb_u8), batch):
            x = preprocess_arcface(faces_rgb_u8[i : i + batch])
            out.append(self.sess.run(None, {self.input: x})[0])
        e = np.vstack(out).astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


EMOTIONS = ("neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt")


class EmotionModel:
    """FER+ emotion classifier. Used ONLY to replicate what 'facial analysis' hiring tools
    do, so we can show how unstable it is. It is never part of the recommended system."""

    def __init__(self, path: str | Path = MODELS / "emotion-ferplus-8.onnx", providers=None):
        self.sess = session(path, providers)
        self.input = self.sess.get_inputs()[0].name

    def probs(self, face_rgb_u8: np.ndarray) -> np.ndarray:
        import cv2

        gray = cv2.cvtColor(face_rgb_u8, cv2.COLOR_RGB2GRAY)
        x = cv2.resize(gray, (64, 64)).astype(np.float32)[None, None]
        logits = self.sess.run(None, {self.input: x})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def affect_score(self, face_rgb_u8: np.ndarray) -> float:
        """A 0-100 'interview affect' score in the style of vendor dashboards: 50 is neutral,
        positive emotions push it up, negative ones down. Every emotion counts, so it
        doesn't pin at 0 or 100 the way a happiness-only score does. Deliberately the
        kind of single number recruiters were shown; never used for any decision here.

            positive = happiness + 0.5 * surprise
            negative = anger + disgust + contempt + 0.5 * (sadness + fear)
            score    = 50 + 50 * (positive - negative)
        """
        p = self.probs(face_rgb_u8)
        pos = p[1] + 0.5 * p[2]
        neg = p[4] + p[5] + p[7] + 0.5 * (p[3] + p[6])
        return float(np.clip(50 + 50 * (pos - neg), 0, 100))
