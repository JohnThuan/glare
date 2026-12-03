"""Model variants for the speed-vs-fairness sweep.

A "config" is everything that changes speed: backbone, numeric precision, INT8
calibration (method AND which faces were used to calibrate), and input resolution.

The calibration-set experiment is the interesting one. INT8 needs a few hundred
sample faces to pick its number ranges. If those faces come mostly from one group
(which is what happens when someone grabs "whatever images were handy"), does the
quantized model get worse specifically for everyone else? Nobody calibrating a
production model thinks about this. We measure it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from glare.models import MODELS, preprocess_arcface

BACKBONES = {
    "r50": MODELS / "buffalo_l/w600k_r50.onnx",  # ArcFace ResNet-50, 166 MB
    "mbf": MODELS / "buffalo_s/w600k_mbf.onnx",  # MobileFaceNet, 13 MB
}
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


@dataclass(frozen=True)
class Config:
    backbone: str = "r50"
    precision: str = "fp32"  # fp32 | fp16 | int8
    calib_method: str = "minmax"  # minmax | entropy | percentile (int8 only)
    calib_groups: tuple[str, ...] = ()  # () = balanced across all groups
    input_px: int = 112  # <112 simulates a low-res camera: face is captured small, then upscaled
    placement: str = "server"  # label only: server | edge (edge runs the same file in the browser)

    @property
    def name(self) -> str:
        parts = [self.backbone, self.precision]
        if self.precision == "int8":
            parts.append(self.calib_method)
            parts.append("calib-" + ("+".join(self.calib_groups) if self.calib_groups else "balanced"))
        if self.input_px != 112:
            parts.append(f"{self.input_px}px")
        if self.placement != "server":
            parts.append(self.placement)
        return "_".join(parts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["calib_groups"] = list(self.calib_groups)
        d["name"] = self.name
        return d

    @staticmethod
    def from_dict(d: dict) -> "Config":
        d = {k: v for k, v in d.items() if k != "name"}
        d["calib_groups"] = tuple(d.get("calib_groups", ()))
        return Config(**d)


def degrade_resolution(faces: np.ndarray, px: int) -> np.ndarray:
    """Capture at px x px, upscale back to 112: what a far-away or cheap camera gives you."""
    if px == 112:
        return faces
    import cv2

    return np.stack([cv2.resize(cv2.resize(f, (px, px), interpolation=cv2.INTER_AREA), (112, 112),
                                interpolation=cv2.INTER_LINEAR) for f in faces])


def build(cfg: Config, calib_faces: dict[str, np.ndarray] | None = None, n_calib: int = 256) -> Path:
    """Return the path of an ONNX file for this config, building and caching it if needed."""
    src = BACKBONES[cfg.backbone]
    if cfg.precision == "fp32":
        return src
    ARTIFACTS.mkdir(exist_ok=True)
    calib = None
    parts = [cfg.backbone, cfg.precision, cfg.calib_method, list(cfg.calib_groups)]
    if cfg.precision == "int8":
        if not calib_faces:
            raise ValueError("int8 needs calibration faces")
        calib = _calibration_set(calib_faces, cfg.calib_groups, n_calib)
        # The key MUST include the calibration faces themselves, not just the config name:
        # an earlier version keyed on the name only and silently reused a model calibrated
        # on a different dataset.
        parts.append(hashlib.sha1(calib.tobytes()).hexdigest())
    key = hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:10]
    out = ARTIFACTS / f"{cfg.backbone}_{cfg.precision}_{key}.onnx"
    if out.exists():
        return out
    if cfg.precision == "fp16":
        _to_fp16(src, out)
    elif cfg.precision == "int8":
        _to_int8(src, out, calib, cfg.calib_method)
    else:
        raise ValueError(f"unknown precision {cfg.precision}")
    return out


def _to_fp16(src: Path, out: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    m = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(m, str(out))


def _calibration_set(faces: dict[str, np.ndarray], groups: tuple[str, ...], n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    use = list(groups) or sorted(faces)
    per = max(1, n // len(use))
    picks = []
    for g in use:
        pool = faces[g]
        picks.append(pool[rng.choice(len(pool), size=min(per, len(pool)), replace=False)])
    return np.concatenate(picks)


def _to_int8(src: Path, out: Path, calib: np.ndarray, method: str) -> None:
    """Static INT8 in QDQ format: the same file runs on ONNX Runtime CPU *and* TensorRT,
    which reads QDQ nodes directly, so CPU and GPU numbers come from one artifact.
    Signed (symmetric) activations on purpose: TensorRT requires them. On x86 CPUs ONNX
    Runtime prefers unsigned activations (measured ~25% faster there), a cost we accept."""
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    import onnx
    from onnx import version_converter

    # These 2021 models use an old opset; per-channel quantization needs >= 13.
    up = out.with_suffix(".op13.onnx")
    m = onnx.load(str(src))
    if max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) < 13:
        m = version_converter.convert_version(m, 13)
    onnx.save(m, str(up))
    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(up), str(pre), skip_symbolic_shape=True)
    up.unlink(missing_ok=True)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input.1": preprocess_arcface(calib[i : i + 1])} for i in range(len(calib))])

        def get_next(self):
            return next(self.it, None)

    quantize_static(
        str(pre), str(out), Reader(),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method={"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
                          "percentile": CalibrationMethod.Percentile}[method],
        # Otherwise every layer's activations for all calibration faces sit in RAM at once
        # (OOM-killed on a 7 GB box). Process them in chunks. The chunk size must NOT divide
        # the number of faces: ONNX Runtime then ends on an empty chunk and raises
        # "No data is collected."
        extra_options={"CalibMaxIntermediateOutputs": 16 if len(calib) % 16 else 15},
    )
    pre.unlink(missing_ok=True)
    for extra in out.parent.glob("*.onnx.data"):
        extra.unlink(missing_ok=True)


def default_grid(groups: list[str]) -> list[Config]:
    """The sweep shown on the Pareto chart."""
    grid = [Config("r50", "fp32"), Config("r50", "fp16"), Config("mbf", "fp32"), Config("mbf", "fp16"),
            Config("r50", "fp32", input_px=64), Config("mbf", "fp32", input_px=64)]
    for bb in ("r50", "mbf"):
        for m in ("minmax", "percentile", "entropy"):
            grid.append(Config(bb, "int8", m))
        for g in groups:  # calibrate on ONE group only
            grid.append(Config(bb, "int8", "minmax", (g,)))
    return grid


@dataclass
class Result:
    config: dict
    latency: dict = field(default_factory=dict)
    verification: dict = field(default_factory=dict)
    model_mb: float = 0.0
