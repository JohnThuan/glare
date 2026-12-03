"""Download the pretrained models (InsightFace buffalo_l/buffalo_s, FER+) and patch them.

Patch: the ArcFace files declare their output batch as a fixed 1 even though they
accept any batch. Dynamic batching (and TensorRT optimization profiles) need the
batch dimension declared as dynamic, so we rewrite it to a symbolic 'N'.
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from glare.models import MODELS

URLS = {
    "buffalo_l.zip": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "buffalo_s.zip": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
    "emotion-ferplus-8.onnx": "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
}
KEEP = {"det_10g.onnx", "det_500m.onnx", "w600k_r50.onnx", "w600k_mbf.onnx"}


def make_batch_dynamic(path: Path, outputs_only: bool = False) -> None:
    """Rewrite the first dimension of inputs/outputs as symbolic. For ArcFace that's the
    batch; for the SCRFD detector it's the anchor count, which depends on input size
    (the files declare 640x640 counts; the browser runs at 320)."""
    import onnx

    m = onnx.load(str(path))
    changed = False
    tensors = list(m.graph.output) if outputs_only else list(m.graph.input) + list(m.graph.output)
    for t in tensors:
        d = t.type.tensor_type.shape.dim
        if d and not d[0].dim_param:
            d[0].ClearField("dim_value")
            d[0].dim_param = "N"
            changed = True
    if changed:
        onnx.save(m, str(path))


def fetch() -> None:
    MODELS.mkdir(exist_ok=True)
    for name, url in URLS.items():
        dest = MODELS / name
        if name.endswith(".zip"):
            folder = MODELS / name[:-4]
            if folder.exists():
                continue
            print("downloading", url)
            urllib.request.urlretrieve(url, dest)
            with zipfile.ZipFile(dest) as z:
                for member in z.namelist():
                    if Path(member).name in KEEP:
                        folder.mkdir(exist_ok=True)
                        (folder / Path(member).name).write_bytes(z.read(member))
            dest.unlink()
        elif not dest.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, dest)
    for f in ("buffalo_l/w600k_r50.onnx", "buffalo_s/w600k_mbf.onnx"):
        make_batch_dynamic(MODELS / f)
    for f in ("buffalo_l/det_10g.onnx", "buffalo_s/det_500m.onnx"):
        make_batch_dynamic(MODELS / f, outputs_only=True)
    # the browser demo loads the small models from web/models/
    web = MODELS.parent / "web" / "models"
    web.mkdir(parents=True, exist_ok=True)
    for f in ("buffalo_s/det_500m.onnx", "buffalo_s/w600k_mbf.onnx", "emotion-ferplus-8.onnx"):
        link = web / Path(f).name
        if not link.exists():
            link.symlink_to((MODELS / f).resolve())
    print("models ready in", MODELS)


if __name__ == "__main__":
    fetch()
