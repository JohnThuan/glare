"""Write golden preprocessing data from the Python reference implementation.

Run from worker/cpp:  python3 tests/make_golden.py
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from glare.align import ARCFACE_TEMPLATE, invert_affine, similarity_transform, warp_bilinear  # noqa: E402

rng = np.random.default_rng(7)
cases = []
for w, h in [(160, 160), (192, 144), (97, 131), (256, 256), (64, 80)]:
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    # a plausible face placement with rotation, plus some landmarks partly off-frame
    scale = rng.uniform(0.6, 2.2)
    ang = rng.uniform(-0.4, 0.4)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    lm = (ARCFACE_TEMPLATE - 56) @ rot.T * scale + [w / 2 + rng.uniform(-20, 20), h / 2 + rng.uniform(-20, 20)]
    m = similarity_transform(lm)
    expect = (warp_bilinear(img.astype(np.float32), m) - 127.5) / 127.5
    cases.append((img, invert_affine(m), expect.transpose(2, 0, 1).astype(np.float32)))

out = Path(__file__).with_name("golden_preprocess.bin")
with out.open("wb") as f:
    f.write(struct.pack("<i", len(cases)))
    for img, inv, _ in cases:
        f.write(struct.pack("<ii", img.shape[1], img.shape[0]))
        f.write(inv.astype("<f4").tobytes())
        f.write(img.tobytes())
    for _, _, e in cases:
        f.write(e.astype("<f4").tobytes())
print("wrote", out, f"({len(cases)} cases)")
