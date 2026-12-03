"""Capture-condition tests: same face, different lamp / webcam / glasses.

Two uses:
1. Facial ANALYSIS (the thing we recommend against): does the 'affect' score
   move when nothing about the person changed? If so it's scoring the camera.
2. Facial VERIFICATION (the thing we recommend, narrowly): do bad conditions push
   real candidates below the match threshold, and more for some groups?
"""

from __future__ import annotations

import numpy as np


def dim(img: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    """Dim room: gamma > 1 darkens midtones like an underexposed webcam."""
    return (255 * (img / 255.0) ** gamma).astype(np.uint8)


def backlit(img: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Window behind the candidate: face darker, edges brighter."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    mask = np.clip(1 - strength * (1 - np.clip(r, 0, 1)), 0, 1)[..., None]
    return np.clip(img * mask + 255 * (1 - mask) * 0.15, 0, 255).astype(np.uint8)


def cheap_webcam(img: np.ndarray, quality: int = 25, px: int = 48) -> np.ndarray:
    """Low resolution + heavy JPEG compression."""
    import cv2

    small = cv2.resize(img, (px, px), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.resize(cv2.imdecode(enc, cv2.IMREAD_UNCHANGED), img.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def motion_blur(img: np.ndarray, k: int = 9) -> np.ndarray:
    import cv2

    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def glasses(img: np.ndarray) -> np.ndarray:
    """Dark band across the eye line of an ARCFACE-ALIGNED 112x112 face (eyes sit near y=51)."""
    out = img.copy()
    s = img.shape[0] / 112
    y0, y1 = int(44 * s), int(59 * s)
    out[y0:y1, int(26 * s):int(86 * s)] = (out[y0:y1, int(26 * s):int(86 * s)] * 0.25).astype(np.uint8)
    return out


PERTURBATIONS = {
    "dim lamp": dim,
    "backlit window": backlit,
    "cheap webcam": cheap_webcam,
    "motion blur": motion_blur,
    "glasses": glasses,
}


def analysis_instability(model, faces: np.ndarray) -> dict:
    """For each perturbation: how much does the analysis score move, and how far do
    candidates move in a ranking when ONLY the capture conditions change?"""
    from glare.metrics import rank_shift

    base = np.array([model.affect_score(f) for f in faces])
    out = {"baseline_mean": float(base.mean()), "perturbations": {}}
    for name, fn in PERTURBATIONS.items():
        after = np.array([model.affect_score(fn(f)) for f in faces])
        out["perturbations"][name] = {
            "mean_abs_change": float(np.abs(after - base).mean()),
            "max_abs_change": float(np.abs(after - base).max()),
            **rank_shift(base, after),
        }
    return out


def verification_under_conditions(emb, data, target_fmr: float = 1e-3) -> dict:
    """Calibrate the threshold on clean images, then degrade the PROBE photo of each
    genuine pair (the live interview frame) and see who gets rejected."""
    from glare.metrics import threshold_at_fmr

    clean = {}
    for g, gd in data.items():
        e = emb.embed(gd.faces)
        clean[g] = (gd, e)
    pooled_imp = np.concatenate([
        [float(e[gd.index[a]] @ e[gd.index[b]]) for a, b, y in gd.usable_pairs() if not y] for gd, e in clean.values()
    ])
    thr = threshold_at_fmr(pooled_imp, target_fmr)
    out = {"threshold": thr, "conditions": {}}
    for name, fn in [("clean", None), *PERTURBATIONS.items()]:
        per = {}
        for g, (gd, e) in clean.items():
            gen = [(a, b) for a, b, y in gd.usable_pairs() if y]
            if not gen:
                continue
            probes = np.stack([gd.faces[gd.index[b]] if fn is None else fn(gd.faces[gd.index[b]]) for _, b in gen])
            pe = emb.embed(probes)
            s = np.array([float(e[gd.index[a]] @ pe[i]) for i, (a, _) in enumerate(gen)])
            per[g] = float(np.mean(s < thr))
        out["conditions"][name] = {"fnmr": per, "gap": max(per.values()) - min(per.values())}
    return out
