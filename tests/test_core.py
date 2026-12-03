import numpy as np
import pytest

from glare.align import ARCFACE_TEMPLATE, invert_affine, similarity_transform, warp_bilinear
from glare.metrics import adverse_impact, rank_shift, threshold_at_fmr, verification_report
from glare.report import pareto


# --- alignment ---------------------------------------------------------------

def test_similarity_transform_recovers_known_transform():
    ang, scale, t = np.deg2rad(17), 1.7, np.array([12.0, -5.0])
    r = scale * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    src = (ARCFACE_TEMPLATE - t) @ np.linalg.inv(r).T  # points that map exactly onto the template
    m = similarity_transform(src)
    mapped = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(mapped, ARCFACE_TEMPLATE, atol=1e-3)


def test_inverse_affine_roundtrip():
    m = similarity_transform(ARCFACE_TEMPLATE * 2.3 + 40)
    inv = invert_affine(m)
    p = np.array([[10.0, 20.0], [100.0, 7.0]])
    fwd = p @ m[:, :2].T + m[:, 2]
    back = fwd @ inv[:, :2].T + inv[:, 2]
    assert np.allclose(back, p, atol=1e-3)


def test_reference_warp_matches_opencv():
    import cv2

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 260, 3)).astype(np.uint8)
    m = similarity_transform(ARCFACE_TEMPLATE * 2.1 + [60, 70])
    ref = warp_bilinear(img.astype(np.float32), m)
    cv = cv2.warpAffine(img.astype(np.float32), m, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)
    # interior pixels must agree (opencv uses fixed-point weights, so allow tiny error)
    assert np.abs(ref[5:-5, 5:-5] - cv[5:-5, 5:-5]).max() < 1.0


# --- metrics -----------------------------------------------------------------

def test_threshold_hits_target_fmr():
    imp = np.random.default_rng(1).normal(0, 0.1, 100_000)
    thr = threshold_at_fmr(imp, 1e-3)
    assert np.mean(imp >= thr) <= 1e-3
    assert np.mean(imp >= thr) > 0.5e-3  # and not wildly conservative


def test_single_threshold_exposes_group_gap():
    rng = np.random.default_rng(2)
    scores = {
        "easy": (rng.normal(0.7, 0.1, 5000), rng.normal(0.0, 0.1, 5000)),
        "hard": (rng.normal(0.45, 0.1, 5000), rng.normal(0.0, 0.1, 5000)),  # genuine pairs score lower
    }
    rep = verification_report(scores, 1e-3, ci=False)
    fn = {g.group: g.fnmr for g in rep.groups}
    assert fn["hard"] > fn["easy"] * 5
    assert rep.worst_group() == "hard"
    assert rep.fnmr_gap == pytest.approx(fn["hard"] - fn["easy"])


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(3)
    rep = verification_report({"g": (rng.normal(0.5, 0.1, 2000), rng.normal(0, 0.1, 2000))}, 1e-2)
    g = rep.groups[0]
    assert g.fnmr_ci[0] <= g.fnmr <= g.fnmr_ci[1]


def test_four_fifths_rule():
    out = adverse_impact({"a": np.array([1] * 50 + [0] * 50), "b": np.array([1] * 30 + [0] * 70)})
    assert out["min_ratio"] == pytest.approx(0.6)
    assert out["worst_group"] == "b" and not out["passes_four_fifths"]
    assert adverse_impact({"a": np.ones(10), "b": np.ones(10)})["passes_four_fifths"]


def test_rank_shift():
    assert rank_shift([3, 2, 1], [3, 2, 1])["mean_shift"] == 0
    assert rank_shift([3, 2, 1], [1, 2, 3])["max_shift"] == 2


# --- report ------------------------------------------------------------------

def _row(name, lat, gap):
    return {"config": {"name": name}, "latency": {"batches": {"1": {"p50_ms": lat}}}, "verification": {"fnmr_gap": gap}}


def test_pareto_drops_dominated_configs():
    rows = [_row("fast_unfair", 1, 0.05), _row("slow_fair", 10, 0.01), _row("dominated", 12, 0.04), _row("mid", 5, 0.02)]
    assert [r["config"]["name"] for r in pareto(rows)] == ["fast_unfair", "mid", "slow_fair"]
