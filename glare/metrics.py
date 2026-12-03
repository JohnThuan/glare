"""Fairness and accuracy metrics for face verification and selection.

Deployment reality: a company picks ONE threshold for everyone, usually to hit a
target false-match rate (how often an impostor gets through). So we calibrate a
single global threshold on pooled impostor pairs, then ask how that one threshold
treats each group. That's where disparities show up.

FNMR (false non-match rate): a real candidate wrongly told "that's not you".
FMR  (false match rate):     an impostor wrongly accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def threshold_at_fmr(impostor_scores: np.ndarray, fmr: float) -> float:
    """Smallest threshold whose false-match rate on these impostors is <= fmr."""
    s = np.sort(np.asarray(impostor_scores, dtype=np.float64))
    if not len(s):
        raise ValueError("need impostor pairs to calibrate a threshold")
    k = int(np.ceil((1.0 - fmr) * len(s))) - 1
    k = min(max(k, 0), len(s) - 1)
    return float(np.nextafter(s[k], np.inf))


def fnmr(genuine: np.ndarray, thr: float) -> float:
    return float(np.mean(np.asarray(genuine) < thr)) if len(genuine) else float("nan")


def fmr_at(impostor: np.ndarray, thr: float) -> float:
    return float(np.mean(np.asarray(impostor) >= thr)) if len(impostor) else float("nan")


@dataclass
class GroupResult:
    group: str
    n_genuine: int
    n_impostor: int
    fnmr: float
    fmr: float
    fnmr_ci: tuple[float, float]


@dataclass
class VerificationReport:
    threshold: float
    target_fmr: float
    groups: list[GroupResult] = field(default_factory=list)

    @property
    def fnmr_gap(self) -> float:
        v = [g.fnmr for g in self.groups]
        return max(v) - min(v)

    @property
    def fnmr_ratio(self) -> float:
        v = [g.fnmr for g in self.groups]
        return max(v) / max(min(v), 1e-9)

    @property
    def fmr_ratio(self) -> float:
        v = [g.fmr for g in self.groups]
        return max(v) / max(min(v), 1e-9)

    def worst_group(self) -> str:
        return max(self.groups, key=lambda g: g.fnmr).group

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "target_fmr": self.target_fmr,
            "fnmr_gap": self.fnmr_gap,
            "fnmr_ratio": self.fnmr_ratio,
            "fmr_ratio": self.fmr_ratio,
            "worst_group": self.worst_group(),
            "groups": [g.__dict__ for g in self.groups],
        }


def bootstrap_ci(values: np.ndarray, stat, n: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap. With a few thousand pairs per group, small FNMR differences
    can be noise, so every number on the board slide carries an interval."""
    values = np.asarray(values)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))


def verification_report(
    scores: dict[str, tuple[np.ndarray, np.ndarray]], target_fmr: float = 1e-3, ci: bool = True
) -> VerificationReport:
    """scores: group -> (genuine_scores, impostor_scores)."""
    pooled = np.concatenate([imp for _, imp in scores.values()])
    thr = threshold_at_fmr(pooled, target_fmr)
    rep = VerificationReport(threshold=thr, target_fmr=target_fmr)
    for g, (gen, imp) in scores.items():
        interval = bootstrap_ci(gen, lambda v: np.mean(v < thr)) if ci else (float("nan"),) * 2
        rep.groups.append(GroupResult(g, len(gen), len(imp), fnmr(gen, thr), fmr_at(imp, thr), interval))
    return rep


def adverse_impact(selected: dict[str, np.ndarray]) -> dict:
    """EEOC four-fifths rule. selected: group -> boolean array (advanced or not).
    Impact ratio = lowest group selection rate / highest. Below 0.8 is the classic red flag."""
    rates = {g: float(np.mean(v)) for g, v in selected.items() if len(v)}
    hi = max(rates.values())
    ratios = {g: (r / hi if hi else float("nan")) for g, r in rates.items()}
    worst = min(ratios, key=ratios.get)
    return {"rates": rates, "ratios": ratios, "min_ratio": ratios[worst], "worst_group": worst,
            "passes_four_fifths": ratios[worst] >= 0.8}


def rank_shift(before: np.ndarray, after: np.ndarray) -> dict:
    """How far candidates move in the ranking when only the capture conditions change."""
    rb = np.argsort(np.argsort(-np.asarray(before)))
    ra = np.argsort(np.argsort(-np.asarray(after)))
    d = np.abs(rb - ra)
    return {"mean_shift": float(d.mean()), "max_shift": int(d.max()), "n": int(len(d))}
