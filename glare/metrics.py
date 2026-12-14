"""Fairness and accuracy metrics for face verification and selection.

Deployment reality: a company picks ONE threshold for everyone, usually to hit a
target false-match rate (how often an impostor gets through). So we calibrate a
single global threshold on pooled impostor pairs, then ask how that one threshold
treats each group. That's where disparities show up.

FNMR (false non-match rate): a real candidate wrongly told "that's not you".
FMR  (false match rate):     an impostor wrongly accepted.
"""

from __future__ import annotations

import math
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
    fmr_ci: tuple[float, float] = (float("nan"), float("nan"))
    false_rejects: int = 0
    false_accepts: int = 0


@dataclass
class VerificationReport:
    threshold: float
    target_fmr: float
    groups: list[GroupResult] = field(default_factory=list)
    ci_method: str = "wilson"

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
            "ci_method": self.ci_method,
        }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate of k errors out of n. Unlike the textbook p +- 1.96*SE it
    stays sensible at 0 errors, which is most groups' false-accept count at FMR 1e-3."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def person_ci(errors: np.ndarray, people: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for an error rate when pairs come in clumps per person.

    One person contributes ~9 genuine pairs, and if their face is hard, all 9 tend to fail
    together. Treating those as 9 independent coin flips (Wilson) makes intervals too narrow.
    So resample PEOPLE with replacement, keep each person's pairs together, recompute the
    rate, and take the 2.5th/97.5th percentiles. Impostor pairs are clustered by their first
    person, which captures most of the dependence (a two-way bootstrap would be stricter)."""
    errors = np.asarray(errors, bool)
    if not len(errors):
        return (float("nan"), float("nan"))
    ids, inv = np.unique(people, return_inverse=True)
    err_per = np.bincount(inv, weights=errors, minlength=len(ids))
    n_per = np.bincount(inv, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    rates = err_per[draws].sum(1) / n_per[draws].sum(1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return (float(lo), float(hi))


def paired_rate_diff(err_a: np.ndarray, people_a: np.ndarray, err_b: np.ndarray, people_b: np.ndarray,
                     n_boot: int = 2000, seed: int = 0) -> dict:
    """Rate in condition b minus rate in condition a, for the SAME people measured twice
    (bright vs low light). Resampling people jointly keeps each person's two conditions
    together, so their own difficulty cancels out and only the condition's effect is left."""
    shared = np.intersect1d(people_a, people_b)
    ids = {p: i for i, p in enumerate(shared)}

    def per_person(err, ppl):
        keep = np.isin(ppl, shared)
        idx = np.array([ids[p] for p in ppl[keep]], dtype=int)
        return (np.bincount(idx, weights=np.asarray(err, bool)[keep], minlength=len(shared)),
                np.bincount(idx, minlength=len(shared)).astype(float))

    ea, na = per_person(err_a, people_a)
    eb, nb = per_person(err_b, people_b)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(shared), size=(n_boot, len(shared)))
    diffs = eb[draws].sum(1) / nb[draws].sum(1) - ea[draws].sum(1) / na[draws].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"people": len(shared), "rate_a": float(ea.sum() / na.sum()), "rate_b": float(eb.sum() / nb.sum()),
            "diff": float(eb.sum() / nb.sum() - ea.sum() / na.sum()), "diff_ci": (float(lo), float(hi))}


def mcnemar_p(worse: int, better: int) -> float:
    """One-sided exact McNemar test on paired decisions. Two configs scored on the SAME pairs
    only differ on the pairs where their decisions differ: `worse` = new config wrong where
    the old one was right, `better` = the reverse. p = P(at least `worse` of those flips go
    the bad way if each flip were a coin toss)."""
    n = worse + better
    if n == 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) for i in range(worse, n + 1)) / 2 ** n)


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
    scores: dict[str, tuple[np.ndarray, np.ndarray]], target_fmr: float = 1e-3, ci: bool = True,
    people: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> VerificationReport:
    """scores: group -> (genuine_scores, impostor_scores).
    people (optional): group -> (person id per genuine pair, person id per impostor pair).
    With it, intervals resample people (person_ci); without it, Wilson on pairs."""
    pooled = np.concatenate([imp for _, imp in scores.values()])
    thr = threshold_at_fmr(pooled, target_fmr)
    rep = VerificationReport(threshold=thr, target_fmr=target_fmr, ci_method="person bootstrap" if people else "wilson")
    nan = (float("nan"),) * 2
    for g, (gen, imp) in scores.items():
        gen_err, imp_err = np.asarray(gen) < thr, np.asarray(imp) >= thr
        fr, fa = int(gen_err.sum()), int(imp_err.sum())
        if not ci:
            ci_fr = ci_fa = nan
        elif people:
            ci_fr, ci_fa = person_ci(gen_err, people[g][0]), person_ci(imp_err, people[g][1])
        else:
            ci_fr, ci_fa = wilson_ci(fr, len(gen)), wilson_ci(fa, len(imp))
        rep.groups.append(GroupResult(g, len(gen), len(imp), fnmr(gen, thr), fmr_at(imp, thr), ci_fr, ci_fa, fr, fa))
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
