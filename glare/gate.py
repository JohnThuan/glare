"""Fairness gate: block a model change that makes any group measurably worse.

Treats per-group error rates like a latency SLO. A candidate config (FP16, INT8, a new
backbone...) is compared with the baseline on the SAME pairs, each at its own threshold
calibrated to the same target false-match rate, the way it would actually be deployed.

Because the pairs are shared, the right test is McNemar's, not a two-sample test: only
the pairs where the two configs disagree carry information. A group fails when
  1. its false-reject or false-accept rate went up by more than --tolerance (relative), and
  2. that rise is unlikely to be noise (one-sided exact McNemar, Bonferroni-corrected).
Both are needed: (1) alone fails on noise, (2) alone fails on tiny real changes nobody
would notice. Exit code 1 if anything fails, so CI or a deploy script can stop on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glare.metrics import mcnemar_p, threshold_at_fmr
from glare.sweep import load_scores


@dataclass
class Check:
    group: str
    kind: str  # "false rejects" | "false accepts"
    n: int
    base_errors: int
    cand_errors: int
    got_worse: int  # pairs the candidate gets wrong and the baseline got right
    got_better: int
    p: float
    failed: bool

    def line(self) -> str:
        b, c = self.base_errors / self.n, self.cand_errors / self.n
        flag = "FAIL" if self.failed else "ok"
        return (f"{flag:4s}  {self.group:22s} {self.kind:13s} {b*100:7.3f}% -> {c*100:7.3f}%  "
                f"({self.base_errors}->{self.cand_errors} of {self.n}; flips +{self.got_worse}/-{self.got_better}, p={self.p:.2g})")


def compare(base: dict, cand: dict, target_fmr: float = 1e-3, tolerance: float = 0.10,
            alpha: float = 0.05) -> list[Check]:
    if base.keys() != cand.keys():
        raise ValueError(f"different groups: {sorted(base)} vs {sorted(cand)}")
    t_base = threshold_at_fmr(np.concatenate([imp for _, imp in base.values()]), target_fmr)
    t_cand = threshold_at_fmr(np.concatenate([imp for _, imp in cand.values()]), target_fmr)
    n_tests = 2 * len(base)
    checks = []
    for g in sorted(base):
        for kind, i, wrong in (("false rejects", 0, lambda s, t: s < t), ("false accepts", 1, lambda s, t: s >= t)):
            # float64: with float32 scores numpy would round the threshold down to float32 too
            bs, cs = np.asarray(base[g][i], np.float64), np.asarray(cand[g][i], np.float64)
            if len(bs) != len(cs):
                raise ValueError(f"{g}: configs were scored on different pairs ({len(bs)} vs {len(cs)})")
            if not len(bs):
                continue
            bw, cw = wrong(bs, t_base), wrong(cs, t_cand)
            worse, better = int(np.sum(cw & ~bw)), int(np.sum(bw & ~cw))
            be, ce = int(bw.sum()), int(cw.sum())
            p = mcnemar_p(worse, better)
            rose = ce > be * (1 + tolerance) and ce - be >= 2
            checks.append(Check(g, kind, len(bs), be, ce, worse, better, p, rose and p < alpha / n_tests))
    return checks


def gate(scores_dir: str | Path, baseline: str | None = None, candidates: list[str] | None = None,
         target_fmr: float = 1e-3, tolerance: float = 0.10, alpha: float = 0.05, log=print) -> bool:
    """baseline=None compares each config with the FP32 model of its own backbone
    (mbf_fp16 vs mbf_fp32, r50_int8_... vs r50_fp32)."""
    d = Path(scores_dir)
    have = sorted(p.stem for p in d.glob("*.npz"))
    if not have:
        raise FileNotFoundError(f"no scores in {d}. Re-run the sweep; results from before the gate existed have none.")
    names = candidates or have
    ok = True
    for name in names:
        base_name = baseline or name.split("_")[0] + "_fp32"
        if name == base_name:
            continue
        if base_name not in have:
            log(f"\nskip {name}: no baseline {base_name} in {d}")
            continue
        checks = compare(load_scores(d / f"{base_name}.npz"), load_scores(d / f"{name}.npz"), target_fmr, tolerance, alpha)
        failed = [c for c in checks if c.failed]
        log(f"\n{name} vs {base_name}: {'BLOCKED' if failed else 'passes'}")
        for c in checks:
            log("  " + c.line())
        ok &= not failed
    return ok
