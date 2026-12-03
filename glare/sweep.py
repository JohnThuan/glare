"""Run every config: build the model variant, time it, score all pairs, measure fairness.

Output: one JSON line per config in results.jsonl, which report.py turns into the
Pareto chart (speed vs fairness gap) and the board table.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from glare.bench import bench
from glare.data import GroupData
from glare.metrics import verification_report
from glare.models import Embedder
from glare.variants import Config, Result, build, degrade_resolution


def score_pairs(emb: Embedder, data: dict[str, GroupData], input_px: int = 112) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for g, gd in data.items():
        e = emb.embed(degrade_resolution(gd.faces, input_px))
        gen, imp = [], []
        for a, b, y in gd.usable_pairs():
            s = float(e[gd.index[a]] @ e[gd.index[b]])
            (gen if y else imp).append(s)
        out[g] = (np.array(gen), np.array(imp))
    return out


def run_config(cfg: Config, data: dict[str, GroupData], target_fmr: float, providers=None,
               batch_sizes=(1, 8, 32), iters: int = 30) -> Result:
    calib = {g: gd.faces for g, gd in data.items()}
    path = build(cfg, calib)
    r = Result(config=cfg.to_dict(), model_mb=round(Path(path).stat().st_size / 1e6, 1))
    r.latency = bench(path, batch_sizes, iters=iters, providers=providers)
    scores = score_pairs(Embedder(path, providers), data, cfg.input_px)
    r.verification = verification_report(scores, target_fmr).to_dict()
    r.verification["failure_to_enroll"] = {g: gd.failure_rate for g, gd in data.items()}
    return r


def run(configs: list[Config], data: dict[str, GroupData], out: str | Path, target_fmr: float = 1e-3,
        providers=None, batch_sizes=(1, 8, 32), iters: int = 30, log=print) -> list[Result]:
    out = Path(out)
    done = set()
    if out.exists():  # resume: skip configs already measured
        done = {json.loads(l)["config"]["name"] for l in out.read_text().splitlines() if l.strip()}
    results = []
    for cfg in configs:
        if cfg.name in done:
            log(f"skip {cfg.name} (already in {out.name})")
            continue
        t = time.time()
        r = run_config(cfg, data, target_fmr, providers, batch_sizes, iters)
        with out.open("a") as f:
            f.write(json.dumps(r.__dict__) + "\n")
        v = r.verification
        b1 = r.latency["batches"][str(batch_sizes[0])]
        log(f"{cfg.name:42s} p50 {b1['p50_ms']:7.2f} ms  FNMR gap {v['fnmr_gap']*100:6.2f} pts  "
            f"worst {v['worst_group']:10s} ({time.time()-t:.0f}s)")
        results.append(r)
    return results
