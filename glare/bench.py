"""Latency benchmarking. Reports p50/p99 per batch size plus throughput.

p99 matters more than average for a live interview: one slow frame in a hundred is
the candidate staring at a spinner. Warmup runs are discarded (first runs pay for
memory allocation and kernel selection)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from glare.models import session


def bench(model: str | Path, batch_sizes=(1, 8, 32), iters: int = 30, warmup: int = 5,
          providers=None, threads: int = 0) -> dict:
    sess = session(model, providers, threads)
    name = sess.get_inputs()[0].name
    out = {"provider": sess.get_providers()[0], "batches": {}}
    rng = np.random.default_rng(0)
    for b in batch_sizes:
        x = rng.uniform(-1, 1, (b, 3, 112, 112)).astype(np.float32)
        for _ in range(warmup):
            sess.run(None, {name: x})
        t = []
        for _ in range(iters):
            s = time.perf_counter()
            sess.run(None, {name: x})
            t.append((time.perf_counter() - s) * 1000)
        t = np.array(t)
        out["batches"][str(b)] = {
            "p50_ms": float(np.percentile(t, 50)),
            "p99_ms": float(np.percentile(t, 99)),
            "faces_per_s": float(b / (np.median(t) / 1000)),
        }
    return out
