"""Open-loop load generator.

    python -m glare.serving.loadgen --port 7070 --rate 2000 --seconds 10 --procs 2

Each simulated candidate sends frames on a schedule (Poisson arrivals at the target
rate). Latency is measured from the SCHEDULED send time, not the actual one. A
closed-loop tester ("send, wait for reply, send next") quietly slows down when the
server slows down and hides the queueing delay real users feel (coordinated omission).

--sweep runs several rates and reports the highest one that still meets the p99 target:
that's "how many concurrent interviews one box can serve."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import time

import numpy as np


def make_frames(n: int = 64, size: int = 160, seed: int = 0):
    """Random 160x160 'frames' with a plausible face placement (inverse affine)."""
    from glare.align import ARCFACE_TEMPLATE, invert_affine, similarity_transform

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        img = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        lm = (ARCFACE_TEMPLATE - 56) * rng.uniform(1.0, 1.3) + size / 2 + rng.uniform(-8, 8, 2)
        out.append((img, invert_affine(similarity_transform(lm))))
    return out


async def _run(host, port, rate, seconds, conns, seed):
    from glare.serving import protocol as P
    from glare.serving.client import WorkerClient

    client = await WorkerClient(host, port, conns, timeout_s=10).connect()
    frames = make_frames(seed=seed)
    rng = np.random.default_rng(seed)
    n = int(rate * seconds)
    sched = np.cumsum(rng.exponential(1 / rate, n)) if rate > 0 else np.array([])
    lat, status, queue_us, infer_us = [], [], [], []
    start = time.perf_counter() + 0.2

    async def one(i, t):
        img, inv = frames[i % len(frames)]
        try:
            r = await client.embed(img, inv)
            lat.append((time.perf_counter() - (start + t)) * 1000)
            status.append(r.status)
            if r.status == P.OK:
                queue_us.append(r.queue_us)
                infer_us.append(r.infer_us)
        except Exception:
            status.append(-1)

    tasks = []
    for i, t in enumerate(sched):
        delay = start + t - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(i, t)))
    await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - start
    await client.close()
    return {"lat": lat, "status": status, "queue_us": queue_us, "infer_us": infer_us, "elapsed": elapsed, "sent": n}


def _proc(args, out_q):
    out_q.put(asyncio.run(_run(*args)))


def run(host="127.0.0.1", port=7070, rate=1000.0, seconds=5.0, procs=1, conns=4) -> dict:
    """Total offered load = rate, split across procs (each its own event loop)."""
    q = mp.get_context("spawn").Queue()
    ps = [mp.get_context("spawn").Process(target=_proc, args=((host, port, rate / procs, seconds, conns, i), q))
          for i in range(procs)]
    for p in ps:
        p.start()
    parts = [q.get() for _ in ps]
    for p in ps:
        p.join()
    lat = np.concatenate([p["lat"] for p in parts]) if parts else np.array([])
    st = np.concatenate([p["status"] for p in parts])
    qus = np.concatenate([p["queue_us"] for p in parts]) if any(len(p["queue_us"]) for p in parts) else np.array([0])
    ok = int(np.sum(st == 0))
    elapsed = max(p["elapsed"] for p in parts)
    pct = lambda a, x: float(np.percentile(a, x)) if len(a) else float("nan")  # noqa: E731
    return {
        "offered_rps": rate, "achieved_rps": ok / elapsed, "sent": int(sum(p["sent"] for p in parts)),
        "ok": ok, "overloaded": int(np.sum(st == 2)), "errors": int(np.sum((st != 0) & (st != 2))),
        "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90), "p99_ms": pct(lat, 99), "max_ms": pct(lat, 100),
        "worker_queue_p50_ms": pct(qus, 50) / 1000,
    }


def sweep(host, port, rates, seconds, procs, conns, p99_target_ms) -> dict:
    rows, best = [], None
    for r in rates:
        res = run(host, port, r, seconds, procs, conns)
        rows.append(res)
        ok = res["p99_ms"] <= p99_target_ms and res["overloaded"] == 0 and res["errors"] == 0
        print(f"offered {r:7.0f}/s  achieved {res['achieved_rps']:7.0f}/s  p50 {res['p50_ms']:6.1f}  "
              f"p99 {res['p99_ms']:7.1f} ms  overloaded {res['overloaded']:5d}  {'OK' if ok else 'MISS'}", flush=True)
        if ok:
            best = r
        elif best is not None:
            break  # past the knee
    return {"rows": rows, "max_rate_meeting_p99": best, "p99_target_ms": p99_target_ms}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7070)
    ap.add_argument("--rate", type=float, default=1000)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--conns", type=int, default=4)
    ap.add_argument("--sweep", nargs="*", type=float, help="list of rates to try")
    ap.add_argument("--p99", type=float, default=50.0, help="p99 latency target (ms)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = (sweep(a.host, a.port, a.sweep, a.seconds, a.procs, a.conns, a.p99) if a.sweep
           else run(a.host, a.port, a.rate, a.seconds, a.procs, a.conns))
    if not a.sweep:
        print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
