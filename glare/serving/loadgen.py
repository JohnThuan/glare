"""Open-loop load generator.

    python -m glare.serving.loadgen --port 7070 --rate 2000 --seconds 10 --procs 2

Each simulated candidate sends frames on a schedule (Poisson arrivals at the target
rate). Latency is measured from the SCHEDULED send time, not the actual one. A
closed-loop tester ("send, wait for reply, send next") quietly slows down when the
server slows down and hides the queueing delay real users feel (coordinated omission).

--sweep runs several rates and reports the highest one that still meets the p99 target:
that's "how many concurrent interviews one box can serve." It stops once the server
is saturated (achieved well below offered): past that point every higher rate only
piles up work and tells you nothing new.

In-flight requests per process are capped (--max-inflight). A request that would go
over the cap is counted as shed instead of queued forever in the client: open-loop
semantics stay intact, and the generator can't run the machine out of memory.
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


SHED = -2  # dropped by the client because too many requests were already in flight


async def _run(host, port, rate, seconds, conns, seed, max_inflight=2048):
    from glare.serving import protocol as P
    from glare.serving.client import WorkerClient

    client = await WorkerClient(host, port, conns, timeout_s=10).connect()
    frames = make_frames(seed=seed)
    rng = np.random.default_rng(seed)
    n = int(rate * seconds)
    sched = np.cumsum(rng.exponential(1 / rate, n)) if rate > 0 else np.array([])
    lat, status, queue_us, infer_us = [], [], [], []
    start = time.perf_counter() + 0.2
    inflight = 0

    async def one(i, t):
        nonlocal inflight
        inflight += 1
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
        finally:
            inflight -= 1

    tasks = []
    for i, t in enumerate(sched):
        delay = start + t - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        if inflight >= max_inflight:
            status.append(SHED)
            continue
        tasks.append(asyncio.create_task(one(i, t)))
    await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - start
    await client.close()
    return {"lat": lat, "status": status, "queue_us": queue_us, "infer_us": infer_us, "elapsed": elapsed, "sent": n}


def _proc(args, out_q):
    try:
        out_q.put(asyncio.run(_run(*args)))
    except Exception as e:  # always answer, or the parent waits on q.get() forever
        print(f"load process failed: {e!r}", flush=True)
        out_q.put({"lat": [], "status": [-1], "queue_us": [], "infer_us": [], "elapsed": 1.0, "sent": 0})


def run(host="127.0.0.1", port=7070, rate=1000.0, seconds=5.0, procs=1, conns=4, max_inflight=2048) -> dict:
    """Total offered load = rate, split across procs (each its own event loop)."""
    q = mp.get_context("spawn").Queue()
    ps = [mp.get_context("spawn").Process(target=_proc, args=((host, port, rate / procs, seconds, conns, i, max_inflight), q))
          for i in range(procs)]
    for p in ps:
        p.start()
    parts = [q.get() for _ in ps]
    for p in ps:
        p.join()
    lat = np.concatenate([p["lat"] for p in parts]) if parts else np.array([])
    st = np.concatenate([p["status"] for p in parts])
    qus = np.concatenate([p["queue_us"] for p in parts]) if any(len(p["queue_us"]) for p in parts) else np.array([0])
    ius = np.concatenate([p["infer_us"] for p in parts]) if any(len(p["infer_us"]) for p in parts) else np.array([0])
    ok = int(np.sum(st == 0))
    elapsed = max(p["elapsed"] for p in parts)
    pct = lambda a, x: float(np.percentile(a, x)) if len(a) else float("nan")  # noqa: E731
    return {
        "offered_rps": rate, "achieved_rps": ok / elapsed, "sent": int(sum(p["sent"] for p in parts)),
        "ok": ok, "overloaded": int(np.sum(st == 2)), "shed_by_client": int(np.sum(st == SHED)),
        "errors": int(np.sum((st != 0) & (st != 2) & (st != SHED))),
        "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90), "p99_ms": pct(lat, 99), "max_ms": pct(lat, 100),
        # Where the time goes, as the worker reports it: waiting for a batch vs running it.
        "worker_queue_p50_ms": pct(qus, 50) / 1000, "worker_queue_p99_ms": pct(qus, 99) / 1000,
        "worker_infer_p50_ms": pct(ius, 50) / 1000, "worker_infer_p99_ms": pct(ius, 99) / 1000,
    }


def sweep(host, port, rates, seconds, procs, conns, p99_target_ms, max_inflight=2048) -> dict:
    rows, best = [], None
    if rates:  # warm-up, not recorded: the first requests pay one-time costs (CUDA contexts, lazy init)
        run(host, port, rates[0], 3.0, procs, conns, max_inflight)
    for r in rates:
        res = run(host, port, r, seconds, procs, conns, max_inflight)
        rows.append(res)
        bad = res["overloaded"] + res["shed_by_client"] + res["errors"]
        ok = res["p99_ms"] <= p99_target_ms and bad == 0
        print(f"offered {r:7.0f}/s  achieved {res['achieved_rps']:7.0f}/s  p50 {res['p50_ms']:6.1f}  "
              f"p99 {res['p99_ms']:7.1f} ms  infer p50 {res['worker_infer_p50_ms']:5.1f} ms  "
              f"queue p50 {res['worker_queue_p50_ms']:6.1f} ms  dropped {bad:5d}  {'OK' if ok else 'MISS'}", flush=True)
        if ok:
            best = r
        if res["achieved_rps"] < 0.8 * r:
            break  # saturated: higher rates only pile up more work
    peak = max((x["achieved_rps"] for x in rows), default=0.0)
    return {"rows": rows, "max_rate_meeting_p99": best, "p99_target_ms": p99_target_ms, "peak_achieved_rps": peak}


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
    ap.add_argument("--max-inflight", type=int, default=2048, help="per process; over it, requests are shed")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = (sweep(a.host, a.port, a.sweep, a.seconds, a.procs, a.conns, a.p99, a.max_inflight) if a.sweep
           else run(a.host, a.port, a.rate, a.seconds, a.procs, a.conns, a.max_inflight))
    if not a.sweep:
        print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
