"""End-to-end: start the C++ worker and the Python worker, send the same frames to
both, check they agree with each other AND with the numpy reference. This is what
makes the C++ vs Python benchmark a fair fight: same inputs, same outputs."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from glare.align import warp_bilinear
from glare.serving import protocol as P
from glare.serving.client import WorkerClient
from glare.serving.loadgen import make_frames
from glare.serving.pipelines import sim_embed

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "worker/cpp/build/glare_worker"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port, proc, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode())
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError


@pytest.fixture
def workers():
    procs, ports = [], {}
    fast = ["--sim-base-us", "200", "--sim-per-item-us", "10", "--max-wait-us", "1000", "--sim-preprocess", "cpu"]
    if CPP.exists():
        p = free_port()
        procs.append(subprocess.Popen([str(CPP), "--port", str(p), *fast], stderr=subprocess.PIPE))
        wait_port(p, procs[-1])
        ports["cpp"] = p
    p = free_port()
    procs.append(subprocess.Popen([sys.executable, "-m", "glare.serving.worker", "--port", str(p), *fast],
                                  cwd=ROOT, stderr=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(ROOT)}))
    wait_port(p, procs[-1])
    ports["py"] = p
    yield ports
    for pr in procs:
        pr.terminate()
        pr.wait(5)


def reference(img, inv):
    m = np.linalg.inv(np.vstack([inv, [0, 0, 1]]))[:2].astype(np.float32)  # back to forward matrix
    chw = ((warp_bilinear(img.astype(np.float32), m) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    return sim_embed(chw)[0]


async def _embed_all(port, frames):
    c = await WorkerClient(port=port, connections=2).connect()
    try:
        assert await c.ping()
        rs = await asyncio.gather(*[c.embed(img, inv) for img, inv in frames])  # concurrent: exercises batching
    finally:
        await c.close()
    return rs


def test_workers_agree_with_reference_and_each_other(workers):
    frames = make_frames(24)
    ref = np.stack([reference(i, m) for i, m in frames])
    out = {}
    for name, port in workers.items():
        rs = asyncio.run(_embed_all(port, frames))
        assert all(r.status == P.OK for r in rs), name
        e = np.stack([r.embedding for r in rs])
        cos = np.sum(e * ref, axis=1)
        # C++ reproduces the reference exactly; Python uses OpenCV's fixed-point warp: tiny drift only
        assert cos.min() > (0.99999 if name == "cpp" else 0.999), (name, cos.min())
        out[name] = e
    if "cpp" in out:
        assert np.sum(out["cpp"] * out["py"], axis=1).min() > 0.999


def test_bad_frames_rejected_and_connection_survives(workers):
    async def go(port):
        r, w = await asyncio.open_connection("127.0.0.1", port)
        img = np.zeros((10, 10, 3), np.uint8)
        # w=0 embed request: rejected with BAD_REQUEST, connection stays usable
        bad = P.REQ.pack(P.MAGIC, 7, P.EMBED, 0, 0, 10, 0, *([0.0] * 6), 0)
        w.write(bad + P.encode_request(8, img, np.eye(2, 3)))
        await w.drain()
        got = {}
        for _ in range(2):
            resp, dim = P.parse_response_header(await r.readexactly(P.RESP.size))
            if dim:
                await r.readexactly(4 * dim)
            got[resp.id] = resp.status
        w.close()
        return got

    for port in workers.values():
        assert asyncio.run(go(port)) == {7: P.BAD_REQUEST, 8: P.OK}


def test_batching_actually_batches(workers):
    """Fire 64 requests at once: the worker should run far fewer than 64 batches,
    visible as shared infer_us values."""
    frames = make_frames(64)
    for port in workers.values():
        rs = asyncio.run(_embed_all(port, frames))
        distinct_batches = len({r.infer_us for r in rs})
        assert distinct_batches < 32, distinct_batches
