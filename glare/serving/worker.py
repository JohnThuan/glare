"""Python inference worker: same protocol and same dynamic-batching policy as the C++ one.

    python -m glare.serving.worker --backend sim
    python -m glare.serving.worker --backend ort --model models/buffalo_l/w600k_r50.onnx [--gpu]

asyncio handles the sockets; batches run in a thread pool so the event loop keeps
reading requests while the model runs (ONNX Runtime and time.sleep release the GIL).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from glare.serving import protocol as P

log = logging.getLogger("glare.worker")


class Batcher:
    """asyncio twin of worker/cpp/include/glare/batcher.hpp."""

    def __init__(self, max_batch: int, max_wait_s: float, max_queue: int):
        self.max_batch, self.max_wait, self.max_queue = max_batch, max_wait_s, max_queue
        self.q: asyncio.Queue = asyncio.Queue()

    def push(self, item) -> bool:
        if self.q.qsize() >= self.max_queue:
            return False
        self.q.put_nowait((item, time.perf_counter()))
        return True

    async def pop_batch(self) -> list:
        first = await self.q.get()
        batch = [first]
        deadline = first[1] + self.max_wait
        while len(batch) < self.max_batch:
            while len(batch) < self.max_batch and not self.q.empty():
                batch.append(self.q.get_nowait())
            if len(batch) >= self.max_batch:
                break
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.q.get(), left))
            except asyncio.TimeoutError:
                break
        return batch


class Worker:
    def __init__(self, pipelines, max_batch=32, max_wait_us=2000, max_queue=4096):
        self.pipelines = pipelines
        self.batcher = Batcher(max_batch, max_wait_us / 1e6, max_queue)
        self.pool = ThreadPoolExecutor(len(pipelines))
        self.free = asyncio.Queue()
        for p in pipelines:
            self.free.put_nowait(p)
        self.requests = self.batches = self.rejected = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        lock = asyncio.Lock()
        try:
            while True:
                hdr = await reader.readexactly(P.REQ.size)
                try:
                    req, n = P.parse_request_header(hdr)
                except ValueError:
                    break  # framing lost
                payload = await reader.readexactly(n) if n else b""
                if req.op == P.PING:
                    await self._send(writer, lock, P.Response(req.id, P.OK))
                    continue
                if req.op != P.EMBED or not req.w or not req.h:
                    await self._send(writer, lock, P.Response(req.id, P.BAD_REQUEST))
                    continue
                rgb = np.frombuffer(payload, np.uint8).reshape(req.h, req.w, 3)
                inv = np.array(req.inv_affine, np.float32).reshape(2, 3)
                if not self.batcher.push((req.id, rgb, inv, writer, lock)):
                    self.rejected += 1
                    await self._send(writer, lock, P.Response(req.id, P.OVERLOADED))
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    @staticmethod
    async def _send(writer, lock, resp):
        async with lock:
            writer.write(P.encode_response(resp))
            await writer.drain()

    async def batch_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = await self.batcher.pop_batch()
            pipe = await self.free.get()  # with N pipelines, N batches in flight
            asyncio.create_task(self._run(loop, pipe, batch))

    async def _run(self, loop, pipe, batch):
        t0 = time.perf_counter()
        try:
            emb = await loop.run_in_executor(self.pool, pipe.run, [(rgb, inv) for (_, rgb, inv, _, _), _ in batch])
            status = P.OK
        except Exception:
            log.exception("pipeline error")
            emb, status = None, P.INTERNAL
        finally:
            self.free.put_nowait(pipe)
        infer_us = int((time.perf_counter() - t0) * 1e6)
        for i, ((rid, _, _, writer, lock), enq) in enumerate(batch):
            r = P.Response(rid, status, int((t0 - enq) * 1e6), infer_us, emb[i] if emb is not None else np.zeros(0, np.float32))
            try:
                await self._send(writer, lock, r)
            except ConnectionError:
                pass
        self.requests += len(batch)
        self.batches += 1

    async def stats_loop(self):
        last_r = last_b = 0
        while True:
            await asyncio.sleep(5)
            if self.requests != last_r:
                log.info("[stats] %.0f req/s, avg batch %.1f, queue %d, rejected %d", (self.requests - last_r) / 5,
                         (self.requests - last_r) / max(1, self.batches - last_b), self.batcher.q.qsize(), self.rejected)
            last_r, last_b = self.requests, self.batches


async def serve(worker: Worker, host: str, port: int):
    server = await asyncio.start_server(worker.handle, host, port)
    asyncio.create_task(worker.batch_loop())
    asyncio.create_task(worker.stats_loop())
    log.info("python worker on %s:%d  backend=%s x%d", host, port, worker.pipelines[0].describe(), len(worker.pipelines))
    async with server:
        await server.serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7071)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backend", choices=["sim", "ort"], default="sim")
    ap.add_argument("--model", default="models/buffalo_l/w600k_r50.onnx")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fp16", action="store_true", help="let TensorRT run FP16 (same as the C++ worker's --fp16)")
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-wait-us", type=int, default=2000)
    ap.add_argument("--max-queue", type=int, default=4096)
    ap.add_argument("--pipelines", type=int, default=1)
    ap.add_argument("--sim-base-us", type=int, default=1500)
    ap.add_argument("--sim-per-item-us", type=int, default=120)
    ap.add_argument("--sim-preprocess", choices=["gpu", "cpu"], default="gpu")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from glare.serving.pipelines import OrtPipeline, SimPipeline

    if a.backend == "sim":
        pipes = [SimPipeline(a.sim_base_us, a.sim_per_item_us, a.sim_preprocess == "gpu") for _ in range(a.pipelines)]
    else:
        prov = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else None
        if a.fp16:
            import os

            os.environ["GLARE_TRT_FP16"] = "1"
        pipes = [OrtPipeline(a.model, prov) for _ in range(a.pipelines)]
    try:
        asyncio.run(serve(Worker(pipes, a.max_batch, a.max_wait_us, a.max_queue), a.host, a.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
