"""Async client for an inference worker (C++ or Python, same protocol).

Keeps a few persistent connections and multiplexes requests over them; responses
are matched to requests by id, so they can come back in any order.
"""

from __future__ import annotations

import asyncio
import itertools

import numpy as np

from glare.serving import protocol as P


class _Conn:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.pending: dict[int, asyncio.Future] = {}
        self.lock = asyncio.Lock()
        self.task = asyncio.create_task(self._read_loop())

    async def _read_loop(self):
        try:
            while True:
                resp, dim = P.parse_response_header(await self.reader.readexactly(P.RESP.size))
                if dim:
                    resp.embedding = np.frombuffer(await self.reader.readexactly(4 * dim), "<f4").copy()
                fut = self.pending.pop(resp.id, None)
                if fut and not fut.done():
                    fut.set_result(resp)
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.CancelledError) as e:
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError(f"worker connection lost: {e!r}"))
            self.pending.clear()

    async def send(self, rid: int, data: bytes) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        async with self.lock:
            self.writer.write(data)
            await self.writer.drain()
        return fut


class WorkerClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 7070, connections: int = 4, timeout_s: float = 5.0):
        self.host, self.port, self.n, self.timeout = host, port, connections, timeout_s
        self.conns: list[_Conn] = []
        self.ids = itertools.count(1)
        self.rr = itertools.cycle(range(connections))

    async def connect(self):
        for _ in range(self.n):
            r, w = await asyncio.open_connection(self.host, self.port)
            self.conns.append(_Conn(r, w))
        return self

    async def embed(self, rgb: np.ndarray, inv_affine: np.ndarray) -> P.Response:
        rid = next(self.ids) & 0xFFFFFFFF
        conn = self.conns[next(self.rr)]
        fut = await conn.send(rid, P.encode_request(rid, np.ascontiguousarray(rgb, np.uint8), inv_affine))
        return await asyncio.wait_for(fut, self.timeout)

    async def ping(self) -> bool:
        rid = next(self.ids) & 0xFFFFFFFF
        fut = await self.conns[0].send(rid, P.encode_request(rid, np.zeros((0, 0, 3), np.uint8), np.zeros(6), P.PING))
        return (await asyncio.wait_for(fut, self.timeout)).status == P.OK

    async def close(self):
        for c in self.conns:
            c.task.cancel()
            c.writer.close()
