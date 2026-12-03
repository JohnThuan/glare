"""Python side of the worker wire protocol (see worker/cpp/include/glare/protocol.hpp)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = 0x31524C47  # "GLR1"
REQ = struct.Struct("<IIBBHHH6fI")  # 44 bytes
RESP = struct.Struct("<IIB3xIII")  # 24 bytes
EMBED, PING = 1, 2
OK, BAD_REQUEST, OVERLOADED, INTERNAL = 0, 1, 2, 3
MAX_PAYLOAD = 640 * 640 * 3
assert REQ.size == 44 and RESP.size == 24


@dataclass
class Request:
    id: int
    op: int
    w: int
    h: int
    inv_affine: tuple
    rgb: bytes = b""


@dataclass
class Response:
    id: int
    status: int
    queue_us: int = 0
    infer_us: int = 0
    embedding: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))


def encode_request(id: int, rgb: np.ndarray, inv_affine, op: int = EMBED) -> bytes:
    h, w = (rgb.shape[:2] if op == EMBED else (0, 0))
    payload = rgb.tobytes() if op == EMBED else b""
    return REQ.pack(MAGIC, id, op, 0, w, h, 0, *[float(v) for v in np.ravel(inv_affine)], len(payload)) + payload


def parse_request_header(buf: bytes) -> tuple[Request, int]:
    magic, id, op, _, w, h, _, *rest = REQ.unpack(buf)
    m, length = tuple(rest[:6]), rest[6]
    if magic != MAGIC:
        raise ValueError("bad magic")
    if length > MAX_PAYLOAD:
        raise ValueError("payload too large")
    if op == EMBED and length != w * h * 3:  # Python ints don't overflow
        raise ValueError("payload size != w*h*3")
    return Request(id, op, w, h, m), length


def encode_response(r: Response) -> bytes:
    emb = np.asarray(r.embedding, dtype="<f4")
    return RESP.pack(MAGIC, r.id, r.status, r.queue_us, r.infer_us, emb.size) + emb.tobytes()


def parse_response_header(buf: bytes) -> tuple[Response, int]:
    magic, id, status, q, i, dim = RESP.unpack(buf)
    if magic != MAGIC:
        raise ValueError("bad magic")
    return Response(id, status, q, i), dim
