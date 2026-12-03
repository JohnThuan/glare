"""Face templates: encrypted, memory-only, short-lived, deleted on a schedule.

Design choices (each maps to a legal or ethical requirement):
  - memory only, never written to disk or a database: nothing to breach later
  - AES-256-GCM per template, random nonce, session id as associated data: a template
    copied into another session fails to decrypt. Defense in depth against memory
    dumps and core files; the same code works unchanged if storage moves to Redis.
  - TTL (default 15 min after last use) plus deletion on session end: the template
    exists only while the interview does
  - every create and delete goes to the tamper-evident audit log, with the reason
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from glare.gateway.audit import AuditLog


@dataclass
class _Entry:
    nonce: bytes
    blob: bytes
    expires: float


class TemplateStore:
    def __init__(self, audit: AuditLog, key: bytes | None = None, ttl_s: float = 900.0):
        self.aead = AESGCM(key or AESGCM.generate_key(bit_length=256))
        self.audit = audit
        self.ttl = ttl_s
        self._d: dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def put(self, session: str, template: np.ndarray, frames_used: int) -> None:
        t = np.asarray(template, dtype="<f4")
        nonce = os.urandom(12)
        blob = self.aead.encrypt(nonce, t.tobytes(), session.encode())
        with self._lock:
            self._d[session] = _Entry(nonce, blob, time.time() + self.ttl)
        self.audit.write("template_created", session=session, frames_used=frames_used, ttl_s=self.ttl)

    def get(self, session: str) -> np.ndarray | None:
        with self._lock:
            e = self._d.get(session)
            if e is None or e.expires < time.time():
                return None
            e.expires = time.time() + self.ttl  # sliding expiry while the interview is active
        return np.frombuffer(self.aead.decrypt(e.nonce, e.blob, session.encode()), "<f4")

    def delete(self, session: str, reason: str) -> bool:
        with self._lock:
            existed = self._d.pop(session, None) is not None
        if existed:
            self.audit.write("template_deleted", session=session, reason=reason)
        return existed

    def sweep(self) -> int:
        now = time.time()
        with self._lock:
            dead = [s for s, e in self._d.items() if e.expires < now]
        for s in dead:
            self.delete(s, "ttl_expired")
        return len(dead)

    def delete_all(self, reason: str) -> None:
        with self._lock:
            sessions = list(self._d)
        for s in sessions:
            self.delete(s, reason)

    def __len__(self) -> int:
        return len(self._d)
