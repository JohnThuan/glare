"""Append-only, tamper-evident audit log.

Every consent, template creation and deletion is one JSON line. Each line carries the
SHA-256 of the previous line, so editing or removing an old entry breaks the chain
and `verify()` catches it. This is the evidence a company shows a regulator that it
actually deleted biometric data when it said it did (Illinois' video-interview law,
Maryland's consent waiver, BIPA's retention rules).

Never logs biometric data: no images, no embeddings, no templates.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._prev = GENESIS
        if self.path.exists():
            lines = self.path.read_text().splitlines()
            if lines:
                self._prev = hashlib.sha256(lines[-1].encode()).hexdigest()

    def write(self, event: str, **fields) -> dict:
        forbidden = {"embedding", "template", "image", "frame"} & set(fields)
        if forbidden:
            raise ValueError(f"refusing to log biometric fields: {forbidden}")
        with self._lock:
            entry = {"ts": time.time(), "event": event, **fields, "prev": self._prev}
            line = json.dumps(entry, sort_keys=True, separators=(",", ":"))
            with self.path.open("a") as f:
                f.write(line + "\n")
            self._prev = hashlib.sha256(line.encode()).hexdigest()
            return entry

    def verify(self) -> tuple[bool, int]:
        """(chain intact, number of entries). False means something was edited or removed."""
        prev = GENESIS
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        for i, line in enumerate(lines):
            if json.loads(line).get("prev") != prev:
                return False, i
            prev = hashlib.sha256(line.encode()).hexdigest()
        return True, len(lines)

    def entries(self, session: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        out = [json.loads(l) for l in self.path.read_text().splitlines()]
        return [e for e in out if session is None or e.get("session") == session]
