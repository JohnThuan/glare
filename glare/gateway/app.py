"""Glare gateway: the server candidates' browsers talk to (server mode).

    GLARE_WORKER=127.0.0.1:7070 uvicorn glare.gateway.app:app --port 8000

Flow:
  1. POST /api/sessions with an explicit consent waiver (Maryland §3-717 fields) or
     no face processing happens at all. Declining routes to a human ID check.
  2. WebSocket /ws/{session}: binary frames (type + 5 landmarks + JPEG).
     ENROLL frames build the template; VERIFY frames compare against it.
  3. DELETE /api/sessions/{id} (or TTL expiry) deletes the template; both audited.

In edge mode none of this sees a face: the browser does everything and the server
only serves static files.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from glare.gateway.audit import AuditLog
from glare.gateway.decision import NEEDS_REVIEW, VerifyState, build_template
from glare.gateway.frames import ENROLL, FrameError, crop_for_worker, decode_jpeg, parse_message
from glare.gateway.templates import TemplateStore
from glare.serving import protocol as P

log = logging.getLogger("glare.gateway")
ROOT = Path(__file__).resolve().parents[2]

CFG = {
    "worker": os.environ.get("GLARE_WORKER", "127.0.0.1:7070"),
    # Set from your sweep: the threshold that hits your target false-match rate for the
    # deployed model. 0.30 is a placeholder for ArcFace-style cosine similarity.
    "threshold": float(os.environ.get("GLARE_THRESHOLD", "0.30")),
    "ttl_s": float(os.environ.get("GLARE_TEMPLATE_TTL_S", "900")),
    "max_fps": float(os.environ.get("GLARE_MAX_FPS", "10")),
    "enroll_frames": int(os.environ.get("GLARE_ENROLL_FRAMES", "5")),
    "max_sessions": int(os.environ.get("GLARE_MAX_SESSIONS", "2000")),
    "audit": os.environ.get("GLARE_AUDIT_LOG", str(ROOT / "var/audit.jsonl")),
}


class Metrics:
    def __init__(self):
        self.c = {"frames": 0, "frames_rejected": 0, "enrollments": 0, "verify_frames": 0, "needs_review": 0,
                  "worker_errors": 0}
        self.lat = []  # recent worker round trips (ms)

    def observe(self, ms: float):
        self.lat.append(ms)
        if len(self.lat) > 5000:
            self.lat = self.lat[-2500:]

    def text(self, sessions: int, templates: int) -> str:
        lines = [f"glare_{k}_total {v}" for k, v in self.c.items()]
        lines += [f"glare_active_sessions {sessions}", f"glare_templates_in_memory {templates}"]
        if self.lat:
            a = np.array(self.lat)
            for q in (50, 90, 99):
                lines.append(f'glare_worker_latency_ms{{quantile="0.{q}"}} {np.percentile(a, q):.2f}')
        return "\n".join(lines) + "\n"


class Consent(BaseModel):
    """Plain-language waiver, mirroring Maryland Labor & Employment §3-717(c)(2)."""
    applicant_name: str = Field(min_length=1, max_length=120)
    interview_date: str = Field(min_length=8, max_length=10)  # YYYY-MM-DD
    consents_to_facial_recognition: bool
    read_waiver: bool


class Session:
    def __init__(self, sid: str, token: str):
        self.sid, self.token = sid, token
        self.enroll: list[np.ndarray] = []
        self.state = VerifyState(CFG["threshold"])
        self.last_frame = 0.0
        self.created = time.time()


def create_app(worker_client=None) -> FastAPI:
    audit = AuditLog(CFG["audit"])
    key = os.environ.get("GLARE_TEMPLATE_KEY")
    store = TemplateStore(audit, base64.b64decode(key) if key else None, CFG["ttl_s"])
    sessions: dict[str, Session] = {}
    metrics = Metrics()
    state = {"client": worker_client}

    async def sweeper():
        while True:
            await asyncio.sleep(10)
            store.sweep()
            cutoff = time.time() - CFG["ttl_s"]
            for sid in [s for s, v in sessions.items() if max(v.created, v.last_frame) < cutoff]:
                sessions.pop(sid, None)

    @asynccontextmanager
    async def lifespan(app):
        if state["client"] is None:
            from glare.serving.client import WorkerClient

            host, port = CFG["worker"].rsplit(":", 1)
            try:
                state["client"] = await WorkerClient(host, int(port), connections=4).connect()
            except OSError:
                log.warning("worker %s not reachable: server mode disabled, edge demo still works", CFG["worker"])
        task = asyncio.create_task(sweeper())
        yield
        task.cancel()
        store.delete_all("server_shutdown")  # nothing survives a restart
        if state["client"] is not None:
            await state["client"].close()

    app = FastAPI(title="Glare gateway", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(self), microphone=()"
        # wasm-unsafe-eval: onnxruntime-web compiles WebAssembly
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data: blob:; "
            "connect-src 'self'; media-src 'self' blob:; worker-src 'self' blob:; frame-ancestors 'none'")
        # onnxruntime-web uses SharedArrayBuffer for multithreaded WASM: needs cross-origin isolation
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        return resp

    @app.get("/health")
    async def health():
        return {"ok": True, "server_mode": state["client"] is not None}

    @app.get("/metrics")
    async def prom():
        return PlainTextResponse(metrics.text(len(sessions), len(store)))

    @app.post("/api/sessions")
    async def create_session(c: Consent):
        if not (c.consents_to_facial_recognition and c.read_waiver):
            # Declining is a normal path, not an error: route to a human
            audit.write("consent_declined", applicant=c.applicant_name, date=c.interview_date)
            return JSONResponse({"status": "declined", "next": "A recruiter will verify your ID by video instead. "
                                 "Declining does not affect your application."}, status_code=200)
        if len(sessions) >= CFG["max_sessions"]:
            raise HTTPException(503, "too many active sessions")
        sid, token = secrets.token_urlsafe(12), secrets.token_urlsafe(24)
        sessions[sid] = Session(sid, token)
        audit.write("consent_recorded", session=sid, applicant=c.applicant_name, date=c.interview_date,
                    consents=True, read_waiver=True)
        return {"status": "ok", "session": sid, "token": token, "threshold": CFG["threshold"],
                "template_ttl_s": CFG["ttl_s"]}

    @app.delete("/api/sessions/{sid}")
    async def end_session(sid: str, request: Request):
        s = sessions.get(sid)
        if s is None or not secrets.compare_digest(request.headers.get("x-session-token", ""), s.token):
            raise HTTPException(404)
        sessions.pop(sid, None)
        deleted = store.delete(sid, "session_ended")
        audit.write("session_ended", session=sid)
        return {"deleted_template": deleted}

    @app.websocket("/ws/{sid}")
    async def ws(websocket: WebSocket, sid: str):
        s = sessions.get(sid)
        if s is None or not secrets.compare_digest(websocket.query_params.get("token", ""), s.token):
            await websocket.close(code=4404)
            return
        await websocket.accept()
        client = state["client"]
        if client is None:
            await websocket.send_json({"error": "server mode unavailable (no worker); use edge mode"})
            await websocket.close(code=4503)
            return
        try:
            while True:
                data = await websocket.receive_bytes()
                metrics.c["frames"] += 1
                now = time.time()
                if now - s.last_frame < 1.0 / CFG["max_fps"]:
                    metrics.c["frames_rejected"] += 1
                    continue  # drop silently: client is sending too fast
                s.last_frame = now
                try:
                    kind, lm, jpeg = parse_message(data)
                    crop, inv = crop_for_worker(decode_jpeg(jpeg), lm)
                except FrameError as e:
                    metrics.c["frames_rejected"] += 1
                    await websocket.send_json({"error": str(e)})
                    continue
                t0 = time.perf_counter()
                try:
                    r = await client.embed(crop, inv)
                except (ConnectionError, asyncio.TimeoutError):
                    metrics.c["worker_errors"] += 1
                    await websocket.send_json({"error": "verification service busy, retrying"})
                    continue
                rtt = (time.perf_counter() - t0) * 1000
                metrics.observe(rtt)
                if r.status != P.OK:
                    metrics.c["worker_errors"] += 1
                    await websocket.send_json({"error": "overloaded" if r.status == P.OVERLOADED else "worker error"})
                    continue
                timing = {"worker_ms": round(rtt, 1), "queue_ms": r.queue_us / 1000, "infer_ms": r.infer_us / 1000}
                if kind == ENROLL:
                    s.enroll.append(r.embedding)
                    if len(s.enroll) >= CFG["enroll_frames"]:
                        tmpl, msg = build_template(np.stack(s.enroll))
                        s.enroll.clear()
                        if tmpl is None:
                            await websocket.send_json({"enrolled": False, "message": msg, **timing})
                            continue
                        store.put(sid, tmpl, CFG["enroll_frames"])
                        metrics.c["enrollments"] += 1
                        await websocket.send_json({"enrolled": True, **timing})
                    else:
                        await websocket.send_json({"enrolling": len(s.enroll), "of": CFG["enroll_frames"], **timing})
                else:
                    tmpl = store.get(sid)
                    if tmpl is None:
                        await websocket.send_json({"error": "not enrolled (or template expired)"})
                        continue
                    metrics.c["verify_frames"] += 1
                    score = float(np.dot(tmpl, r.embedding))
                    before = s.state.status
                    status = s.state.update(score)
                    if status == NEEDS_REVIEW and before != NEEDS_REVIEW:
                        metrics.c["needs_review"] += 1
                        audit.write("handed_to_human_review", session=sid)
                    await websocket.send_json({"score": round(score, 4), "status": status,
                                               "threshold": s.state.threshold, **timing})
        except WebSocketDisconnect:
            pass

    static = ROOT / "web" / "dist"
    if static.exists():
        # models are symlinks into ../models (see `glare fetch`); follow them for this mount only
        app.mount("/models", StaticFiles(directory=ROOT / "web" / "models", follow_symlink=True), name="models")
        app.mount("/", StaticFiles(directory=static, html=True), name="web")
    app.state.audit, app.state.store, app.state.sessions = audit, store, sessions
    return app


app = create_app()
