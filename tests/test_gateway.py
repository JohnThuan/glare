"""Gateway: consent, encrypted TTL templates, audit chain, and the full verify path
with a REAL face model (MobileFaceNet behind the Python worker, ONNX Runtime CPU).

Test faces are scikit-image's public-domain samples: the NASA astronaut photo is the
enrolled candidate, the 'cameraman' photo is the impostor."""

import asyncio
import json
import os
import struct
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest
from skimage import color, data

from glare.align import align
from glare.gateway.audit import AuditLog
from glare.gateway.decision import CHECKING, MATCH, NEEDS_REVIEW, VerifyState, build_template
from glare.gateway.frames import ENROLL, VERIFY, FrameError, crop_for_worker, parse_message
from glare.gateway.templates import TemplateStore
from glare.models import MODELS, Detector, Embedder
from tests.test_serving import ROOT, free_port, wait_port

DET = Detector(MODELS / "buffalo_l/det_10g.onnx")
ASTRO = data.astronaut()
CAMMAN = color.gray2rgb(data.camera()).astype(np.uint8)


def landmarks(img):
    return max(DET.detect(img), key=lambda f: f.score).landmarks


def message(kind, img, lm, quality=90):
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return struct.pack("<B10f", kind, *lm.reshape(-1).tolist()) + jpg.tobytes()


def jitter(img, seed):
    """Slightly different 'frames' of the same person: brightness and small shifts."""
    rng = np.random.default_rng(seed)
    m = np.float32([[1, 0, rng.uniform(-3, 3)], [0, 1, rng.uniform(-3, 3)]])
    out = cv2.warpAffine(img, m, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
    return np.clip(out.astype(np.float32) * rng.uniform(0.85, 1.1), 0, 255).astype(np.uint8)


# --- units -------------------------------------------------------------------

def test_crop_path_matches_direct_alignment():
    """Cropping + rewriting the matrix must give the same embedding as aligning the full frame."""
    emb = Embedder(MODELS / "buffalo_s/w600k_mbf.onnx")
    lm = landmarks(ASTRO)
    direct = emb.embed(align(ASTRO, lm)[None])[0]
    crop, inv = crop_for_worker(ASTRO, lm)
    assert max(crop.shape[:2]) <= 192
    via_crop = cv2.warpAffine(crop, inv, (112, 112), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    assert float(direct @ emb.embed(via_crop[None])[0]) > 0.98


def test_frame_validation():
    lm = landmarks(ASTRO)
    with pytest.raises(FrameError):
        parse_message(b"\x09" + b"\x00" * 200)  # unknown type
    with pytest.raises(FrameError):
        crop_for_worker(ASTRO, lm * 0.01)  # face far too small
    with pytest.raises(FrameError):
        crop_for_worker(ASTRO, lm + 5000)  # outside frame
    bad = lm.copy()
    bad[0, 0] = np.nan
    with pytest.raises(FrameError):
        crop_for_worker(ASTRO, bad)


def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(5):
        log.write("event", session=f"s{i}")
    assert log.verify() == (True, 5)
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    lines[2] = lines[2].replace("s2", "sX")  # someone edits history
    (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n")
    ok, bad_at = AuditLog(tmp_path / "a.jsonl").verify()
    assert not ok and bad_at == 3
    with pytest.raises(ValueError):
        log.write("oops", embedding=[1, 2, 3])  # biometrics never go in the log


def test_templates_encrypted_bound_to_session_and_expire(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    st = TemplateStore(log, ttl_s=0.2)
    t = np.random.default_rng(0).normal(size=512).astype(np.float32)
    st.put("s1", t, 5)
    assert np.allclose(st.get("s1"), t)
    raw = st._d["s1"].blob
    assert t.tobytes() not in raw  # not stored in the clear
    st._d["s2"] = st._d["s1"]  # copy ciphertext into another session...
    with pytest.raises(Exception):
        st.get("s2")  # ...fails: session id is authenticated data
    del st._d["s2"]
    time.sleep(0.3)
    assert st.get("s1") is None
    assert st.sweep() == 1
    events = [e["event"] for e in log.entries()]
    assert events == ["template_created", "template_deleted"]
    assert log.entries()[-1]["reason"] == "ttl_expired"


def test_decision_never_auto_rejects():
    s = VerifyState(threshold=0.3)
    for v in (0.6, 0.55, 0.62):
        s.update(v)
    assert s.status == MATCH
    s.update(0.1)  # one bad frame doesn't flip a match
    assert s.status == MATCH
    s2 = VerifyState(threshold=0.3)
    states = [s2.update(0.05) for _ in range(8)]
    assert states[-1] == NEEDS_REVIEW and CHECKING in states  # escalates to a human, never "rejected"
    assert s2.update(0.9) == NEEDS_REVIEW  # sticky: only a person clears it


def test_build_template_refuses_inconsistent_frames():
    rng = np.random.default_rng(1)
    a = rng.normal(size=512)
    b = rng.normal(size=512)
    same = np.stack([a + rng.normal(0, 0.1, 512) for _ in range(4)])
    same /= np.linalg.norm(same, axis=1, keepdims=True)
    t, msg = build_template(same)
    assert t is not None and msg == "ok"
    mixed = np.stack([a, a, b / np.linalg.norm(b), a]) / np.linalg.norm(a)
    t, msg = build_template(mixed)
    assert t is None


# --- end to end ----------------------------------------------------------------

@pytest.fixture
def stack(tmp_path):
    port = free_port()
    w = subprocess.Popen([sys.executable, "-m", "glare.serving.worker", "--port", str(port), "--backend", "ort",
                          "--model", str(MODELS / "buffalo_s/w600k_mbf.onnx"), "--max-wait-us", "1000"],
                         cwd=ROOT, stderr=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(ROOT)})
    wait_port(port, w, 30)
    os.environ.update(GLARE_WORKER=f"127.0.0.1:{port}", GLARE_AUDIT_LOG=str(tmp_path / "audit.jsonl"),
                      GLARE_MAX_FPS="1000", GLARE_ENROLL_FRAMES="3")
    import importlib

    import glare.gateway.app as gw

    importlib.reload(gw)
    from fastapi.testclient import TestClient

    with TestClient(gw.create_app()) as c:
        yield c
    w.terminate()
    w.wait(5)


def consent(c, ok=True):
    return c.post("/api/sessions", json={"applicant_name": "Test Applicant", "interview_date": "2026-12-10",
                                         "consents_to_facial_recognition": ok, "read_waiver": ok}).json()


def test_declining_consent_routes_to_human(stack):
    r = consent(stack, ok=False)
    assert r["status"] == "declined" and "recruiter" in r["next"]


def test_bad_token_rejected(stack):
    s = consent(stack)
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with stack.websocket_connect(f"/ws/{s['session']}?token=nope") as ws:
            ws.receive_json()


def test_enroll_verify_impostor_and_delete(stack):
    s = consent(stack)
    sid, tok = s["session"], s["token"]
    lm_a, lm_c = landmarks(ASTRO), landmarks(CAMMAN)
    with stack.websocket_connect(f"/ws/{sid}?token={tok}") as ws:
        for i in range(3):
            f = jitter(ASTRO, i)
            ws.send_bytes(message(ENROLL, f, landmarks(f)))
            r = ws.receive_json()
        assert r.get("enrolled") is True, r
        genuine = []
        for i in range(4):
            f = jitter(ASTRO, 10 + i)
            ws.send_bytes(message(VERIFY, f, landmarks(f), quality=60))
            genuine.append(ws.receive_json())
        assert genuine[-1]["status"] == MATCH, genuine
        impostor = []
        for _ in range(3):
            ws.send_bytes(message(VERIFY, CAMMAN, lm_c))
            impostor.append(ws.receive_json())
        assert all(x["score"] < s["threshold"] for x in impostor), impostor
        assert min(g["score"] for g in genuine) > max(x["score"] for x in impostor) + 0.3
    r = stack.delete(f"/api/sessions/{sid}", headers={"x-session-token": tok}).json()
    assert r["deleted_template"] is True
    audit = stack.app.state.audit
    events = [e["event"] for e in audit.entries(sid)]
    assert events == ["consent_recorded", "template_created", "template_deleted", "session_ended"]
    assert audit.verify()[0]
    text = (stack.app.state.audit.path).read_text()
    assert "embedding" not in text and "template\":" not in text
    m = stack.get("/metrics").text
    assert "glare_enrollments_total 1" in m and "glare_templates_in_memory 0" in m
