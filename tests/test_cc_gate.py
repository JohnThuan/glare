"""Casual Conversations converter and the fairness gate."""
import json
from pathlib import Path

import cv2
import numpy as np

from glare.data import from_casual_conversations, read_pairs
from glare.gate import compare


def make_video(path: Path, frames: int = 20):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    rng = np.random.default_rng(len(str(path)))
    for _ in range(frames):
        w.write(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    w.release()


def test_cc_conversion(tmp_path):
    meta = {}
    for sid, skin, gender in [("1", "2", "Female"), ("2", "1", "Female"), ("3", "6", "Male"), ("4", "5", "Male")]:
        files = [f"{sid}/{sid}_00.avi", f"{sid}/{sid}_01.avi"]
        for f in files:
            make_video(tmp_path / "raw" / f)
        meta[sid] = {"label": {"age": "30", "gender": gender, "skin-type": skin}, "files": files, "dark_files": [files[1]]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))

    out, stats = from_casual_conversations(tmp_path / "raw", tmp_path / "meta.json", tmp_path / "cc", frames_per_video=2, min_impostors=0, log=lambda *_: None)

    # one bright video + one dark video per person: every cross-video pair is low light
    assert set(stats) == {"I-II_lowlight", "V-VI_lowlight"}
    for g, st in stats.items():
        pairs = read_pairs(out / "pairs" / f"{g}.txt")
        genuine = [p for p in pairs if p[2]]
        assert len(genuine) == 2 * 4  # 2 people x (2 frames x 2 frames across videos)
        assert all(a.rsplit("_", 1)[0] != b.rsplit("_", 1)[0] for a, b, _ in genuine)  # never the same video
        assert all(a.split("/")[0] != b.split("/")[0] for a, b, y in pairs if not y)
        assert (out / "images" / g / genuine[0][0]).exists()


def test_cc_lighting_design_keeps_same_people(tmp_path):
    meta = {}
    for sid, skin, gender in [("1", "2", "Female"), ("2", "1", "Female"), ("3", "2", "Female")]:
        files = [f"{sid}/{sid}_00.avi", f"{sid}/{sid}_01.avi"]
        for f in files:
            make_video(tmp_path / "raw" / f)
        dark = [files[1]] if sid != "3" else []  # person 3 has no dark video: excluded
        meta[sid] = {"label": {"gender": gender, "skin-type": skin}, "files": files, "dark_files": dark}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    out, stats = from_casual_conversations(tmp_path / "raw", tmp_path / "meta.json", tmp_path / "cc", frames_per_video=3,
                                           min_impostors=20, design="lighting", log=lambda *_: None)
    bright = read_pairs(out / "pairs" / "I-II_bright.txt")
    low = read_pairs(out / "pairs" / "I-II_lowlight.txt")
    people = lambda ps: {a.split("/")[0] for a, b, y in ps if y}
    assert people(bright) == people(low) == {"1", "2"}
    assert all(a.rsplit("_", 1)[0] == b.rsplit("_", 1)[0] for a, b, y in bright + low if y)  # same video


def test_cc_sampled_frames_release(tmp_path):
    rng = np.random.default_rng(1)
    meta = {}
    for sid, skin in [("1", "2"), ("2", "1")]:
        files = [f"{sid}/{sid}_00.MP4", f"{sid}/{sid}_01.MP4"]
        d = tmp_path / "raw" / sid
        d.mkdir(parents=True)
        for f in files:  # Meta's frames release: <id>/<stem>_raw_frame_0001.jpg, no videos
            for n in range(10):
                cv2.imwrite(str(d / f"{Path(f).stem}_raw_frame_{n:04d}.jpg"), rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
        meta[sid] = {"label": {"gender": "Male", "skin-type": skin}, "files": files, "dark_files": []}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    _, stats = from_casual_conversations(tmp_path / "raw", tmp_path / "meta.json", tmp_path / "cc", frames_per_video=2, min_impostors=0, log=lambda *_: None)
    assert stats["I-II_bright"]["genuine"] == 2 * 4


def test_gate_blocks_real_regression_and_ignores_noise():
    rng = np.random.default_rng(0)
    gen, imp = rng.normal(0.6, 0.15, 5000), rng.normal(0.0, 0.1, 50000)
    base = {"a": (gen, imp), "b": (gen.copy(), imp.copy())}

    noisy = {g: (s + rng.normal(0, 0.002, len(s)), i + rng.normal(0, 0.002, len(i))) for g, (s, i) in base.items()}
    assert not any(c.failed for c in compare(base, noisy))

    hurt = dict(noisy)
    hurt["b"] = (noisy["b"][0] - 0.08, noisy["b"][1])  # group b's genuine scores drop: more false rejects
    failed = [c for c in compare(base, hurt) if c.failed]
    assert [(c.group, c.kind) for c in failed] == [("b", "false rejects")]
