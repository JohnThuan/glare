"""Datasets: verification pairs grouped by demographic group.

Glare format (any dataset can be converted to it):

    root/images/<group>/<identity>/<file>.jpg
    root/pairs/<group>.txt        each line: <relpath_a> <relpath_b> <1 same person | 0 different>

`from_rfw` converts Racial Faces in the Wild (request access from its authors).
Faces are detected and aligned ONCE and cached, because the sweep runs many model
variants on the same aligned faces. Faces the detector misses are counted per group:
"the system couldn't even find your face" is a fairness metric too (failure to enroll).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class GroupData:
    faces: np.ndarray  # (N,112,112,3) uint8, aligned
    index: dict[str, int]  # relpath -> row in faces
    pairs: list[tuple[str, str, int]]
    failed: list[str]  # images where no face was found

    @property
    def failure_rate(self) -> float:
        n = len(self.index) + len(self.failed)
        return len(self.failed) / n if n else 0.0

    def usable_pairs(self):
        return [(a, b, y) for a, b, y in self.pairs if a in self.index and b in self.index]


def read_pairs(path: Path) -> list[tuple[str, str, int]]:
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            out.append((parts[0], parts[1], int(parts[2])))
    return out


def load(root: str | Path, detector=None, cache: bool = True) -> dict[str, GroupData]:
    """Load every group, detecting + aligning faces (cached in root/cache/)."""
    root = Path(root)
    groups = {}
    for pf in sorted((root / "pairs").glob("*.txt")):
        g = pf.stem
        pairs = read_pairs(pf)
        cache_file = root / "cache" / f"{g}.npz"
        if cache and cache_file.exists():
            z = np.load(cache_file, allow_pickle=False)
            paths = [str(p) for p in z["paths"]]
            groups[g] = GroupData(z["faces"], {p: i for i, p in enumerate(paths)}, pairs,
                                  json.loads(str(z["failed"])))
            continue
        groups[g] = _align_group(root / "images" / g, pairs, detector)
        if cache:
            cache_file.parent.mkdir(exist_ok=True)
            gd = groups[g]
            paths = sorted(gd.index, key=gd.index.get)
            np.savez_compressed(cache_file, faces=gd.faces, paths=np.array(paths), failed=json.dumps(gd.failed))
    return groups


def pick_subject(faces, w: int, h: int):
    """Which detected face is the person this photo is labelled as?

    NOT the biggest one. In LFW (and most labelled-face datasets) the subject is centred
    and other people often appear around them, sometimes larger. Picking the biggest face
    matched the wrong person in nearly all of our first run's false rejects (scores ~0) and
    produced a fake demographic gap. Pick the face whose centre is nearest the photo centre.
    """
    cx, cy = w / 2, h / 2

    def dist(f):
        fx, fy = (f.box[0] + f.box[2]) / 2, (f.box[1] + f.box[3]) / 2
        return (fx - cx) ** 2 + (fy - cy) ** 2

    return min(faces, key=dist)


def _align_group(img_dir: Path, pairs, detector) -> GroupData:
    import cv2

    from glare.align import align

    if detector is None:
        from glare.models import MODELS, Detector

        detector = Detector(MODELS / "buffalo_l/det_10g.onnx")
    needed = sorted({p for a, b, _ in pairs for p in (a, b)})
    faces, index, failed = [], {}, []
    for rel in needed:
        img = cv2.imread(str(img_dir / rel))
        if img is None:
            failed.append(rel)
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        found = detector.detect(rgb)
        if not found:
            failed.append(rel)
            continue
        best = pick_subject(found, rgb.shape[1], rgb.shape[0])
        index[rel] = len(faces)
        faces.append(align(rgb, best.landmarks))
    arr = np.stack(faces) if faces else np.zeros((0, 112, 112, 3), np.uint8)
    return GroupData(arr, index, pairs, failed)


def from_rfw(rfw_test_dir: str | Path, out: str | Path) -> Path:
    """Convert RFW (test/data/<Race>/<id>/<id>_NNNN.jpg + test/txts/<Race>/<Race>_pairs.txt,
    LFW-style lines) to Glare format by symlinking images. Check the filename pattern
    against your copy of RFW; it has varied between releases."""
    rfw, out = Path(rfw_test_dir), Path(out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    for race_dir in sorted((rfw / "data").iterdir()):
        race = race_dir.name
        link = out / "images" / race
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(race_dir.resolve(), target_is_directory=True)
        lines = []
        for raw in (rfw / "txts" / race / f"{race}_pairs.txt").read_text().splitlines():
            p = raw.split()
            if len(p) == 3:  # same person: id n1 n2
                lines.append(f"{p[0]}/{p[0]}_{int(p[1]):04d}.jpg {p[0]}/{p[0]}_{int(p[2]):04d}.jpg 1")
            elif len(p) == 4:  # different: id1 n1 id2 n2
                lines.append(f"{p[0]}/{p[0]}_{int(p[1]):04d}.jpg {p[2]}/{p[2]}_{int(p[3]):04d}.jpg 0")
        (out / "pairs" / f"{race}.txt").write_text("\n".join(lines) + "\n")
    return out


LFW_GROUPS = ("Asian", "Black", "Indian", "White")


def read_lfw_attributes(path: str | Path) -> dict[str, dict[str, float]]:
    """Columbia's LFW attribute file (Kumar et al. 2009): tab-separated, a '#' header line
    naming the columns (person, imagenum, Male, Asian, White, Black, ..., Indian, ...),
    values are classifier scores (> 0 means the attribute is predicted present).
    Returns relpath ('Name/Name_0001.jpg') -> {group: score}."""
    lines = Path(path).read_text().splitlines()
    header = next(l for l in lines if l.startswith("#") and "person" in l).lstrip("#").strip().split("\t")
    col = {name.strip(): i for i, name in enumerate(header)}
    missing = [g for g in LFW_GROUPS if g not in col]
    if missing:
        raise ValueError(f"attribute file has no columns {missing}")
    out = {}
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("\t")
        person, num = p[col["person"]].strip().replace(" ", "_"), int(p[col["imagenum"]])
        out[f"{person}/{person}_{num:04d}.jpg"] = {g: float(p[col[g]]) for g in LFW_GROUPS}
    return out


def from_lfw(lfw_dir: str | Path, attributes: str | Path, out: str | Path, max_per_person: int = 10,
             impostor_ratio: int = 5, seed: int = 0) -> tuple[Path, dict]:
    """Convert LFW + Columbia attribute scores to Glare format, as a PROXY for RFW.

    Group rule: the scores are SVM distances, and Columbia's docs say magnitudes must
    not be compared across attributes. So only the SIGN is used (positive = predicted
    present). A person's sign per group is the sign of their mean score over their photos,
    and they get a group only if exactly ONE of Asian/Black/Indian/White is positive.
    Everyone else (none or several positive) is left out and counted as 'ambiguous'.
    These are a classifier's guesses, not self-reported identity, which is why results
    from this converter are labelled proxy results.

    LFW's official pairs file has only 3,000 impostor pairs, too few to calibrate a
    threshold at a 1e-3 false-match rate per group. So, as is standard for this kind of
    audit, pairs are generated:
      genuine:  every pair of photos of the same person, using at most max_per_person
                photos each (so the few people with hundreds of photos don't dominate)
      impostor: random pairs of DIFFERENT people within the same group,
                impostor_ratio x the number of genuine pairs
    """
    import random

    lfw_dir, out = Path(lfw_dir), Path(out)
    attrs = read_lfw_attributes(attributes)
    rng = random.Random(seed)
    photos: dict[str, list[str]] = {}
    for rel in sorted(attrs):
        if (lfw_dir / rel).exists():
            photos.setdefault(rel.split("/")[0], []).append(rel)
    group_of, ambiguous = {}, 0
    for person, rels in photos.items():
        positive = [g for g in LFW_GROUPS if sum(attrs[r][g] for r in rels) > 0]
        if len(positive) == 1:
            group_of[person] = positive[0]
        else:
            ambiguous += 1
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    stats = {}
    for g in LFW_GROUPS:
        people = sorted(p for p, gg in group_of.items() if gg == g)
        if len(people) < 2:
            continue
        link = out / "images" / g
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(lfw_dir.resolve(), target_is_directory=True)
        genuine = []
        for p in people:
            rels = photos[p][:max_per_person]
            genuine += [(a, b, 1) for i, a in enumerate(rels) for b in rels[i + 1:]]
        n_imp = max(impostor_ratio * len(genuine), 2000)
        impostor, seen = [], set()
        attempts = 0
        while len(impostor) < n_imp and attempts < n_imp * 20:
            attempts += 1
            p1, p2 = rng.sample(people, 2)
            a, b = rng.choice(photos[p1][:max_per_person]), rng.choice(photos[p2][:max_per_person])
            if (a, b) not in seen:
                seen.add((a, b))
                impostor.append((a, b, 0))
        (out / "pairs" / f"{g}.txt").write_text("".join(f"{a} {b} {y}\n" for a, b, y in genuine + impostor))
        stats[g] = {"people": len(people), "genuine": len(genuine), "impostor": len(impostor)}
    stats["_ambiguous_people_left_out"] = ambiguous
    (out / "PROXY_LABELS").write_text(
        "Groups come from LFW attribute classifier scores (Kumar et al. 2009), not self-reported\n"
        "identity, and LFW is heavily skewed. Report results from this dataset as PROXY results.\n")
    return out, stats


SKIN_BUCKETS = {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}


def read_cc_metadata(path: str | Path) -> list[dict]:
    """Casual Conversations annotation JSON -> [{subject, skin, gender, age, videos: [(relpath, dark)]}].

    Expected shape (one entry per participant, keyed by id):
        {"1140": {"label": {"age": "29", "gender": "Female", "skin-type": "3"},
                  "files": ["1140/1140_00.MP4", ...], "dark_files": ["1140/1140_08.MP4"]}, ...}
    Key names are matched loosely (anything with "skin", "gender", "age", "file", "dark") because
    releases have differed. If your copy doesn't parse, the error prints one entry so you can see why."""
    raw = json.loads(Path(path).read_text())
    entries = raw.items() if isinstance(raw, dict) else ((str(e.get("subject_id", i)), e) for i, e in enumerate(raw))

    def find(d: dict, word: str):
        for k, v in d.items():
            if word in k.lower().replace("_", "-"):
                return v
        return None

    out = []
    for sid, e in entries:
        label = e.get("label", e)
        skin, files, dark = find(label, "skin"), e.get("files") or find(e, "file"), set(e.get("dark_files") or find(e, "dark") or [])
        if skin is None or not files:
            sample = json.dumps({sid: e})[:400]
            raise ValueError(f"can't read Casual Conversations metadata entry (need a skin type and a file list): {sample}")
        digits = "".join(ch for ch in str(skin) if ch.isdigit())
        if not digits:
            continue  # unlabeled skin type
        videos = [(f, f in dark) for f in files] + [(f, True) for f in sorted(dark) if f not in files]
        out.append({"subject": str(sid), "skin": int(digits[0]), "gender": str(find(label, "gender") or ""),
                    "age": str(find(label, "age") or ""), "videos": videos})
    return out


def extract_frames(video: Path, k: int) -> list[np.ndarray]:
    """k frames spread across the middle 80% of a video (the start and end are often the
    participant reaching for the camera)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for pos in np.linspace(0.1 * n, 0.9 * n, k).astype(int) if n > 0 else []:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames


def index_frame_folders(root: Path) -> dict[str, list[Path]]:
    """For the 'sampled frames' release: video stem -> its frame images, sorted. Matches a frame
    to a video by the video's stem appearing as a folder name or a filename prefix, so it works
    whether frames sit in <stem>/0001.jpg, <stem>_0001.jpg or Meta's <id>/<stem>_raw_frame_0001.jpg."""
    out: dict[str, list[Path]] = {}
    for f in root.rglob("*"):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        out.setdefault(f.parent.name, []).append(f)
        stem = f.stem.split("_raw_frame")[0] if "_raw_frame" in f.stem else f.stem.rsplit("_", 1)[0]
        out.setdefault(stem, []).append(f)
    return {k: sorted(v) for k, v in out.items()}


def from_casual_conversations(video_root: str | Path, metadata: str | Path, out: str | Path,
                              frames_per_video: int = 3, impostor_ratio: int = 5, min_impostors: int = 50_000,
                              split_lighting: bool = True, design: str = "cross",
                              seed: int = 0, log=print) -> tuple[Path, dict]:
    """Convert Casual Conversations (v1, mini or full) to Glare format.

    Why this dataset: participants consented to being used for fairness evaluation, age and
    gender are self-reported, skin type is labelled by trained annotators (Fitzpatrick), and
    low-light videos are marked. That last one turns the lamp demo into a measurement.

    Groups are Fitzpatrick buckets (I-II light, III-IV medium, V-VI dark, the grouping the
    dataset's own paper uses), split by lighting unless split_lighting=False:
      genuine:  frames of the same person from DIFFERENT videos (same-video frames are too easy).
                "low light" if either frame comes from a dark video, else "bright".
      impostor: random pairs of different people with the same skin bucket and self-reported
                gender, impostor_ratio x the genuine pairs (at least min_impostors per group),
                lighting assigned the same way.
    design="lighting" is the controlled lighting experiment. The default design can't isolate
    lighting: its "bright" pairs come from the few people with two bright videos, its
    "low light" pairs from everyone else, so people and lighting are mixed up. Here only people
    with BOTH a bright and a dark video are kept, and each is compared with themselves:
      genuine:  two frames of the same video, "bright" for a bright video, "lowlight" for a dark one.
      impostor: different people (same skin bucket and gender), both frames in the same lighting.
    Same people on both sides, so a gap between _bright and _lowlight is the lighting.
    Same-video pairs are easier than cross-video ones, so compare bright vs low light within
    this design, not against the default design's numbers.

    The license allows evaluating models, not training them, so don't calibrate INT8 on this.
    """
    import random

    import cv2

    video_root, out = Path(video_root), Path(out)
    rng = random.Random(seed)
    people = read_cc_metadata(metadata)
    frames_dir = out / "frames"
    frames: dict[str, list[tuple[str, bool]]] = {}  # subject -> [(relpath, dark)]
    missing = 0
    has_videos = any((video_root / v).is_file() for p in people[:50] for v, _ in p["videos"])
    frame_index = {} if has_videos else index_frame_folders(video_root)
    if not has_videos:
        log(f"  no videos found, using the sampled-frames release ({len(frame_index)} frame folders)")
    for i, p in enumerate(people):
        got = []
        for vid, dark in p["videos"]:
            src, stem = video_root / vid, Path(vid).stem
            pre = frame_index.get(stem, [])
            if not src.is_file() and not pre:
                missing += 1
                continue
            done = sorted((frames_dir / p["subject"]).glob(f"{stem}_*.jpg"))
            if len(done) < frames_per_video:
                (frames_dir / p["subject"]).mkdir(parents=True, exist_ok=True)
                if pre:  # evenly spaced picks from the frames Meta already sampled
                    picks = [cv2.imread(str(pre[int(j)])) for j in np.linspace(0.1 * len(pre), 0.9 * len(pre) - 1, frames_per_video)]
                else:
                    picks = extract_frames(src, frames_per_video)
                for j, f in enumerate(x for x in picks if x is not None):
                    if max(f.shape[:2]) > 960:  # 1080p frames are ~4x the disk for no gain: the face crop is 112 px
                        k = 960 / max(f.shape[:2])
                        f = cv2.resize(f, (round(f.shape[1] * k), round(f.shape[0] * k)), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(frames_dir / p["subject"] / f"{stem}_{j}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
                done = sorted((frames_dir / p["subject"]).glob(f"{stem}_*.jpg"))
            got += [(f"{p['subject']}/{f.name}", dark) for f in done]
        if got:
            frames[p["subject"]] = got
        if i % 200 == 0:
            log(f"  frames: {i}/{len(people)} people")
    if missing:
        log(f"  {missing} videos listed in the metadata weren't found under {video_root} (expected if you downloaded only some parts)")

    def group(bucket: str, dark: bool) -> str:
        return f"{bucket}_{'lowlight' if dark else 'bright'}" if split_lighting else bucket

    def video_of(rel: str) -> str:
        return rel.rsplit("_", 1)[0]

    if design == "lighting":
        split_lighting = True
        frames = {sid: fs for sid, fs in frames.items() if any(d for _, d in fs) and any(not d for _, d in fs)}
        log(f"  lighting design: {len(frames)} people with both a bright and a dark video")
    info = {p["subject"]: p for p in people if p["subject"] in frames}
    pairs: dict[str, list[tuple[str, str, int]]] = {}
    for sid, fs in frames.items():
        bucket = SKIN_BUCKETS[info[sid]["skin"]]
        for i, (a, da) in enumerate(fs):
            for b, db in fs[i + 1:]:
                if design == "lighting" and video_of(a) == video_of(b):
                    pairs.setdefault(group(bucket, da), []).append((a, b, 1))
                elif design != "lighting" and video_of(a) != video_of(b):
                    pairs.setdefault(group(bucket, da or db), []).append((a, b, 1))
    by_cell: dict[tuple[str, str], list[str]] = {}
    for sid, p in info.items():
        by_cell.setdefault((SKIN_BUCKETS[p["skin"]], p["gender"]), []).append(sid)
    cells = [(c, ids) for c, ids in by_cell.items() if len(ids) >= 2]
    weights = [len(ids) for _, ids in cells]
    n_genuine = {g: len(v) for g, v in pairs.items()}
    # False accepts are rare by design (1 in 1,000), so a group needs tens of thousands of
    # impostor pairs before its false-accept rate means anything. They cost no new images.
    left = {g: max(impostor_ratio * n, min_impostors) for g, n in n_genuine.items()}
    seen, attempts, budget = set(), 0, 50 * sum(left.values())
    while any(left.values()) and attempts < budget:
        attempts += 1
        (bucket, _), ids = rng.choices(cells, weights)[0]
        s1, s2 = rng.sample(ids, 2)
        if design == "lighting":  # both frames in the same lighting
            dark = rng.random() < 0.5
            a = rng.choice([f for f, d in frames[s1] if d == dark])
            b = rng.choice([f for f, d in frames[s2] if d == dark])
            g = group(bucket, dark)
        else:
            (a, da), (b, db) = rng.choice(frames[s1]), rng.choice(frames[s2])
            g = group(bucket, da or db)
        if left.get(g) and (a, b) not in seen:
            seen.add((a, b))
            pairs[g].append((a, b, 0))
            left[g] -= 1

    (out / "pairs").mkdir(parents=True, exist_ok=True)
    stats = {}
    for g, ps in sorted(pairs.items()):
        link = out / "images" / g
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(Path("..") / "frames", target_is_directory=True)  # relative: survives Docker mounts
        (out / "pairs" / f"{g}.txt").write_text("".join(f"{a} {b} {y}\n" for a, b, y in ps))
        subjects = {a.split("/")[0] for a, _, _ in ps}
        stats[g] = {"people": len(subjects), "genuine": n_genuine[g], "impostor": len(ps) - n_genuine[g]}
    (out / "DATASET").write_text(
        "Casual Conversations (Meta). Self-reported age and gender, annotated Fitzpatrick skin type and\n"
        "low-light labels. Evaluation only under its data license: do not train or calibrate on it.\n")
    return out, stats


def synthetic(out: str | Path, groups=("A", "B", "C", "D"), ids: int = 40, per_id: int = 4,
              noise=(50, 62, 75, 90), seed: int = 0) -> Path:
    """SYNTHETIC stand-in so the pipeline can run before real data arrives. Not faces:
    each 'identity' is a random smooth pattern, each 'photo' adds noise. Groups get
    different noise on purpose so the charts have a disparity to show. Every chart made
    from this data is stamped SYNTHETIC. Never present these numbers as findings."""
    import cv2

    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    for g, sigma in zip(groups, noise):
        faces, paths = [], []
        for i in range(ids):
            base = cv2.resize(rng.integers(0, 255, (8, 8, 3)).astype(np.uint8), (112, 112), interpolation=cv2.INTER_CUBIC)
            for j in range(per_id):
                img = np.clip(base.astype(np.float32) + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8)
                faces.append(img)
                paths.append(f"id{i:03d}/{j}.png")
        pairs = []
        for i in range(ids):
            for j in range(1, per_id):
                pairs.append((f"id{i:03d}/0.png", f"id{i:03d}/{j}.png", 1))
            for _ in range(per_id * 3):
                k = int(rng.integers(0, ids - 1))
                k += k >= i
                pairs.append((f"id{i:03d}/{int(rng.integers(per_id))}.png", f"id{k:03d}/{int(rng.integers(per_id))}.png", 0))
        (out / "pairs" / f"{g}.txt").write_text("\n".join(f"{a} {b} {y}" for a, b, y in pairs) + "\n")
        np.savez_compressed(out / "cache" / f"{g}.npz", faces=np.stack(faces), paths=np.array(paths), failed="[]")
    (out / "SYNTHETIC").write_text("This dataset is synthetic. Results from it are not findings.\n")
    return out
