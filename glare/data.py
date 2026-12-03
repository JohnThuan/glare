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
