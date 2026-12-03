"""LFW proxy converter: groups by attribute scores, generated pairs, proxy label file."""
from pathlib import Path

from glare.data import from_lfw, read_lfw_attributes, read_pairs

HEADER = "\t".join(["person", "imagenum", "Male", "Asian", "White", "Black", "Baby", "Indian"])


def make_lfw(root: Path, people: dict[str, tuple[int, dict]]):
    lines = ["# 999 images", "#\t" + HEADER]
    for name, (n, scores) in people.items():
        (root / "lfw" / name).mkdir(parents=True)
        for i in range(1, n + 1):
            (root / "lfw" / name / f"{name}_{i:04d}.jpg").write_bytes(b"x")
            row = [name.replace("_", " "), str(i), "1.0", *(str(scores.get(g, -1.0)) for g in ("Asian", "White", "Black")), "-2", str(scores.get("Indian", -1.0))]
            lines.append("\t".join(row))
    (root / "attrs.txt").write_text("\n".join(lines) + "\n")


def test_lfw_conversion(tmp_path):
    make_lfw(tmp_path, {
        "Ann_Lee": (3, {"Asian": 1.5}), "Bo_Chen": (2, {"Asian": 0.8}),
        "Cara_Diaz": (12, {"White": 2.0}), "Dan_Ross": (2, {"White": 0.5}),
        "Eve_Nobody": (2, {}),  # no positive score: left out
        "Fay_Both": (2, {"Asian": 0.4, "White": 3.0}),  # two positive: ambiguous, left out
    })
    attrs = read_lfw_attributes(tmp_path / "attrs.txt")
    assert attrs["Ann_Lee/Ann_Lee_0001.jpg"]["Asian"] == 1.5
    out, stats = from_lfw(tmp_path / "lfw", tmp_path / "attrs.txt", tmp_path / "out", max_per_person=10)
    assert stats.pop("_ambiguous_people_left_out") == 2  # Eve (none) and Fay (two)
    assert set(stats) == {"Asian", "White"}
    assert stats["Asian"]["genuine"] == 3 + 1          # C(3,2) + C(2,2)
    assert stats["White"]["genuine"] == 45 + 1         # capped at 10 photos: C(10,2) + C(2,2)
    for g in stats:
        pairs = read_pairs(out / "pairs" / f"{g}.txt")
        for a, b, y in pairs:
            same = a.split("/")[0] == b.split("/")[0]
            assert same == bool(y)                     # impostors are always different people
        assert sum(1 for *_, y in pairs if not y) == stats[g]["impostor"] >= 1
        assert (out / "images" / g / pairs[0][0]).exists()  # symlinked images resolve
    for g in ("Asian", "White"):
        text = (out / "pairs" / f"{g}.txt").read_text()
        assert "Eve_Nobody" not in text and "Fay_Both" not in text
    assert (out / "PROXY_LABELS").exists()
