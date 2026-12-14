"""Command line.

    python -m glare fetch                                  # download + patch models
    python -m glare synthetic data/synth                  # fake data to test the pipeline
    python -m glare rfw /path/to/RFW/test data/rfw         # convert real RFW
    python -m glare lfw lfw/ lfw_attributes.txt data/lfw   # LFW proxy (no request needed)
    python -m glare cc raw/cc raw/cc/CasualConversations.json data/cc   # Casual Conversations
    python -m glare sweep data/rfw --out results/rfw.jsonl # speed vs fairness, all configs
    python -m glare report results/rfw.jsonl               # chart + table
    python -m glare robustness data/rfw                     # lamp / webcam / glasses tests
    python -m glare gate results/rfw.jsonl                 # exit 1 if a config makes any group worse
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from glare import data as D
from glare import report as R
from glare.variants import Config, default_grid


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="glare")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch", help="download + patch pretrained models")
    s = sub.add_parser("synthetic"); s.add_argument("out")
    s = sub.add_parser("rfw"); s.add_argument("rfw_test_dir"); s.add_argument("out")
    s = sub.add_parser("lfw", help="LFW + attribute scores as a proxy for RFW")
    s.add_argument("lfw_dir", help="folder of Name/Name_0001.jpg (lfw or lfw-deepfunneled)")
    s.add_argument("attributes", help="lfw_attributes.txt from Columbia")
    s.add_argument("out")

    s = sub.add_parser("cc", help="Casual Conversations: consented, self-reported age/gender, skin type, low-light labels")
    s.add_argument("video_root", help="folder the metadata's video paths are relative to")
    s.add_argument("metadata", help="the dataset's annotation JSON")
    s.add_argument("out")
    s.add_argument("--frames", type=int, default=3, help="frames taken from each video")
    s.add_argument("--no-lighting-split", action="store_true", help="group by skin type only")
    s.add_argument("--min-impostors", type=int, default=50_000, help="impostor pairs per group, at least")
    s.add_argument("--design", choices=["cross", "lighting"], default="cross",
                   help="lighting = same people, bright-vs-bright against dark-vs-dark (the controlled test)")

    s = sub.add_parser("gate", help="block configs that make any group's error rate measurably worse")
    s.add_argument("results", help="results.jsonl from a sweep (its _scores folder is used)")
    s.add_argument("--baseline", help="config to compare against (default: each backbone's fp32)")
    s.add_argument("--only", nargs="*", help="configs to check (default: all)")
    s.add_argument("--fmr", type=float, default=1e-3)
    s.add_argument("--tolerance", type=float, default=0.10, help="allowed relative rise in a group's error rate")
    s.add_argument("--alpha", type=float, default=0.05)

    s = sub.add_parser("sweep")
    s.add_argument("dataset")
    s.add_argument("--out", default="results/results.jsonl")
    s.add_argument("--fmr", type=float, default=1e-3, help="target false-match rate (fraud let through)")
    s.add_argument("--only", nargs="*", help="config names to run (default: the full grid)")
    s.add_argument("--gpu", action="store_true", help="use CUDA/TensorRT providers")
    s.add_argument("--iters", type=int, default=30)
    s.add_argument("--det-size", type=int, default=640, help="detector input size (320 is plenty for small photos like LFW's 250px)")
    s.add_argument("--min-genuine", type=int, default=100,
                   help="leave out groups with fewer genuine pairs than this (their error rate is noise)")

    s = sub.add_parser("report"); s.add_argument("results"); s.add_argument("--batch", default="1")
    s.add_argument("--web", action="store_true", help="also write the browser speed-dial data")
    s.add_argument("--hardware", default="", help='label for latency numbers, e.g. "A10G, TensorRT"')

    s = sub.add_parser("robustness")
    s.add_argument("dataset")
    s.add_argument("--backbone", default="r50")
    s.add_argument("--out", default="results/robustness.json")
    s.add_argument("--gpu", action="store_true", help="embed on CUDA (the CPU path takes hours on big datasets)")

    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        from glare.fetch import fetch

        fetch()
    elif a.cmd == "synthetic":
        print("wrote", D.synthetic(a.out))
    elif a.cmd == "rfw":
        print("wrote", D.from_rfw(a.rfw_test_dir, a.out))
    elif a.cmd == "lfw":
        out, stats = D.from_lfw(a.lfw_dir, a.attributes, a.out)
        print("wrote", out)
        left_out = stats.pop("_ambiguous_people_left_out", 0)
        for g, st in stats.items():
            print(f"  {g:7s} {st['people']:5d} people  {st['genuine']:6d} genuine  {st['impostor']:6d} impostor pairs")
        print(f"  left out: {left_out} people with no single clear group")
        print("Groups are PROXY labels (attribute classifier scores). Label results accordingly.")
    elif a.cmd == "cc":
        out, stats = D.from_casual_conversations(a.video_root, a.metadata, a.out, a.frames,
                                                 min_impostors=a.min_impostors, split_lighting=not a.no_lighting_split,
                                                 design=a.design)
        print("wrote", out)
        for g, st in stats.items():
            print(f"  {g:16s} {st['people']:5d} people  {st['genuine']:6d} genuine  {st['impostor']:7d} impostor pairs")
    elif a.cmd == "gate":
        import sys

        from glare.gate import gate
        from glare.sweep import scores_dir

        ok = gate(scores_dir(a.results), a.baseline, a.only, a.fmr, a.tolerance, a.alpha)
        print("\nGATE:", "pass" if ok else "BLOCKED (a config made some group measurably worse)")
        sys.exit(0 if ok else 1)
    elif a.cmd == "sweep":
        from glare.sweep import run

        from glare.models import MODELS, Detector

        det_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else None  # alignment runs once, so plain CUDA
        data = D.load(a.dataset, Detector(MODELS / "buffalo_l/det_10g.onnx", size=a.det_size, providers=det_providers))
        for g in [g for g, d in data.items() if sum(1 for *_, y in d.usable_pairs() if y) < a.min_genuine]:
            n = sum(1 for *_, y in data[g].usable_pairs() if y)
            print(f"leaving out {g}: only {n} genuine pairs (< --min-genuine {a.min_genuine}), too few to measure")
            del data[g]
        grid = default_grid(sorted(data))
        if a.only:
            grid = [c for c in grid if c.name in set(a.only)]
        providers = (["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else None)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        print(f"{len(grid)} configs, groups: {', '.join(f'{g} ({len(d.usable_pairs())} pairs)' for g, d in data.items())}")
        run(grid, data, a.out, a.fmr, providers, iters=a.iters)
    elif a.cmd == "report":
        rows = R.load(a.results)
        synthetic = any(Path(a.results).parent.glob("SYNTHETIC")) or "synth" in a.results
        proxy = "lfw" in Path(a.results).name
        dataset = R.dataset_label(Path(a.results).name, synthetic)
        png = R.chart(rows, Path(a.results).with_suffix(".png"), a.batch, synthetic, proxy)
        fmr_png = R.fmr_chart(rows, Path(a.results).with_name(Path(a.results).stem + "_fmr.png"), synthetic, proxy)
        md = Path(a.results).with_suffix(".md")
        text = R.table(rows, a.batch)
        from glare.sweep import scores_dir as _sd

        base = _sd(a.results) / f"{rows[0]['config']['name']}.npz"
        light = R.lighting_table(base, rows[0]["verification"]["threshold"]) if base.exists() else ""
        if light:
            text += f"\n\nLighting, same people ({rows[0]['config']['name']}):\n\n" + light
        md.write_text(text + "\n")
        print(text)
        print("\nchart:", png, "\nfalse-accept chart:", fmr_png, "\ntable:", md)
        if a.web:
            import shutil

            pub = Path(__file__).resolve().parent.parent / "web/public/results"
            pub.mkdir(parents=True, exist_ok=True)
            (pub / "dial.json").write_text(json.dumps(R.dial_json(rows, a.batch, synthetic, a.hardware, dataset), indent=1))
            from glare.sweep import scores_dir

            audit = R.audit_json(rows, scores_dir(a.results), dataset, a.hardware)
            if audit["configs"]:
                (pub / "audit.json").write_text(json.dumps(audit))
                print("web: audit.json for the threshold explorer")
            else:
                print("no raw scores next to these results, so no threshold explorer data (re-run the sweep)")
            shutil.copy(png, pub / "pareto.png")
            print("web:", pub, "(rebuild: cd web && npm run build)")
    elif a.cmd == "robustness":
        from glare.models import EmotionModel, Embedder
        from glare.robustness import analysis_instability, verification_under_conditions
        from glare.variants import BACKBONES

        data = D.load(a.dataset)
        faces = next(iter(data.values())).faces[:200]
        res = {
            "analysis": analysis_instability(EmotionModel(), faces),
            "verification": verification_under_conditions(
                Embedder(BACKBONES[a.backbone], ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else None), data),
        }
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
