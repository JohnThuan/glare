"""results.jsonl -> Pareto chart (speed vs fairness gap) + markdown table for the deck.

A config is on the Pareto frontier if no other config is both faster AND fairer.
Those are the only configs worth putting in front of a board."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def dataset_label(results_name: str, synthetic: bool = False) -> str:
    if synthetic:
        return "SYNTHETIC data (pipeline demo, not a finding)"
    n = results_name.lower()
    if n.startswith("cc"):
        return "Casual Conversations (self-reported age/gender, annotated skin type)"
    if "lfw" in n:
        return "LFW with PROXY demographic labels (attribute classifier)"
    if "rfw" in n:
        return "RFW (Racial Faces in the Wild)"
    return Path(results_name).stem


def load(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def pareto(rows: list[dict], batch: str = "1") -> list[dict]:
    pts = [(r["latency"]["batches"][batch]["p50_ms"], r["verification"]["fnmr_gap"], r) for r in rows]
    front = [r for lat, gap, r in pts if not any(l2 <= lat and g2 <= gap and (l2, g2) != (lat, gap) for l2, g2, _ in pts)]
    return sorted(front, key=lambda r: r["latency"]["batches"][batch]["p50_ms"])


def chart(rows: list[dict], out: str | Path, batch: str = "1", synthetic: bool = False, proxy: bool = False) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    front = {r["config"]["name"] for r in pareto(rows, batch)}
    for r in rows:
        x = r["latency"]["batches"][batch]["p50_ms"]
        y = r["verification"]["fnmr_gap"] * 100
        on = r["config"]["name"] in front
        int8 = r["config"]["precision"] == "int8"
        ax.scatter(x, y, s=70 if on else 34, c="black" if on else "#9a9a9a",
                   marker="s" if int8 else "o", zorder=3, edgecolors="none")
        ax.annotate(r["config"]["name"].replace("_", " "), (x, y), fontsize=6.5, xytext=(4, 3),
                    textcoords="offset points", color="black" if on else "#777")
    fr = pareto(rows, batch)
    ax.plot([r["latency"]["batches"][batch]["p50_ms"] for r in fr],
            [r["verification"]["fnmr_gap"] * 100 for r in fr], color="black", lw=1, zorder=2)
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)  # never zoom in: a few-pair difference must look small
    ax.set_xlabel(f"latency per frame, p50 (ms, batch {batch}, log scale)  →  slower")
    ax.set_ylabel("false-reject gap between groups (percentage points)  →  less fair")
    title = "Speed vs. fairness gap, per configuration"
    sub = ("\nSYNTHETIC DATA: pipeline demo, not a finding" if synthetic else
           "\nLFW with PROXY demographic labels (attribute classifier scores)" if proxy else "")
    ax.set_title(title + sub, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.text(0.99, 0.01, "■ int8   ● fp32/fp16   black = Pareto frontier", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="#555")
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC", transform=ax.transAxes, fontsize=60, color="#000", alpha=0.06,
                ha="center", va="center", rotation=20)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out)
    plt.close(fig)
    return out


def table(rows: list[dict], batch: str = "1") -> str:
    groups = [g["group"] for g in rows[0]["verification"]["groups"]]
    head = (["config", "MB", f"p50 ms (b{batch})", "faces/s (b32)"] + [f"FNMR {g}" for g in groups]
            + [f"FMR {g} [95% CI]" for g in groups] + ["gap", "worst"])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    front = {r["config"]["name"] for r in pareto(rows, batch)}
    for r in sorted(rows, key=lambda r: r["latency"]["batches"][batch]["p50_ms"]):
        v = r["verification"]
        fn = {g["group"]: g["fnmr"] for g in v["groups"]}
        fm = {g["group"]: _rate_ci(g, "fmr") for g in v["groups"]}
        b32 = r["latency"]["batches"].get("32", {}).get("faces_per_s", float("nan"))
        name = r["config"]["name"] + (" ★" if r["config"]["name"] in front else "")
        lines.append("| " + " | ".join([
            name, f"{r['model_mb']:.0f}", f"{r['latency']['batches'][batch]['p50_ms']:.1f}", f"{b32:.0f}",
            *[f"{fn[g]*100:.2f}%" for g in groups], *[fm[g] for g in groups],
            f"{v['fnmr_gap']*100:.2f}", v["worst_group"]]) + " |")
    lines.append("\n★ = on the Pareto frontier (nothing else is both faster and fairer).")
    method = rows[0]["verification"].get("ci_method", "wilson") if rows else "wilson"
    how = ("95%, resampling people (each person's pairs kept together)" if method == "person bootstrap"
           else "Wilson 95% on pairs")
    lines.append(f"FMR = false accepts (different people matched). Intervals: {how}.")
    return "\n".join(lines)


def _rate_ci(g: dict, kind: str) -> str:
    ci = g.get(f"{kind}_ci")
    rate = g[kind] * 100
    if not ci or ci[0] != ci[0]:  # older results: no interval stored
        return f"{rate:.3f}%"
    return f"{rate:.3f}% [{ci[0]*100:.3f}, {ci[1]*100:.3f}]"


def dial_json(rows: list[dict], batch: str = "1", synthetic: bool = False, hardware: str = "", dataset: str = "") -> dict:
    """Data for the browser speed dial (web/public/results/dial.json)."""
    front = {r["config"]["name"] for r in pareto(rows, batch)}
    out = []
    for r in rows:
        v = r["verification"]
        out.append({
            "name": r["config"]["name"], "precision": r["config"]["precision"],
            "latency_ms": r["latency"]["batches"][batch]["p50_ms"],
            "hardware": hardware or r["latency"].get("provider", ""),
            "model_mb": r["model_mb"],
            "fnmr": {g["group"]: g["fnmr"] for g in v["groups"]},
            "gap": v["fnmr_gap"], "pareto": r["config"]["name"] in front,
        })
    return {"synthetic": synthetic, "dataset": dataset, "target_fmr": rows[0]["verification"]["target_fmr"], "rows": out}


BINS = np.round(np.arange(-0.3, 1.0 + 1e-9, 0.0025), 4)


def audit_json(rows: list[dict], scores_dir: str | Path, dataset: str = "", hardware: str = "", batch: str = "1") -> dict:
    """Data for the threshold explorer: per config and group, histograms of same-person and
    different-person scores. The browser recomputes every error rate (and its interval) at
    whatever threshold the slider is on. Binned at 0.0025, so rates are exact to one bin."""
    from glare.sweep import load_scores

    configs = []
    for r in rows:
        f = Path(scores_dir) / f"{r['config']['name']}.npz"
        if not f.exists():
            continue
        groups = {}
        for g, (gen, imp) in load_scores(f).items():
            h = lambda v: np.histogram(np.clip(v, BINS[0], BINS[-1] - 1e-6), BINS)[0].tolist()
            groups[g] = {"gen": h(gen), "imp": h(imp)}
        lat = r["latency"]["batches"]
        configs.append({
            "name": r["config"]["name"], "precision": r["config"]["precision"], "backbone": r["config"]["backbone"],
            "threshold": r["verification"]["threshold"],
            "p50_ms": lat[batch]["p50_ms"], "p99_ms": lat[batch].get("p99_ms"),
            "faces_per_s": lat.get("32", {}).get("faces_per_s"),
            "hardware": hardware or r["latency"].get("provider", ""), "groups": groups,
        })
    return {"dataset": dataset, "target_fmr": rows[0]["verification"]["target_fmr"],
            "bins": BINS.tolist(), "configs": configs}


def fmr_chart(rows: list[dict], out: str | Path, synthetic: bool = False, proxy: bool = False) -> Path:
    """False-ACCEPT rate by group for each config, with raw counts on the bars. On easy data
    (LFW) false rejects are ~0 for everyone, and the disparity shows up here instead."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    groups = [g["group"] for g in rows[0]["verification"]["groups"]]
    shades = ["#000000", "#444444", "#777777", "#999999", "#bbbbbb", "#dddddd"]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    x = np.arange(len(rows))
    w = 0.8 / len(groups)
    for i, g in enumerate(groups):
        vals, labels, lo, hi = [], [], [], []
        for r in rows:
            gg = next(v for v in r["verification"]["groups"] if v["group"] == g)
            vals.append(gg["fmr"] * 100)
            labels.append(f"{round(gg['fmr'] * gg['n_impostor'])}")
            ci = gg.get("fmr_ci") or (float("nan"), float("nan"))
            lo.append(max(0.0, vals[-1] - ci[0] * 100) if ci[0] == ci[0] else 0.0)
            hi.append(max(0.0, ci[1] * 100 - vals[-1]) if ci[1] == ci[1] else 0.0)
        has_ci = any(hi)
        bars = ax.bar(x + (i - (len(groups) - 1) / 2) * w, vals, w, label=g, color=shades[i % len(shades)], edgecolor="black", lw=0.5,
                      yerr=[lo, hi] if has_ci else None, error_kw={"lw": 0.7, "capsize": 2, "ecolor": "#444"})
        for b, lab in zip(bars, labels):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), lab, ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, [r["config"]["name"].replace("_", " ").replace("mbf ", "MobileFace ").replace("r50 ", "ResNet-50 ") for r in rows], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("false accepts: different people matched (%)")
    sub = ("\nSYNTHETIC DATA" if synthetic else "\nLFW, PROXY demographic labels" if proxy else "")
    ax.set_title("Who gets impersonated? False-accept rate by group at one shared threshold" + sub, fontsize=10)
    ax.text(0.99, 0.98, "numbers on bars = false-accept count; whiskers = 95% interval", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out)
    plt.close(fig)
    return out


def lighting_table(scores_file: str | Path, threshold: float) -> str:
    """For the lighting design: per skin bucket, low-light minus bright error rate on the
    same people, with a paired person-level interval. Empty string if the groups aren't paired."""
    from glare.metrics import paired_rate_diff

    z = np.load(scores_file)
    groups = sorted({k.split("|")[0] for k in z.files})
    buckets = sorted({g.rsplit("_", 1)[0] for g in groups if g.endswith("_bright") and g.replace("_bright", "_lowlight") in groups})
    if not buckets or f"{groups[0]}|gen_people" not in z.files:
        return ""
    lines = ["| skin type | people | kind | bright | low light | low light - bright [95% CI] | real? |",
             "|---|---|---|---|---|---|---|"]
    for b in buckets:
        for kind, key, wrong in (("false rejects", "gen", lambda v: v < threshold), ("false accepts", "imp", lambda v: v >= threshold)):
            if not len(np.intersect1d(z[f"{b}_bright|gen_people"], z[f"{b}_lowlight|gen_people"])):
                return ""  # different people in each lighting group: not a paired design, nothing to compare
            d = paired_rate_diff(wrong(z[f"{b}_bright|{key}"]), z[f"{b}_bright|{key}_people"],
                                 wrong(z[f"{b}_lowlight|{key}"]), z[f"{b}_lowlight|{key}_people"])
            lo, hi = d["diff_ci"]
            real = "yes" if lo > 0 or hi < 0 else "no (CI includes 0)"
            lines.append(f"| {b} | {d['people']} | {kind} | {d['rate_a']*100:.2f}% | {d['rate_b']*100:.2f}% | "
                         f"{d['diff']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] | {real} |")
    return "\n".join(lines)
