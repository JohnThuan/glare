// Threshold explorer: drag the match threshold, watch who gets wrongly rejected or wrongly matched.
// Data: /results/audit.json from `python -m glare report <results> --web` (score histograms per group).

interface Hist { gen: number[]; imp: number[] }
interface AuditConfig {
  name: string; precision: string; backbone: string; threshold: number;
  p50_ms: number; p99_ms: number | null; faces_per_s: number | null; hardware: string;
  groups: Record<string, Hist>;
}
interface Audit { dataset: string; target_fmr: number; bins: number[]; configs: AuditConfig[] }

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector(sel) as T;
export const pretty = (g: string) =>
  (/^[IV]+-[IV]+/.test(g) ? "Type " : "") + g.replace("_lowlight", ", low light").replace("_bright", ", bright").replaceAll("_", " ");
const sum = (a: number[], from = 0, to = a.length) => { let s = 0; for (let i = from; i < to; i++) s += a[i]; return s; };

// Same interval as glare/metrics.py::wilson_ci, so the page and the report agree.
export function wilson(k: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [NaN, NaN];
  const p = k / n, d = 1 + (z * z) / n;
  const mid = (p + (z * z) / (2 * n)) / d;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}

interface Rate { group: string; k: number; n: number; rate: number; ci: [number, number] }

// Below this many pairs a group's rate rests on a handful of people (about 9 pairs each),
// and pair-based intervals overstate how sure we are. Shown, but never used in a verdict.
const MIN_PAIRS = 500;

// Threshold = bins[i]. Scores below it are rejected, scores at or above it are matched.
function ratesAt(cfg: AuditConfig, i: number) {
  const rejects: Rate[] = [], accepts: Rate[] = [];
  for (const [g, h] of Object.entries(cfg.groups)) {
    const nG = sum(h.gen), nI = sum(h.imp);
    const fr = sum(h.gen, 0, i), fa = sum(h.imp, i);
    rejects.push({ group: g, k: fr, n: nG, rate: nG ? fr / nG : NaN, ci: wilson(fr, nG) });
    accepts.push({ group: g, k: fa, n: nI, rate: nI ? fa / nI : NaN, ci: wilson(fa, nI) });
  }
  return { rejects, accepts };
}

function pct(x: number) {
  if (!isFinite(x)) return "-";
  return x < 0.001 ? `${(x * 100).toFixed(3)}%` : `${(x * 100).toFixed(2)}%`;
}

function bars(el: HTMLElement, rates: Rate[]) {
  const top = Math.max(...rates.map((r) => r.ci[1]).filter(isFinite), 1e-6);
  el.replaceChildren(...rates.map((r) => {
    const row = document.createElement("div");
    row.className = "bar ci";
    const label = document.createElement("span");
    label.textContent = pretty(r.group);
    if (r.n < MIN_PAIRS) {
      const small = document.createElement("small");
      small.textContent = " (small sample)";
      label.append(small);
    }
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${(100 * r.rate) / top}%`;
    const whisker = document.createElement("div");
    whisker.className = "whisker";
    whisker.style.left = `${(100 * r.ci[0]) / top}%`;
    whisker.style.width = `${(100 * (r.ci[1] - r.ci[0])) / top}%`;
    whisker.title = `95% interval ${pct(r.ci[0])} to ${pct(r.ci[1])}`;
    track.append(fill, whisker);
    const val = document.createElement("span");
    val.innerHTML = `${pct(r.rate)} <small>${r.k.toLocaleString()} / ${r.n.toLocaleString()}</small>`;
    row.append(label, track, val);
    return row;
  }));
}

// "X is wrongly rejected 3.1x as often as Y" only when the intervals don't overlap;
// otherwise say the difference could be noise. Never overclaim on a slide.
function verdict(rates: Rate[], what: string, none: string): string {
  const ok = rates.filter((r) => r.n >= MIN_PAIRS);
  if (ok.length < 2) return "";
  const worst = ok.reduce((a, b) => (b.rate > a.rate ? b : a));
  const best = ok.reduce((a, b) => (b.rate < a.rate ? b : a));
  if (worst.rate === 0) return none;
  const name = (r: Rate) => pretty(r.group);
  if (worst.ci[0] <= best.ci[1]) return "The differences between groups here could be noise (the intervals overlap).";
  if (best.rate === 0) return `${name(worst)} is ${what}; ${name(best)} never is (intervals don't overlap).`;
  return `${name(worst)} is ${what} ${(worst.rate / best.rate).toFixed(1)}x as often as ${name(best)} (intervals don't overlap).`;
}

export async function initAudit() {
  const msg = $("#a-msg");
  let audit: Audit;
  try {
    const res = await fetch("/results/audit.json");
    if (!res.ok) throw new Error(String(res.status));
    audit = await res.json();
  } catch {
    msg.textContent = "No audit data yet. Run a sweep, then `python -m glare report <results> --web`.";
    return;
  }
  const pick = $<HTMLSelectElement>("#a-config");
  const slider = $<HTMLInputElement>("#a-thr");
  const modelName = (n: string) => n.replace("r50_", "ResNet-50 ").replace("mbf_", "MobileFaceNet ").replace("fp", "FP").replaceAll("_", " ");
  pick.replaceChildren(...audit.configs.map((c, i) => new Option(modelName(c.name), String(i))));
  slider.max = String(audit.bins.length - 1);
  msg.textContent = `${audit.dataset}. The starting threshold is the one a vendor would ship: false-match rate ${audit.target_fmr} on everyone pooled.`;

  const calibrated = (c: AuditConfig) => audit.bins.findIndex((b) => b >= c.threshold);
  const cfg = () => audit.configs[+pick.value];

  const show = () => {
    const c = cfg(), i = +slider.value;
    const t = audit.bins[i], tc = calibrated(c);
    $("#a-t").textContent = t.toFixed(4);
    $("#a-tnote").textContent = i === tc ? "(the shipped threshold)" : `(shipped: ${audit.bins[tc].toFixed(4)})`;
    const { rejects, accepts } = ratesAt(c, i);
    bars($("#a-rej"), rejects);
    bars($("#a-acc"), accepts);
    $("#a-rej-v").textContent = verdict(rejects, "wrongly rejected", "Nobody is wrongly rejected at this threshold.")
      + (rejects.some((r) => r.n > 0 && r.n < MIN_PAIRS) ? " Small-sample groups are left out of this comparison." : "");
    $("#a-acc-v").textContent = verdict(accepts, "wrongly matched", "Nobody is wrongly matched at this threshold.");
    const tput = c.faces_per_s ? `, ${Math.round(c.faces_per_s).toLocaleString()} faces/s at batch 32` : "";
    const p99 = c.p99_ms ? ` (p99 ${c.p99_ms.toFixed(1)} ms)` : "";
    $("#a-speed").textContent = `${c.p50_ms.toFixed(1)} ms per face p50${p99}${tput}, on ${c.hardware}`;
  };
  const reset = () => { slider.value = String(calibrated(cfg())); show(); };
  pick.onchange = reset;
  slider.oninput = show;
  $("#a-reset").onclick = reset;
  reset();
}
