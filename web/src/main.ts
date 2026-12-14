// Glare demo: 1) lamp test  2) verify (on-device or server)  3) speed dial  4) threshold explorer.
import { initAudit } from "./audit";
import { alignTo, detect, dot, embed, type Face } from "./face";
import { affectScore, CONDITIONS, EMOTIONS, emotionProbs, perturb, type Condition } from "./lamp";
import { activeBackend, pickBackend, type Backend } from "./models";

const $ = <T extends HTMLElement = HTMLElement>(sel: string) => document.querySelector(sel) as T;
const video = $<HTMLVideoElement>("#video");
const overlay = $<HTMLCanvasElement>("#overlay");
const octx = overlay.getContext("2d")!;
const faceCanvas = $<HTMLCanvasElement>("#face");
const fctx = faceCanvas.getContext("2d", { willReadFrequently: true })!;

const EMBED_MODEL = "/models/w600k_mbf.onnx";
const state = {
  tab: "lamp" as "lamp" | "verify" | "dial" | "audit",
  backend: "wasm" as Backend, // replaced by pickBackend() at startup
  condition: "clean" as Condition,
  history: [] as number[],
  mode: "edge" as "edge" | "server",
  template: null as Float32Array | null,
  enroll: [] as Float32Array[],
  enrolling: false,
  threshold: 0.3,
  scores: [] as number[],
  lowStreak: 0,
  status: "not enrolled",
  bytesSent: 0,
  ws: null as WebSocket | null,
  session: null as { session: string; token: string } | null,
  busy: false,
};

// ---------- tabs ----------
document.querySelectorAll<HTMLButtonElement>("[data-tab]").forEach((b) =>
  b.addEventListener("click", () => {
    state.tab = b.dataset.tab as typeof state.tab;
    document.querySelectorAll("[data-tab]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    document.querySelectorAll<HTMLElement>("[data-panel]").forEach((p) => (p.hidden = p.dataset.panel !== state.tab));
    $("#camera-wrap").hidden = state.tab === "dial" || state.tab === "audit";
  }),
);

// ---------- lamp test controls ----------
const condBox = $("#conditions");
for (const c of CONDITIONS) {
  const b = document.createElement("button");
  b.textContent = c;
  b.className = "chip";
  b.setAttribute("aria-pressed", String(c === state.condition));
  b.onclick = () => {
    state.condition = c;
    condBox.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  };
  condBox.append(b);
}

// ---------- verify controls ----------
document.querySelectorAll<HTMLInputElement>("input[name=mode]").forEach((r) =>
  r.addEventListener("change", () => {
    state.mode = r.value as "edge" | "server";
    resetVerify();
    $("#consent").hidden = state.mode !== "server";
  }),
);
$("#enroll").onclick = async () => {
  if (state.mode === "server" && !state.session) {
    const ok = await startServerSession();
    if (!ok) return;
  }
  state.enroll = [];
  state.template = null;
  state.enrolling = true;
  state.scores = [];
  state.lowStreak = 0;
  state.status = "enrolling: hold still";
  render();
};
$("#reset").onclick = () => resetVerify();

// Paint verify state right away (not only on the next camera frame: on a slow device
// that can be seconds, and stale "match" text would be misleading).
function render() {
  const st = $("#status");
  st.textContent = state.status === "needs_review" ? "needs human review" : state.status;
  st.dataset.state = state.status;
  $("#bytes").textContent = state.bytesSent === 0 ? "0 bytes: your face never left this device" : `${(state.bytesSent / 1024).toFixed(0)} KB sent to server`;
  $("#thr").textContent = state.threshold.toFixed(2);
  const last = state.scores[state.scores.length - 1];
  $("#vscore").textContent = last === undefined ? "-" : last.toFixed(2);
}

function resetVerify() {
  if (state.session) {
    fetch(`/api/sessions/${state.session.session}`, { method: "DELETE", headers: { "x-session-token": state.session.token } });
  }
  state.ws?.close();
  Object.assign(state, { ws: null, session: null, template: null, enroll: [], enrolling: false, scores: [], lowStreak: 0, status: "not enrolled", bytesSent: 0 });
  render();
}

async function startServerSession(): Promise<boolean> {
  const name = $<HTMLInputElement>("#c-name").value.trim();
  const agreed = $<HTMLInputElement>("#c-agree").checked && $<HTMLInputElement>("#c-read").checked;
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ applicant_name: name || "Demo", interview_date: new Date().toISOString().slice(0, 10), consents_to_facial_recognition: agreed, read_waiver: agreed }),
  }).then((r) => r.json());
  if (res.status !== "ok") {
    state.status = res.next || res.detail || "declined";
    render();
    return false;
  }
  state.session = { session: res.session, token: res.token };
  state.threshold = res.threshold;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/${res.session}?token=${res.token}`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.error) state.status = m.error;
    else if (m.enrolling) state.status = `enrolling ${m.enrolling}/${m.of}`;
    else if ("enrolled" in m) { state.enrolling = false; state.status = m.enrolled ? "enrolled: verifying" : m.message; state.template = m.enrolled ? new Float32Array(1) : null; }
    else if ("score" in m) { state.scores.push(m.score); state.status = m.status; }
    render();
    if (m.worker_ms !== undefined) $("#lat-server").textContent = `${m.worker_ms.toFixed(1)} ms (queue ${m.queue_ms.toFixed(1)}, model ${m.infer_ms.toFixed(1)})`;
  };
  state.ws = ws;
  await new Promise((r) => (ws.onopen = r));
  return true;
}

// ---------- camera ----------
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    $("#cam-msg").hidden = true;
    loop();
  } catch {
    $("#cam-msg").textContent = "Camera blocked. Allow camera access to run the demo. Nothing leaves this device in edge mode.";
  }
}
$("#start").onclick = async () => {
  $("#start").hidden = true;
  state.backend = await pickBackend();
  startCamera();
};

function drawOverlay(f: Face | null) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!f) return;
  octx.strokeStyle = "#fff";
  octx.lineWidth = 2;
  const [x1, y1, x2, y2] = f.box;
  octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  octx.fillStyle = "#fff";
  for (const [x, y] of f.landmarks) octx.fillRect(x - 2, y - 2, 4, 4);
}

async function sendServerFrame(kind: 1 | 2, f: Face) {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN || state.ws.bufferedAmount > 0) return;
  const c = new OffscreenCanvas(video.videoWidth, video.videoHeight);
  c.getContext("2d")!.drawImage(video, 0, 0);
  const jpeg = new Uint8Array(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.8 })).arrayBuffer());
  const head = new DataView(new ArrayBuffer(41));
  head.setUint8(0, kind);
  f.landmarks.flat().forEach((v, i) => head.setFloat32(1 + 4 * i, v, true));
  const msg = new Uint8Array(41 + jpeg.length);
  msg.set(new Uint8Array(head.buffer), 0);
  msg.set(jpeg, 41);
  state.ws.send(msg);
  state.bytesSent += msg.length;
  render();
}

function verdict(score: number): string {
  state.scores.push(score);
  state.scores = state.scores.slice(-5);
  state.lowStreak = score < state.threshold ? state.lowStreak + 1 : 0;
  if (state.status === "needs_review") return state.status;
  if (state.lowStreak >= 8) return "needs_review";
  const sorted = [...state.scores].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)];
  return state.scores.length >= 3 && median >= state.threshold ? "match" : "checking";
}

async function tick() {
  const t0 = performance.now();
  const f = await detect(video, video.videoWidth, video.videoHeight, state.backend);
  const tDet = performance.now() - t0;
  drawOverlay(f);
  $("#backend").textContent = activeBackend;
  if (!f) { $("#no-face").hidden = false; return; }
  $("#no-face").hidden = true;
  alignTo(fctx, video, f.landmarks);
  const aligned = fctx.getImageData(0, 0, 112, 112);

  if (state.tab === "lamp") {
    const img = perturb(aligned, state.condition);
    fctx.putImageData(img, 0, 0);
    const p = await emotionProbs(img, state.backend);
    const s = affectScore(p);
    state.history.push(s);
    state.history = state.history.slice(-120);
    $("#score").textContent = s.toFixed(0);
    drawSpark();
    drawEmotions(p);
  } else if (state.tab === "verify") {
    if (state.mode === "server") {
      if (state.enrolling || state.template) await sendServerFrame(state.enrolling ? 1 : 2, f);
    } else {
      const t1 = performance.now();
      const e = await embed(aligned, EMBED_MODEL, state.backend);
      const tEmb = performance.now() - t1;
      $("#lat-edge").textContent = `${(tDet + tEmb).toFixed(0)} ms (detect ${tDet.toFixed(0)}, embed ${tEmb.toFixed(0)}) on ${activeBackend}`;
      if (state.enrolling) {
        state.enroll.push(e);
        state.status = `enrolling ${state.enroll.length}/5`;
        if (state.enroll.length >= 5) {
          const t = new Float32Array(e.length);
          for (const v of state.enroll) for (let i = 0; i < t.length; i++) t[i] += v[i] / state.enroll.length;
          const n = Math.sqrt(dot(t, t));
          state.template = t.map((v) => v / n);
          state.enrolling = false;
          state.status = "enrolled: verifying";
        }
      } else if (state.template) {
        state.status = verdict(dot(state.template, e));
      }
    }
    render();
  }
}

function drawEmotions(p: number[]) {
  const box = $("#emotions");
  box.replaceChildren(...EMOTIONS.map((name, i) => {
    const row = document.createElement("div");
    row.className = "bar";
    const label = document.createElement("span");
    label.textContent = name;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${100 * p[i]}%`;
    track.append(fill);
    const val = document.createElement("span");
    val.textContent = p[i].toFixed(2);
    row.append(label, track, val);
    return row;
  }));
}

function drawSpark() {
  const c = $<HTMLCanvasElement>("#spark"), ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 2;
  ctx.beginPath();
  state.history.forEach((v, i) => {
    const x = (i / 119) * c.width, y = c.height - (v / 100) * c.height;
    if (i === 0) { ctx.save(); ctx.strokeStyle = "#ccc"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, c.height / 2); ctx.lineTo(c.width, c.height / 2); ctx.stroke(); ctx.restore(); ctx.beginPath(); }
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
}

async function loop() {
  if (!state.busy && state.tab !== "dial" && state.tab !== "audit") {
    state.busy = true;
    try { await tick(); } catch (e) { console.error(e); } finally { state.busy = false; }
  }
  setTimeout(loop, 100); // ~10 fps is plenty for a demo and keeps laptops cool
}

// ---------- speed dial ----------
interface DialRow { name: string; precision: string; latency_ms: number; hardware: string; model_mb: number; fnmr: Record<string, number>; gap: number; pareto: boolean; }
interface Dial { synthetic: boolean; dataset?: string; target_fmr: number; rows: DialRow[] }

async function initDial() {
  let dial: Dial;
  try { dial = await fetch("/results/dial.json").then((r) => r.json()); } catch { $("#dial-msg").textContent = "Run the sweep and `python -m glare report <results> --web` to fill this in."; return; }
  const rows = dial.rows.sort((a, b) => b.latency_ms - a.latency_ms); // slow -> fast
  const slider = $<HTMLInputElement>("#dial");
  slider.max = String(rows.length - 1);
  $("#dial-msg").textContent = dial.synthetic ? "SYNTHETIC DATA: pipeline demo, not a finding." : `Measured on ${dial.dataset || "the audit dataset"}, threshold fixed at false-match rate ${dial.target_fmr}.`;
  const groups = Object.keys(rows[0].fnmr);
  const maxF = Math.max(...rows.flatMap((r) => Object.values(r.fnmr)), 1e-6);
  const show = () => {
    const r = rows[+slider.value];
    $("#d-name").textContent = r.name.replaceAll("_", " ") + (r.pareto ? "  ★" : "");
    $("#d-lat").textContent = `${r.latency_ms.toFixed(1)} ms`;
    $("#d-hw").textContent = r.hardware;
    $("#d-mb").textContent = `${r.model_mb.toFixed(0)} MB`;
    $("#d-gap").textContent = `${(r.gap * 100).toFixed(2)} pts`;
    const bars = $("#d-bars");
    bars.replaceChildren(...groups.map((g) => {
      const row = document.createElement("div");
      row.className = "bar";
      const label = document.createElement("span");
      label.textContent = g;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = `${(100 * r.fnmr[g]) / maxF}%`;
      track.append(fill);
      const val = document.createElement("span");
      val.textContent = `${(r.fnmr[g] * 100).toFixed(2)}%`;
      row.append(label, track, val);
      return row;
    }));
  };
  slider.oninput = show;
  show();
}
initDial();
initAudit();
