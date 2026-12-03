// The lamp test: a replica of vendor-style "facial analysis" scoring, plus the same
// capture-condition perturbations as glare/robustness.py, so the demo works in any
// room. (Or just turn off a real lamp.) Never used for any decision.
import { load, run, type Backend } from "./models";

export type Condition = "clean" | "dim lamp" | "backlit window" | "cheap webcam" | "motion blur" | "glasses";
export const CONDITIONS: Condition[] = ["clean", "dim lamp", "backlit window", "cheap webcam", "motion blur", "glasses"];

const small = new OffscreenCanvas(48, 48);
const smallCtx = small.getContext("2d")!;
const big = new OffscreenCanvas(112, 112);
const bigCtx = big.getContext("2d", { willReadFrequently: true })!;
const gray = new OffscreenCanvas(64, 64);
const grayCtx = gray.getContext("2d", { willReadFrequently: true })!;

export function perturb(img: ImageData, c: Condition): ImageData {
  const out = new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
  const d = out.data, w = img.width, h = img.height;
  if (c === "dim lamp") {
    for (let i = 0; i < d.length; i += 4) for (let k = 0; k < 3; k++) d[i + k] = 255 * Math.pow(d[i + k] / 255, 1.8);
  } else if (c === "backlit window") {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const r = Math.min(1, Math.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)));
      const m = Math.max(0, Math.min(1, 1 - 0.55 * (1 - r)));
      const i = 4 * (y * w + x);
      for (let k = 0; k < 3; k++) d[i + k] = d[i + k] * m + 255 * (1 - m) * 0.15;
    }
  } else if (c === "cheap webcam") {
    bigCtx.putImageData(img, 0, 0);
    smallCtx.imageSmoothingQuality = "low";
    smallCtx.drawImage(big, 0, 0, 48, 48);
    bigCtx.imageSmoothingEnabled = true;
    bigCtx.drawImage(small, 0, 0, 112, 112);
    return bigCtx.getImageData(0, 0, 112, 112);
  } else if (c === "motion blur") {
    const src = img.data, k = 9, half = 4;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let ch = 0; ch < 3; ch++) {
      let s = 0;
      for (let t = -half; t <= half; t++) s += src[4 * (y * w + Math.min(w - 1, Math.max(0, x + t))) + ch];
      d[4 * (y * w + x) + ch] = s / k;
    }
  } else if (c === "glasses") {
    for (let y = 44; y < 59; y++) for (let x = 26; x < 86; x++) {
      const i = 4 * (y * w + x);
      for (let k = 0; k < 3; k++) d[i + k] *= 0.25;
    }
  }
  return out;
}

export const EMOTIONS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"];

// FER+ (8 emotions) -> one 0-100 "affect score" (50 = neutral), the kind of single number
// vendor dashboards show recruiters. Same formula as glare/models.py::affect_score.
export function affectScore(p: number[]): number {
  const pos = p[1] + 0.5 * p[2];
  const neg = p[4] + p[5] + p[7] + 0.5 * (p[3] + p[6]);
  return Math.max(0, Math.min(100, 50 + 50 * (pos - neg)));
}

export async function emotionProbs(img: ImageData, backend: Backend): Promise<number[]> {
  const model = await load("/models/emotion-ferplus-8.onnx", backend);
  bigCtx.putImageData(img, 0, 0);
  grayCtx.drawImage(big, 0, 0, 64, 64);
  const px = grayCtx.getImageData(0, 0, 64, 64).data;
  const x = new Float32Array(64 * 64);
  for (let i = 0; i < x.length; i++) x[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
  const [out] = await run(model, x, [1, 1, 64, 64]);
  const logits = out.data as Float32Array;
  const mx = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - mx));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
}
