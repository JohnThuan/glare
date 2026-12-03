// Face detection (SCRFD), alignment, and model-input tensors, in the browser.
// Mirrors glare/models.py and glare/align.py so on-device results match the server.
import { load, run, type Backend } from "./models";

export interface Face {
  box: [number, number, number, number];
  score: number;
  landmarks: number[][]; // 5 x [x, y] in video pixels
}

const DET_SIZE = 320; // det_500m at 320px: fast enough for every frame on a laptop
const STRIDES = [8, 16, 32];

// Where ArcFace expects eyes, nose, mouth corners in its 112x112 crop.
export const TEMPLATE = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

const detCanvas = new OffscreenCanvas(DET_SIZE, DET_SIZE);
const detCtx = detCanvas.getContext("2d", { willReadFrequently: true })!;

export async function detect(src: CanvasImageSource, w: number, h: number, backend: Backend): Promise<Face | null> {
  const model = await load("/models/det_500m.onnx", backend);
  const scale = DET_SIZE / Math.max(w, h);
  detCtx.fillStyle = "#000";
  detCtx.fillRect(0, 0, DET_SIZE, DET_SIZE);
  detCtx.drawImage(src, 0, 0, w * scale, h * scale);
  const px = detCtx.getImageData(0, 0, DET_SIZE, DET_SIZE).data;
  const plane = DET_SIZE * DET_SIZE;
  const x = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    x[i] = (px[4 * i] - 127.5) / 128;
    x[plane + i] = (px[4 * i + 1] - 127.5) / 128;
    x[2 * plane + i] = (px[4 * i + 2] - 127.5) / 128;
  }
  const outs = await run(model, x, [1, 3, DET_SIZE, DET_SIZE]);
  let best: Face | null = null;
  STRIDES.forEach((stride, s) => {
    const scores = outs[s].data as Float32Array;
    const boxes = outs[s + 3].data as Float32Array;
    const kps = outs[s + 6].data as Float32Array;
    const g = DET_SIZE / stride;
    for (let i = 0; i < scores.length; i++) {
      if (scores[i] < 0.5 || (best && scores[i] <= best.score)) continue;
      const cell = Math.floor(i / 2); // 2 anchors per location
      const cx = (cell % g) * stride, cy = Math.floor(cell / g) * stride;
      const b = boxes.subarray(4 * i, 4 * i + 4);
      const k = kps.subarray(10 * i, 10 * i + 10);
      best = {
        score: scores[i],
        box: [(cx - b[0] * stride) / scale, (cy - b[1] * stride) / scale, (cx + b[2] * stride) / scale, (cy + b[3] * stride) / scale],
        landmarks: [0, 1, 2, 3, 4].map((j) => [(cx + k[2 * j] * stride) / scale, (cy + k[2 * j + 1] * stride) / scale]),
      };
    }
  });
  return best;
}

// Least-squares similarity transform (rotation + uniform scale + shift) mapping the
// landmarks onto the template: x' = a x - b y + tx, y' = b x + a y + ty.
export function similarity(src: number[][], dst: number[][] = TEMPLATE): number[] {
  const n = src.length;
  let mx = 0, my = 0, ux = 0, uy = 0;
  for (let i = 0; i < n; i++) { mx += src[i][0]; my += src[i][1]; ux += dst[i][0]; uy += dst[i][1]; }
  mx /= n; my /= n; ux /= n; uy /= n;
  let sxx = 0, sab = 0, sba = 0;
  for (let i = 0; i < n; i++) {
    const x = src[i][0] - mx, y = src[i][1] - my, u = dst[i][0] - ux, v = dst[i][1] - uy;
    sxx += x * x + y * y;
    sab += x * u + y * v;
    sba += x * v - y * u;
  }
  const a = sab / sxx, b = sba / sxx;
  return [a, -b, ux - a * mx + b * my, b, a, uy - b * mx - a * my]; // row-major 2x3
}

// Draw the aligned 112x112 face. The canvas transform does the warp (bilinear).
export function alignTo(ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D, src: CanvasImageSource, lm: number[][]): void {
  const m = similarity(lm);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 112, 112);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.setTransform(m[0], m[3], m[1], m[4], m[2], m[5]);
  ctx.drawImage(src, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

// RGBA 112x112 -> ArcFace input (1,3,112,112) in [-1, 1].
export function arcfaceTensor(img: ImageData): Float32Array {
  const p = 112 * 112, out = new Float32Array(3 * p), d = img.data;
  for (let i = 0; i < p; i++) {
    out[i] = (d[4 * i] - 127.5) / 127.5;
    out[p + i] = (d[4 * i + 1] - 127.5) / 127.5;
    out[2 * p + i] = (d[4 * i + 2] - 127.5) / 127.5;
  }
  return out;
}

export async function embed(img: ImageData, url: string, backend: Backend): Promise<Float32Array> {
  const model = await load(url, backend);
  const [out] = await run(model, arcfaceTensor(img), [1, 3, 112, 112]);
  const e = Float32Array.from(out.data as Float32Array);
  let n = 0;
  for (const v of e) n += v * v;
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < e.length; i++) e[i] /= n;
  return e;
}

export function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
