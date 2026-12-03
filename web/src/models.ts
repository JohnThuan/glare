// ONNX Runtime Web: WebGPU when the browser has it, multithreaded WASM otherwise.
// Same .onnx files as the Python harness and the GPU server, so the face never has
// to leave the device to be checked.
import * as ort from "onnxruntime-web/webgpu";

ort.env.wasm.wasmPaths = "/ort/";
ort.env.logLevel = "error";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

export type Backend = "webgpu" | "wasm";

export interface Model {
  session: ort.InferenceSession;
  backend: Backend;
  input: string;
  url: string;
}

const cache = new Map<string, Promise<Model>>();
export let activeBackend: Backend | "-" = "-"; // what actually loaded (WebGPU can silently be unavailable)

// Some browsers expose a software "WebGPU" (e.g. SwiftShader) that is 50-100x slower
// than WASM. Only use WebGPU when the adapter is real hardware.
export async function pickBackend(): Promise<Backend> {
  const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<any> } }).gpu;
  if (!gpu) return "wasm";
  try {
    const a = await gpu.requestAdapter();
    if (!a) return "wasm";
    const info = a.info ?? {};
    const soft = a.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(`${info.vendor} ${info.architecture} ${info.description}`);
    return soft ? "wasm" : "webgpu";
  } catch {
    return "wasm";
  }
}

export function load(url: string, prefer: Backend = "webgpu"): Promise<Model> {
  const key = `${url}|${prefer}`;
  if (!cache.has(key)) cache.set(key, create(url, prefer));
  return cache.get(key)!;
}

async function create(url: string, prefer: Backend): Promise<Model> {
  const order: Backend[] = prefer === "webgpu" && "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"];
  let last: unknown;
  for (const backend of order) {
    try {
      const session = await ort.InferenceSession.create(url, {
        executionProviders: [backend],
        graphOptimizationLevel: "all",
      });
      activeBackend = backend;
      return { session, backend, input: session.inputNames[0], url };
    } catch (e) {
      last = e; // e.g. WebGPU adapter unavailable: fall through to WASM
    }
  }
  throw last;
}

export async function run(m: Model, data: Float32Array, dims: number[]): Promise<ort.Tensor[]> {
  const out = await m.session.run({ [m.input]: new ort.Tensor("float32", data, dims) });
  return m.session.outputNames.map((n) => out[n]);
}
