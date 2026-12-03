// Bundle the app and copy static files + ONNX Runtime's WASM into dist/.
import { build } from "esbuild";
import { cpSync, existsSync, mkdirSync, readdirSync } from "node:fs";

mkdirSync("dist/ort", { recursive: true });
await build({
  entryPoints: ["src/main.ts"],
  bundle: true,
  format: "esm",
  target: "es2022",
  minify: true,
  sourcemap: true,
  outfile: "dist/app.js",
  // The package's default "webgpu" entry is the *bundle* build, which inlines the WASM
  // glue. Its pthread workers then re-load the whole app.js (no DOM there) and crash.
  // The non-bundle build fetches the glue from ort.env.wasm.wasmPaths (/ort/) instead.
  alias: { "onnxruntime-web/webgpu": "./node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs" },
  logLevel: "info",
});
for (const f of ["index.html", "style.css"]) cpSync(f, `dist/${f}`);
const ortDist = "node_modules/onnxruntime-web/dist";
for (const f of readdirSync(ortDist)) {
  if (f.startsWith("ort-wasm-simd-threaded.jsep.")) cpSync(`${ortDist}/${f}`, `dist/ort/${f}`);
}
if (existsSync("public")) cpSync("public", "dist", { recursive: true });
console.log("built web/dist");
