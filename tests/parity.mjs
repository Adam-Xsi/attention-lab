// Checks the JavaScript inference against logits recorded from PyTorch.
// Usage: node tests/parity.mjs [modelDir] [vectors.json] [tolerance]
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { GPT, softmax } from "../docs/gpt.js";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const dir = process.argv[2] ?? here("../docs/model");
const vectors = process.argv[3] ?? here("./vectors.json");
const tol = Number(process.argv[4] ?? 0.02);

const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
const bin = readFileSync(join(dir, "weights.bin"));
const model = new GPT(manifest, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const { cases } = JSON.parse(readFileSync(vectors, "utf8"));

let maxLogit = 0, maxAtt = 0;
const diff = (a, b) => {
  assert.equal(a.length, b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

for (const c of cases) {
  assert.deepEqual(model.encode(c.text), c.ids);
  model.setContext(c.ids);
  for (const [row, ref] of Object.entries(c.logits)) maxLogit = Math.max(maxLogit, diff(model.logits(+row), ref));
  for (const a of c.attention) {
    const w = model.attention(a.layer, a.head, a.row);
    maxAtt = Math.max(maxAtt, diff(w, a.weights));
    assert.ok(Math.abs(w.reduce((s, v) => s + v, 0) - 1) < 1e-4, "attention row sums to 1");
  }
}

// Reusing a cached prefix must give the same result as a fresh pass.
const ids = cases[cases.length - 1].ids;
const edited = ids.map((v, i) => (i >= ids.length / 2 ? (v + 1) % model.V : v));
model.setContext(ids);
model.setContext(edited);
const cached = Float32Array.from(model.logits(ids.length - 1));
model.setContext([]);
model.setContext(edited);
assert.equal(diff(cached, model.logits(ids.length - 1)), 0);

const p = softmax([1, 2, 3], 0.5);
assert.ok(Math.abs(p.reduce((s, v) => s + v, 0) - 1) < 1e-9);
assert.ok(p[2] > softmax([1, 2, 3], 2)[2]);

console.log(`max abs diff: logits ${maxLogit.toExponential(2)}, attention ${maxAtt.toExponential(2)} (tolerance ${tol})`);
assert.ok(maxLogit < tol, "logits differ from PyTorch");
assert.ok(maxAtt < tol, "attention differs from PyTorch");
