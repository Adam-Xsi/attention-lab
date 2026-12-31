// Inference engine boundary.
//
// The UI (app.js) only talks to the object returned by loadEngine(), so the
// JavaScript GPT below can later be swapped for another implementation, for
// example a C++ build compiled to WebAssembly (tiny-gpt.cpp), without touching
// the interface code.
//
// Engine contract (all synchronous after loading):
//   manifest                  parsed model/manifest.json (config, params, heads, ...)
//   V, T, L, H                vocabulary size, context length, layers, heads
//   vocab                     string of V characters, index = token id
//   index                     Map from character to token id
//   ids                       token ids currently held in the cache
//   encode(text) -> ids       characters the model knows, as token ids
//   decode(ids) -> text
//   setContext(ids) -> steps  make the cache hold exactly these ids, reusing a shared prefix;
//                             returns how many positions were computed
//   logits(t) -> array        next-character logits after position t
//   attention(layer, head, t) attention weights from position t to positions 0..t
//
// softmax() and sample() are plain maths on logits and stay in JavaScript.

import { GPT, softmax, sample } from "./gpt.js";

export { softmax, sample };

async function load(url, kind) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(url + " returned " + res.status);
  return res[kind]();
}

export async function loadEngine(base = "model/") {
  const [manifest, buffer] = await Promise.all([
    load(base + "manifest.json", "json"),
    load(base + "weights.bin", "arrayBuffer"),
  ]);
  const engine = new GPT(manifest, buffer);
  engine.kind = "javascript";
  return engine;
}
