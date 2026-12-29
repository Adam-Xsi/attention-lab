// Inference for the exported GPT. Works in the browser and in Node.
// Keys, values, attention rows and logits are cached per position, so
// appending a character costs one step instead of a full forward pass.

function halfTable() {
  const table = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    if (exp === 0) table[h] = sign * frac * 2 ** -24;
    else if (exp === 31) table[h] = frac ? NaN : sign * Infinity;
    else table[h] = sign * (1 + frac / 1024) * 2 ** (exp - 15);
  }
  return table;
}

function readTensor(buffer, spec, table) {
  const n = spec.shape.reduce((a, b) => a * b, 1);
  const view = new DataView(buffer, spec.offset);
  const out = new Float32Array(n);
  if (spec.dtype === "float16") {
    for (let i = 0; i < n; i++) out[i] = table[view.getUint16(i * 2, true)];
  } else if (spec.dtype === "float32") {
    for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
  } else {
    throw new Error("Unsupported dtype " + spec.dtype);
  }
  return out;
}

// out = W (rows x cols) * x
function matvec(out, W, x) {
  const cols = x.length;
  for (let r = 0, o = 0; r < out.length; r++, o += cols) {
    let a = 0, b = 0, c = 0, d = 0;
    for (let i = 0; i < cols; i += 4) {
      a += W[o + i] * x[i];
      b += W[o + i + 1] * x[i + 1];
      c += W[o + i + 2] * x[i + 2];
      d += W[o + i + 3] * x[i + 3];
    }
    out[r] = a + b + c + d;
  }
}

function layerNorm(out, x, gain) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(v / n + 1e-5);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * gain[i];
}

const GELU_C = Math.sqrt(2 / Math.PI);
const gelu = (x) => 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));

export function softmax(logits, temperature = 1) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const p = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < p.length; i++) sum += p[i] = Math.exp((logits[i] - max) / temperature);
  for (let i = 0; i < p.length; i++) p[i] /= sum;
  return p;
}

export function sample(probs, rand = Math.random) {
  let r = rand();
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

export class GPT {
  constructor(manifest, buffer) {
    if (manifest.format !== 1) throw new Error("Unsupported model format");
    if (buffer.byteLength !== manifest.bytes) throw new Error("Weights file has the wrong size");
    const c = manifest.config;
    if (c.d_model % 4) throw new Error("d_model must be a multiple of 4");
    this.manifest = manifest;
    this.V = c.vocab_size;
    this.T = c.context;
    this.L = c.n_layer;
    this.H = c.n_head;
    this.C = c.d_model;
    this.D = this.C / this.H;
    this.vocab = manifest.vocab;
    this.index = new Map([...this.vocab].map((ch, i) => [ch, i]));

    const table = halfTable();
    const w = (name) => readTensor(buffer, manifest.tensors[name], table);
    this.tok = w("tok_emb.weight");
    this.pos = w("pos_emb.weight");
    this.lnf = w("ln_f.weight");
    this.layers = [];
    for (let l = 0; l < this.L; l++) {
      const g = (n) => w("blocks." + l + "." + n + ".weight");
      this.layers.push({
        ln1: g("ln1"), qkv: g("attn.qkv"), proj: g("attn.proj"),
        ln2: g("ln2"), fc: g("mlp.fc"), fc2: g("mlp.proj"),
        k: new Float32Array(this.T * this.C),
        v: new Float32Array(this.T * this.C),
        att: new Float32Array(this.H * this.T * this.T),
      });
    }
    this.cache = new Float32Array(this.T * this.V);
    this.ids = [];
    const C = this.C;
    this.s = { x: new Float32Array(C), n: new Float32Array(C), qkv: new Float32Array(3 * C),
      y: new Float32Array(C), o: new Float32Array(C), h: new Float32Array(4 * C) };
  }

  encode(text) {
    return [...text].filter((ch) => this.index.has(ch)).map((ch) => this.index.get(ch));
  }

  decode(ids) {
    return ids.map((i) => this.vocab[i]).join("");
  }

  // Make the cache hold exactly these ids, reusing the shared prefix.
  setContext(ids) {
    if (ids.length > this.T) throw new Error("Sequence longer than the context window");
    let keep = 0;
    while (keep < ids.length && keep < this.ids.length && ids[keep] === this.ids[keep]) keep++;
    this.ids.length = keep;
    for (let t = keep; t < ids.length; t++) this.push(ids[t]);
    return ids.length - keep;
  }

  logits(t) {
    return this.cache.subarray(t * this.V, (t + 1) * this.V);
  }

  // Attention from position t to positions 0..t.
  attention(layer, head, t) {
    const o = (head * this.T + t) * this.T;
    return this.layers[layer].att.subarray(o, o + t + 1);
  }

  push(id) {
    const t = this.ids.length;
    if (t >= this.T) throw new Error("Context window is full");
    const { C, D, H, T } = this;
    const { x, n, qkv, y, o, h } = this.s;
    for (let i = 0; i < C; i++) x[i] = this.tok[id * C + i] + this.pos[t * C + i];
    const scale = 1 / Math.sqrt(D);

    for (const L of this.layers) {
      layerNorm(n, x, L.ln1);
      matvec(qkv, L.qkv, n);
      L.k.set(qkv.subarray(C, 2 * C), t * C);
      L.v.set(qkv.subarray(2 * C), t * C);
      y.fill(0);
      for (let hd = 0; hd < H; hd++) {
        const off = hd * D;
        const row = (hd * T + t) * T;
        let max = -Infinity;
        for (let j = 0; j <= t; j++) {
          let s = 0;
          for (let i = off; i < off + D; i++) s += qkv[i] * L.k[j * C + i];
          s *= scale;
          L.att[row + j] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let j = 0; j <= t; j++) sum += L.att[row + j] = Math.exp(L.att[row + j] - max);
        for (let j = 0; j <= t; j++) {
          const a = (L.att[row + j] /= sum);
          for (let i = off; i < off + D; i++) y[i] += a * L.v[j * C + i];
        }
      }
      matvec(o, L.proj, y);
      for (let i = 0; i < C; i++) x[i] += o[i];

      layerNorm(n, x, L.ln2);
      matvec(h, L.fc, n);
      for (let i = 0; i < h.length; i++) h[i] = gelu(h[i]);
      matvec(o, L.fc2, h);
      for (let i = 0; i < C; i++) x[i] += o[i];
    }
    layerNorm(n, x, this.lnf);
    matvec(this.logits(t), this.tok, n);
    this.ids.push(id);
    return this.logits(t);
  }
}
