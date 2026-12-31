"""Export a checkpoint for the browser and write parity test vectors.

Matrices are stored as little-endian float16 and LayerNorm gains as
float32 in one binary file. manifest.json records offsets and shapes.

Usage: python -m attention_lab.export
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, CharTokenizer
from .model import GPT, GPTConfig

PROBES = ["H", "It was a cold night in London, and ", "It was a cold morning in March, and Holmes sat by the fire in Baker Street, reading the paper. " * 2]


def load_checkpoint(path=ROOT / "checkpoints" / "model.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    return model.eval(), CharTokenizer(ckpt["vocab"]), ckpt


def export_weights(model, vocab, out_dir, extra=None):
    """Write weights.bin and manifest.json. Returns a copy of the model holding the rounded weights."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob, tensors, rounded = bytearray(), {}, {}
    for name, t in model.state_dict().items():
        if name == "head.weight":  # tied to tok_emb.weight
            continue
        dtype = np.float16 if t.dim() == 2 else np.float32
        blob += b"\0" * (-len(blob) % 4)
        arr = t.numpy().astype(dtype)
        tensors[name] = {"offset": len(blob), "shape": list(t.shape), "dtype": np.dtype(dtype).name}
        blob += arr.astype(arr.dtype.newbyteorder("<")).tobytes()
        rounded[name] = torch.from_numpy(arr.astype(np.float32))
    rounded["head.weight"] = rounded["tok_emb.weight"]

    cfg = model.cfg
    manifest = {
        "format": 1,
        "config": {k: getattr(cfg, k) for k in ("vocab_size", "context", "n_layer", "n_head", "d_model")},
        "params": model.num_params(),
        "vocab": vocab,
        "bytes": len(blob),
        "tensors": tensors,
        **(extra or {}),
    }
    (out_dir / "weights.bin").write_bytes(bytes(blob))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    copy = GPT(cfg)
    copy.load_state_dict(rounded)
    return copy.eval()


@torch.no_grad()
def make_vectors(model, tok, probes=PROBES):
    """Reference outputs: logits at a few positions and some attention rows."""
    cases = []
    for text in probes:
        ids = tok.encode(text)[: model.cfg.context]
        logits, _, attn = model(torch.tensor([ids]), return_attention=True)
        T = len(ids)
        rows = sorted({0, T // 2, T - 1})
        cases.append({
            "text": tok.decode(ids),
            "ids": ids,
            "logits": {str(r): [round(v, 5) for v in logits[0, r].tolist()] for r in rows},
            "attention": [
                {"layer": l, "head": h, "row": T - 1, "weights": [round(v, 6) for v in attn[0, l, h, T - 1].tolist()]}
                for l in range(model.cfg.n_layer) for h in range(model.cfg.n_head)
            ],
        })
    return cases


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "model")
    p.add_argument("--vectors", type=Path, default=ROOT / "tests" / "vectors.json")
    args = p.parse_args(argv)

    model, tok, ckpt = load_checkpoint(args.checkpoint)
    extra = {"training": {"step": ckpt["step"], "val_loss": round(ckpt["val_loss"], 4)}}
    analysis = ROOT / "results" / "heads.json"
    if analysis.exists():
        report = json.loads(analysis.read_text())
        extra["heads"] = report["highlights"]
        extra["method"] = report["method"]
        extra["distances"] = [h["mean_distance"] for h in report["heads"]]
    rounded = export_weights(model, tok.chars, args.out, extra)

    # Vectors come from the original float32 model, so the test also covers rounding error.
    args.vectors.write_text(json.dumps({"cases": make_vectors(model, tok)}) + "\n")

    x = torch.tensor([tok.encode(PROBES[-1])[: model.cfg.context]])
    with torch.no_grad():
        diff = (model(x)[0] - rounded(x)[0]).abs().max().item()
    print(f"wrote {args.out} ({(args.out / 'weights.bin').stat().st_size:,} bytes)")
    print(f"max logit change from float16 rounding: {diff:.5f}")


if __name__ == "__main__":
    main()
