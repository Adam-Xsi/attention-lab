"""Train the model and record the loss curve.

Usage: python -m attention_lab.train [--steps N] [--bf16]
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import ROOT, get_batch, load_corpus
from .model import GPT, GPTConfig


def lr_at(step, steps, lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast(enabled):
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def estimate_loss(model, data, args, batches=None):
    """Mean loss over a fixed set of windows, so points on the curve are comparable."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    total = 0.0
    batches = batches or args.eval_batches
    for _ in range(batches):
        x, y = get_batch(data, args.batch_size, args.context, gen)
        with autocast(args.bf16):
            total += model(x, y)[1].item()
    model.train()
    return total / batches


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=24)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--bf16", action="store_true", help="bfloat16 autocast on CPUs that support it")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    tok, train, val = load_corpus()
    cfg = GPTConfig(len(tok), args.context, args.n_layer, args.n_head, args.d_model, args.dropout)
    model = GPT(cfg)
    print(f"parameters: {model.num_params():,}  vocab: {len(tok)}")

    decay = [w for w in model.parameters() if w.dim() >= 2]
    no_decay = [w for w in model.parameters() if w.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.99),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    history, best, start = [], float("inf"), time.time()

    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps or step in (100, 250):
            tr, va = estimate_loss(model, train, args), estimate_loss(model, val, args)
            elapsed = time.time() - start
            history.append({"step": step, "train": round(tr, 4), "val": round(va, 4), "seconds": round(elapsed, 1)})
            print(f"step {step:5d}  train {tr:.4f}  val {va:.4f}  {elapsed:6.0f}s", flush=True)
            if va < best:
                best = va
                torch.save({"config": asdict(cfg), "state": model.state_dict(), "vocab": tok.chars,
                            "step": step, "val_loss": va}, args.out / "model.pt")
        if step == args.steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        x, y = get_batch(train, args.batch_size, args.context)
        with autocast(args.bf16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    settings = {k: v for k, v in vars(args).items() if k not in ("out", "results")}
    log = {"config": asdict(cfg), "params": model.num_params(), "settings": settings,
           "torch": torch.__version__, "threads": torch.get_num_threads(), "history": history}
    (args.results / "history.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
