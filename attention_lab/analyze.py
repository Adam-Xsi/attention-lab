"""Measure what each attention head does, compute baselines and draw figures.

Probes (each sequence is one half of length N repeated twice, N = context / 2):
- random: N characters drawn independently from the training unigram distribution.
- text: N characters of validation text.

Scores, averaged over query positions in the second half:
- previous: attention to position t-1.
- current: attention to position t.
- prefix: attention to position t-N+1, the character that followed the
  earlier occurrence of the current character (the induction pattern).

Usage: python -m attention_lab.analyze
"""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import ROOT, get_batch, load_corpus
from .export import load_checkpoint

RESULTS = ROOT / "results"
N_SEQ = 256
PREV_MIN = 0.5
PREFIX_MIN = 0.2


def repeated(half):
    return torch.cat([half, half], dim=1)


def probes(train, val, vocab, n):
    gen = torch.Generator().manual_seed(7)
    freq = torch.bincount(train, minlength=vocab).float()
    rand = torch.multinomial(freq / freq.sum(), N_SEQ * n, replacement=True, generator=gen).view(N_SEQ, n)
    text, _ = get_batch(val, N_SEQ, n, gen)
    return {"random": repeated(rand), "text": repeated(text)}


@torch.no_grad()
def score(model, seq):
    n = seq.size(1) // 2
    q = torch.arange(n, 2 * n)
    total = 0
    for chunk in seq.split(64):
        attn = model(chunk, return_attention=True)[2]
        s = torch.stack([attn[..., q, q - 1], attn[..., q, q], attn[..., q, q - n + 1]], -1)
        total = total + s.mean(3).sum(0)
    return (total / len(seq)).numpy()  # (L, H, 3)


@torch.no_grad()
def half_losses(model, seq):
    """Mean next-character loss in the first and second half."""
    n = seq.size(1) // 2
    out = []
    for chunk in seq.split(64):
        logits = model(chunk[:, :-1])[0]
        out.append(F.cross_entropy(logits.transpose(1, 2), chunk[:, 1:], reduction="none"))
    loss = torch.cat(out)
    return loss[:, : n - 1].mean().item(), loss[:, n:].mean().item()


@torch.no_grad()
def mean_distance(model, val):
    """Average number of characters each head looks back on validation text."""
    T = model.cfg.context
    x, _ = get_batch(val, N_SEQ, T, torch.Generator().manual_seed(11))
    pos = torch.arange(T)
    dist = (pos[:, None] - pos[None, :]).float()
    total = 0
    for chunk in x.split(64):
        attn = model(chunk, return_attention=True)[2][..., T // 2:, :]
        total = total + (attn * dist[T // 2:]).sum(-1).mean(-1).sum(0)
    return (total / N_SEQ).numpy()


def short_repeat(model, val, n=16):
    """Same prefix-matching check with a shorter repeated span."""
    x, _ = get_batch(val, N_SEQ, n, torch.Generator().manual_seed(5))
    seq = repeated(x)
    first, second = half_losses(model, seq)
    return {"half_length": n, "max_prefix": round(float(score(model, seq)[..., 2].max()), 4),
            "first_half": round(first, 4), "second_half": round(second, 4)}


def ngram_baselines(train, val, vocab):
    tr, va = train.numpy(), val.numpy()
    uni = np.bincount(tr, minlength=vocab) + 1.0
    uni /= uni.sum()
    bi = np.ones((vocab, vocab))
    np.add.at(bi, (tr[:-1], tr[1:]), 1)
    bi /= bi.sum(1, keepdims=True)
    return {"uniform": math.log(vocab), "unigram": float(-np.log(uni[va]).mean()),
            "bigram": float(-np.log(bi[va[:-1], va[1:]]).mean())}


@torch.no_grad()
def full_val_loss(model, val):
    """Loss over the whole validation set in non-overlapping windows."""
    T = model.cfg.context
    k = (len(val) - 1) // T
    x = val[: k * T].view(k, T)
    y = val[1 : k * T + 1].view(k, T)
    return sum(model(a, b)[1].item() * len(a) for a, b in zip(x.split(128), y.split(128))) / k


def pick(scores, ablation):
    """Choose at most one head per pattern, using fixed thresholds."""
    found = []
    prev = scores["random"][..., 0]
    l, h = np.unravel_index(prev.argmax(), prev.shape)
    if prev[l, h] >= PREV_MIN:
        found.append({"layer": int(l), "head": int(h), "kind": "previous", "label": "Previous character",
                      "score": round(float(prev[l, h]), 3),
                      "note": f"Puts {prev[l, h]:.0%} of its attention on the previous character in random sequences."})
    for name in ("random", "text"):
        pre = scores[name][..., 2]
        l, h = np.unravel_index(pre.argmax(), pre.shape)
        if pre[l, h] >= PREFIX_MIN:
            a = ablation[name]
            what = "random characters" if name == "random" else "held-out text"
            found.append({"layer": int(l), "head": int(h), "kind": "prefix", "probe": name,
                          "label": "Induction-like", "score": round(float(pre[l, h]), 3),
                          "note": (f"On repeated {what}, puts {pre[l, h]:.0%} of its attention on the character "
                                   f"that followed the earlier occurrence. Disabling it changes loss on the "
                                   f"repeat from {a['before']:.2f} to {a['after']:.2f}.")})
            break
    return found


def plot_loss(history, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in history]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    ax.plot(steps, [r["train"] for r in history], label="train", color="#2563eb", lw=2)
    ax.plot(steps, [r["val"] for r in history], label="validation", color="#d97706", lw=2)
    for name in ("unigram", "bigram"):
        ax.axhline(base[name], color="#888", ls="--", lw=1)
        ax.text(steps[-1], base[name] + 0.05, f"{name} baseline {base[name]:.2f}", ha="right", color="#555", fontsize=9)
    ax.set(xlabel="training step", ylabel="cross-entropy (nats per character)", title="Training and validation loss")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(RESULTS / "loss.png")
    plt.close(fig)


def plot_heads(scores):
    import matplotlib.pyplot as plt
    panels = [("Previous character\n(random)", scores["random"][..., 0]),
              ("Prefix matching\n(repeated random)", scores["random"][..., 2]),
              ("Prefix matching\n(repeated text)", scores["text"][..., 2])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), dpi=130)
    for ax, (title, m) in zip(axes, panels):
        ax.imshow(m, vmin=0, vmax=1, cmap="Blues")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else "#222", fontsize=9)
        ax.set_xticks(range(m.shape[1]), [f"H{j + 1}" for j in range(m.shape[1])])
        ax.set_yticks(range(m.shape[0]), [f"L{i + 1}" for i in range(m.shape[0])])
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "heads.png")
    plt.close(fig)


def main():
    model, tok, ckpt = load_checkpoint()
    _, train, val = load_corpus()
    n = model.cfg.context // 2
    data = probes(train, val, len(tok), n)
    scores = {k: score(model, v) for k, v in data.items()}

    ablation = {}
    for name, seq in data.items():
        pre = scores[name][..., 2]
        l, h = (int(i) for i in np.unravel_index(pre.argmax(), pre.shape))
        first, second = half_losses(model, seq)
        model.blocks[l].attn.ablate = (h,)
        _, after = half_losses(model, seq)
        model.blocks[l].attn.ablate = ()
        ablation[name] = {"layer": l, "head": h, "first_half": round(first, 4),
                          "before": round(second, 4), "after": round(after, 4)}

    chance = float(np.mean([1 / (t + 1) for t in range(n, 2 * n)]))
    dist = mean_distance(model, val)
    heads = [{"layer": l, "head": h, "mean_distance": round(float(dist[l, h]), 2), **{f"{k}_{m}": round(float(scores[k][l, h, i]), 4)
              for k in scores for i, m in enumerate(("previous", "current", "prefix"))}}
             for l in range(model.cfg.n_layer) for h in range(model.cfg.n_head)]
    report = {"sequences": N_SEQ, "half_length": n, "chance": round(chance, 4),
              "thresholds": {"previous": PREV_MIN, "prefix": PREFIX_MIN},
              "ablation": ablation, "short_repeat": short_repeat(model, val), "highlights": pick(scores, ablation), "heads": heads}
    report["method"] = (
        f"Each head was scored on {N_SEQ} sequences made of {n} characters repeated twice. "
        f"A previous-character head puts at least {PREV_MIN:.0%} of its attention one position back. "
        f"An induction-like head puts at least {PREFIX_MIN:.0%} on the character that followed the earlier "
        f"occurrence. Spreading attention evenly would give {chance:.1%}. Only the strongest head of each kind is marked."
    )
    if not any(f["kind"] == "prefix" for f in report["highlights"]):
        best = max(scores[k][..., 2].max() for k in scores)
        report["method"] += f" No induction-like head was found in this model; the highest score was {best:.1%}."
    (RESULTS / "heads.json").write_text(json.dumps(report, indent=1) + "\n")

    base = ngram_baselines(train, val, len(tok))
    metrics = {"baselines": {k: round(v, 4) for k, v in base.items()},
               "full_val_loss": round(full_val_loss(model, val), 4),
               "best_step": ckpt["step"], "train_chars": len(train), "val_chars": len(val)}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")

    history = json.loads((RESULTS / "history.json").read_text())["history"]
    plot_loss(history, base)
    plot_heads(scores)

    parts = []
    prompt = "It was a cold night in London, and "
    for temp in (0.5, 0.8, 1.2):
        ids = model.generate(torch.tensor([tok.encode(prompt)]), 500, temp, torch.Generator().manual_seed(42))
        parts.append(f"--- temperature {temp} ---\n{tok.decode(ids[0])}\n")
    (RESULTS / "samples.txt").write_text("\n".join(parts))
    print(json.dumps({"metrics": metrics, "ablation": ablation, "highlights": report["highlights"]}, indent=1))


if __name__ == "__main__":
    main()
