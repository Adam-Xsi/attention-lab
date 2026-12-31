# attention-lab

A character-level GPT written and trained from scratch, plus a web page that runs the trained model in the browser and shows its attention as you type.

![The demo: every head of the model, one head in detail, and next-character probabilities](results/demo.png)

The demo lives in [`docs/`](docs/). It is plain HTML, CSS and JavaScript with no framework, no build step and no server: about 1.6 MB of weights plus 35 KB of code.

This repository covers weeks 6 and 7 (transformers, building a small GPT) of my 12-week study plan in [learning-in-public](https://github.com/Adam-Xsi/learning-in-public).

## What the demo shows

- **All heads.** A 4 x 4 grid of live attention maps, one per layer and head. Select one to inspect it.
- **Attention map.** One row per character: how that character spreads attention over earlier characters. Hover, or use the arrow keys, to read a single weight. Click or press Enter to pin a row.
- **Focus.** The pinned character, with the text shaded by how much attention each earlier character receives.
- **Next character.** The 8 most likely next characters at the chosen temperature. Select one to append it.
- **Continue the text.** Sampling with temperature from 0.1 to 2, one character at a time or 200 at once.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU build of PyTorch is enough

python -m attention_lab.train            # ~10 minutes on an 8-core CPU, writes checkpoints/model.pt
python -m attention_lab.analyze          # baselines, head scores, figures and samples in results/
python -m attention_lab.export           # docs/model/weights.bin, manifest.json, tests/vectors.json

python -m http.server -d docs 8000       # then open http://localhost:8000
pytest                                   # 13 tests, the parity tests need Node.js 18+
```

The trained weights are already in `docs/model/`, so the demo runs right after cloning. To publish it, turn on GitHub Pages for the `main` branch and the `/docs` folder.

## Architecture

| | |
| --- | --- |
| Model | decoder-only transformer in the GPT-2 layout: pre-LayerNorm, causal multi-head self-attention, 4x MLP with GELU, tied input and output embeddings, no bias terms |
| Size | 4 layers, 4 heads, d_model 128 (32 per head), context 128 characters, vocabulary 75 characters |
| Parameters | 813,568 |
| Training | AdamW (lr 2e-3, betas 0.9 / 0.99, weight decay 0.1 on matrices), 150 warmup steps, cosine decay to lr / 10, batch 32 x 128 characters, 10,000 steps, no dropout, seed 1337 |
| Data | 2.0 M characters from four Sherlock Holmes books for training. A separate novel, *The Hound of the Baskervilles*, for validation (316 K characters). See [data/README.md](data/README.md) |
| Export | matrices as float16, LayerNorm gains as float32, one 1.63 MB binary plus a JSON manifest |
| Browser | [`docs/gpt.js`](docs/gpt.js) caches keys, values and attention for each position. Typing one character costs one forward step. A shared prefix is reused after edits |

```
attention_lab/
  prepare_data.py   download and clean the corpus
  model.py          GPT (explicit attention path for inspection, fused path for training)
  train.py          training loop, loss curve to results/history.json
  analyze.py        baselines, head scores, ablation, figures, samples
  export.py         float16 export and parity test vectors
docs/               the web demo (GitHub Pages)
tests/              pytest suite and tests/parity.mjs
results/            figures and measured numbers
```

## Results

All numbers come from the run committed here: PyTorch 2.16 on an 8-core Intel Xeon CPU, without a GPU.

**Loss.** Cross-entropy in nats per character. Validation uses the separate novel.

| | Validation loss |
| --- | --- |
| Uniform guess over 75 characters | 4.32 |
| Unigram (character frequencies) | 3.04 |
| Bigram (previous character only) | 2.36 |
| **This model, full validation set** | **1.214** (1.75 bits per character) |

Training took 569 seconds. Final train loss was 1.014 and validation loss 1.206 (estimated on 24 batches), so the model has started to fit the training books more closely than unseen text. Validation loss stopped improving after about step 8,000.

![Training and validation loss](results/loss.png)

**Samples** from the prompt "It was a cold night in London, and " at temperature 0.8 ([more](results/samples.txt)):

> It was a cold night in London, and I made a small considerable are orders to see that he was certainly placed in his chair. His clenched out were valued in his treasure.

At this size the model gets spelling, punctuation and dialogue format right. The text has no meaning.

**Browser.** Measured in headless Chrome 157 on the same machine:

| | |
| --- | --- |
| Weights download | 1.63 MB (1.51 MB gzipped) |
| JS logits vs PyTorch float32, max abs difference | 0.0033 (attention weights: 0.00035) |
| Inference per keystroke, median / max over 26 keystrokes | 1.2 / 1.7 ms |
| Full page update per keystroke (inference plus 17 heatmaps) | 4.2 / 11.3 ms |
| Full forward pass from scratch | about 1 ms per character |

When the text grows past 128 characters, the window moves forward 32 characters at a time. Each move costs one full pass of about 100 ms.

## Attention heads

I measured each head with the method from Olsson et al. (2022): show the model a sequence of 64 characters repeated twice, and check where heads look during the second copy ([`attention_lab/analyze.py`](attention_lab/analyze.py), [`results/heads.json`](results/heads.json)).

![Head scores](results/heads.png)

- **Previous-character head: layer 1, head 4.** It puts 59% of its attention on the character just before. It is marked in the demo.
- **No induction head.** An induction head attends to the character that followed the earlier copy of the current character. No head scores above 0.6% on that, while uniform attention would give 1.1%. The model also gets *worse* on the second copy of a passage (loss 1.27 on the first half, 1.38 on the repeat), so it does not copy from its context at all.
- **Two long-range heads: layer 4, heads 2 and 3.** On held-out text they look back 17.4 and 11.2 characters on average. Every other head looks back 2 to 6 characters.

A likely reason for the missing induction head is that training text rarely repeats within 128 characters, so copying from context does not pay off. Training on text with more repetition, or for longer, could test this. Until then, the demo marks only the head that passed a measurement.

## What I learned

- **A small model learns a lot from 2.0 M characters.** With 813,568 parameters the model reaches a validation loss of 1.214, well below the bigram baseline of 2.36. It spells words and follows punctuation and dialogue format, but the text has no meaning.
- **Attention maps need a measurement.** Looking at the maps alone, it is tempting to name what a head does. Scoring heads on repeated sequences showed one clear previous-character head, no induction head, and two heads that look further back than the rest.
- **The browser port needs a parity check.** Exporting weights as float16 and rewriting the forward pass in JavaScript is easy to get slightly wrong. Comparing logits with PyTorch on fixed inputs (max difference 0.0033) is what made the demo trustworthy.
- **Caching keys and values keeps typing fast.** Reusing the cached prefix after edits keeps a keystroke at about 1.2 ms median in the browser.

## Credits

Ideas and methods only. No code was copied.

- Andrej Karpathy: [nanoGPT](https://github.com/karpathy/nanoGPT), [minGPT](https://github.com/karpathy/minGPT) and the "Let's build GPT" lecture ([code](https://github.com/karpathy/ng-video-lecture)). Model layout, initialization, optimizer settings, and the 4 x 4 x 128 CPU configuration as a starting point.
- Cho et al., [Transformer Explainer](https://github.com/poloclub/transformer-explainer) (Georgia Tech Polo Club, CHI 2026). Live inference on the user's own text, with a temperature control over the next-token distribution.
- Brendan Bycroft, [LLM Visualization](https://bbycroft.net/llm). Showing a real forward pass of a model small enough to ship.
- Jesse Vig, [BertViz](https://github.com/jessevig/bertviz). An overview of every head, next to a detailed view of one.
- Olah and Carter, [Attention and Augmented Recurrent Neural Networks](https://distill.pub/2016/augmented-rnns/) (Distill, 2016). Attention as a visible weighting over positions.
- Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/) (2021), and Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/) (2022). Previous-token and induction heads, and the repeated-sequence test.
- Training text: Arthur Conan Doyle, via [Project Gutenberg](https://www.gutenberg.org). Public domain in the United States, and not covered by this repository's license.

## License

Code is MIT licensed, see [LICENSE](LICENSE). The texts in `data/` are public domain works, see [data/README.md](data/README.md).
