import json
import shutil
import subprocess

import pytest
import torch

from attention_lab.data import ROOT, CharTokenizer
from attention_lab.export import export_weights, make_vectors
from attention_lab.model import GPT, GPTConfig

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_parity(*args):
    r = subprocess.run([NODE, str(ROOT / "tests" / "parity.mjs"), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@needs_node
def test_js_matches_fresh_model(tmp_path):
    torch.manual_seed(0)
    tok = CharTokenizer("abcdefghij ")
    model = GPT(GPTConfig(vocab_size=len(tok), context=24, n_layer=2, n_head=2, d_model=32)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    rounded = export_weights(model, tok.chars, tmp_path)
    vectors = tmp_path / "vectors.json"
    vectors.write_text(json.dumps({"cases": make_vectors(rounded, tok, ["a", "abc cab", "abcdefghij " * 3])}))
    run_parity(tmp_path, vectors, 1e-3)


@needs_node
def test_js_matches_shipped_model():
    run_parity()


def test_bundle_size():
    size = sum(f.stat().st_size for f in (ROOT / "docs").rglob("*") if f.is_file())
    assert size < 3_000_000
