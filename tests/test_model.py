import math

import pytest
import torch

from attention_lab.data import CharTokenizer, get_batch
from attention_lab.model import GPT, GPTConfig


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=20, context=16, n_layer=2, n_head=4, d_model=32))
    # Larger weights make any leakage easy to detect.
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(10)
    return m.eval()


def tokens(batch=3, length=16):
    return torch.randint(20, (batch, length), generator=torch.Generator().manual_seed(1))


def test_shapes(model):
    logits, loss, attn = model(tokens(), tokens(), return_attention=True)
    assert logits.shape == (3, 16, 20)
    assert attn.shape == (3, 2, 4, 16, 16)
    assert loss.ndim == 0


def test_initial_loss_is_near_uniform():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=20, context=16, n_layer=1, n_head=2, d_model=32))
    _, loss = m(tokens(8), tokens(8).flip(0))
    assert abs(loss.item() - math.log(20)) < 0.1


def test_attention_rows_sum_to_one(model):
    attn = model(tokens(), return_attention=True)[2]
    assert torch.allclose(attn.sum(-1), torch.ones(3, 2, 4, 16), atol=1e-5)


def test_no_attention_to_future(model):
    attn = model(tokens(), return_attention=True)[2]
    assert attn.triu(1).abs().max() == 0


@pytest.mark.parametrize("explicit", [False, True])
def test_future_tokens_do_not_change_past_logits(model, explicit):
    a = tokens()
    b = a.clone()
    b[:, 10:] = (b[:, 10:] + 1) % 20
    la = model(a, return_attention=explicit)[0]
    lb = model(b, return_attention=explicit)[0]
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)
    assert not torch.allclose(la[:, 10:], lb[:, 10:])


def test_explicit_and_fused_attention_agree(model):
    x = tokens()
    assert torch.allclose(model(x)[0], model(x, return_attention=True)[0], atol=1e-4)


def test_generate_beyond_context(model):
    out = model.generate(tokens(1, 4), 20, temperature=0.8)
    assert out.shape == (1, 24)


def test_overfits_one_batch(model):
    x = tokens()
    y = x.roll(-1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = model(x, y)[1].item()
    for _ in range(60):
        loss = model(x, y)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first / 2


def test_tokenizer_and_batch():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("world")) == "world"
    x, y = get_batch(torch.arange(100), 4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
