"""Run with `python test_transformer.py` or `pytest`."""

import math

import torch
import torch.nn.functional as F

from transformer import Config, Transformer, apply_rotary, rotary_tables


def make_model(**kw):
    torch.manual_seed(0)
    cfg = dict(vocab_size=50, max_len=32, d_model=64, n_heads=4, n_layers=3, dropout=0.0)
    return Transformer(Config(**{**cfg, **kw})).eval()


def test_initial_loss_is_near_uniform():
    loss = make_model().loss(torch.randint(50, (8, 32))).item()
    assert abs(loss - math.log(50)) < 0.2, loss


def test_future_tokens_do_not_affect_the_past():
    model = make_model()
    a = torch.randint(50, (2, 20))
    b = a.clone()
    b[:, 10:] = (b[:, 10:] + 1) % 50
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)
    assert not torch.allclose(la[:, 10:], lb[:, 10:], atol=1e-3)


def test_kv_cache_matches_full_forward():
    model = make_model()
    tokens = torch.randint(50, (2, 20))
    full = model(tokens)[0]
    # Uneven chunks, so multi-token steps on top of a cache are covered too.
    caches, parts = None, []
    for chunk in tokens.split([7, 1, 5, 1, 6], dim=1):
        logits, caches = model(chunk, caches)
        parts.append(logits)
    assert torch.allclose(full, torch.cat(parts, dim=1), atol=1e-5)


def test_attention_matches_pytorch():
    attn = make_model().blocks[0].attn
    x = torch.randn(2, 12, 64)
    cos, sin = rotary_tables(16, 12)
    q, k, v = (t.view(2, 12, 4, 16).transpose(1, 2) for t in attn.qkv(x).chunk(3, dim=-1))
    q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.out(ref.transpose(1, 2).reshape(2, 12, 64))
    assert torch.allclose(attn(x, cos, sin)[0], ref, atol=1e-5)


def test_rotary_depends_only_on_relative_position():
    cos, sin = rotary_tables(16, 32)
    q, k = torch.randn(16), torch.randn(16)

    def score(i, j):
        return apply_rotary(q, cos[i], sin[i]) @ apply_rotary(k, cos[j], sin[j])

    assert torch.allclose(score(3, 1), score(25, 23), atol=1e-4)
    assert not torch.allclose(score(3, 1), score(3, 2), atol=1e-4)


def test_generate_runs_past_max_len():
    model = make_model()
    prompt = torch.randint(50, (2, 5))
    out = model.generate(prompt, 80, top_k=10)
    assert out.shape == (2, 85)
    assert torch.equal(out[:, :5], prompt)


def test_learns_to_copy():
    """Second half repeats the first, so solving it requires working attention."""
    model = make_model(vocab_size=16, n_layers=2).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(400):
        half = torch.randint(16, (64, 8))
        loss = model.loss(torch.cat((half, half), dim=1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    half = torch.randint(16, (100, 8))
    out = model.generate(half, 8, temperature=0)
    accuracy = (out[:, 8:] == half).float().mean().item()
    assert accuracy > 0.95, accuracy


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
