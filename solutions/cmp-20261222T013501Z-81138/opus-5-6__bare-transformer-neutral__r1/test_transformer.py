"""Run with `python test_transformer.py` or pytest."""

import math

import torch

from transformer import Config, Transformer


def make(**kw):
    torch.manual_seed(0)
    return Transformer(Config(**{
        "vocab_size": 17, "max_len": 32, "d_model": 64, "n_layers": 2, "n_heads": 4, **kw,
    }))


def test_shape_and_initial_loss():
    model = make()
    x = torch.randint(17, (8, 21))
    assert model(x)[0].shape == (8, 21, 17)
    # An untrained model should be close to a uniform guess.
    assert abs(model.loss(x).item() - math.log(17)) < 0.3


def test_causal():
    """Changing a token must not affect any earlier position's output."""
    model = make().eval()
    a = torch.randint(17, (1, 20))
    b = a.clone()
    b[0, 10] = (b[0, 10] + 1) % 17
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-6)
    assert not torch.allclose(la[:, 10:], lb[:, 10:], atol=1e-4)


def test_cache_matches_full_forward():
    model = make().eval()
    x = torch.randint(17, (2, 20))
    full = model(x)[0]
    part, caches = model(x[:, :7])
    outs = [part]
    for chunk in (x[:, 7:12], *x[:, 12:].split(1, dim=1)):  # multi- and single-token
        out, caches = model(chunk, caches)
        outs.append(out)
    assert torch.allclose(full, torch.cat(outs, dim=1), atol=1e-5)


def test_generate_past_max_len():
    model = make()
    prompt = torch.randint(17, (2, 5))
    out = model.generate(prompt, 60, top_k=5)
    assert out.shape == (2, 65)
    assert torch.equal(out[:, :5], prompt)
    assert model.training  # mode restored
    assert model.generate(torch.randint(17, (1, 50)), 3).shape == (1, 53)


def test_learns_to_copy():
    """Repeat a random sequence: only solvable by attending back in context."""
    model = make(max_len=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(500):
        half = torch.randint(17, (64, 8))
        logits, _ = model(torch.cat((half, half), 1)[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits[:, 7:].flatten(0, 1), half.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    prompt = torch.randint(17, (100, 8))
    out = model.generate(prompt, 8, temperature=0)
    acc = (out[:, 8:] == prompt).float().mean().item()
    assert acc > 0.98, acc


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
