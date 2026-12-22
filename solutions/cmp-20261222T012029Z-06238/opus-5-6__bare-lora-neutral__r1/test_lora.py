import pytest
import torch
from torch import nn

from lora import LoRALinear


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_matches_base_at_init():
    base = nn.Linear(16, 32)
    x = torch.randn(4, 10, 16)
    expected = base(x)
    assert torch.equal(LoRALinear(base)(x), expected)


def test_training_updates_only_lora_params():
    layer = LoRALinear(nn.Linear(16, 32), r=4)
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}

    before = {n: p.detach().clone() for n, p in layer.named_parameters()}
    x, target = torch.randn(64, 16), torch.randn(64, 32)
    opt = torch.optim.Adam((p for p in layer.parameters() if p.requires_grad), lr=1e-2)
    losses = []
    for _ in range(50):
        loss = nn.functional.mse_loss(layer(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]
    changed = {n for n, p in layer.named_parameters() if not torch.equal(p, before[n])}
    assert changed == {"lora_A", "lora_B"}


@pytest.mark.parametrize("bias", [True, False])
def test_merge_matches_forward(bias):
    layer = LoRALinear(nn.Linear(16, 32, bias=bias, dtype=torch.float64), r=4, dropout=0.5)
    nn.init.normal_(layer.lora_B)
    layer.eval()
    x = torch.randn(4, 16, dtype=torch.float64)

    merged = layer.merge()
    assert type(merged) is nn.Linear
    torch.testing.assert_close(merged(x), layer(x))
    assert not torch.allclose(merged(x), layer.base(x))


def test_rejects_bad_rank():
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), r=0)
