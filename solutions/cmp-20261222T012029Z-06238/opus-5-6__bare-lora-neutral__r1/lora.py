"""LoRA: Low-Rank Adaptation of a linear layer (https://arxiv.org/abs/2106.09685)."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """Wraps an ``nn.Linear``, freezing it and adding a trainable low-rank update.

        y = base(x) + (alpha / r) * B(A(dropout(x)))

    B starts at zero, so the wrapped layer initially behaves exactly like ``base``.

    Args:
        base: Pretrained layer to adapt. Its parameters are frozen in place.
        r: Rank of the update.
        alpha: Scaling numerator; the update is multiplied by ``alpha / r``.
        dropout: Dropout probability on the input to the LoRA branch only.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError(f"r must be positive, got {r}")

        self.base = base.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

        # new_empty matches the base layer's device and dtype.
        self.lora_A = nn.Parameter(base.weight.new_empty(r, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_empty(base.out_features, r))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        # Only one factor may be zero: if both were, neither would get a gradient.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return self.base(x) + self.scaling * update

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Return a new plain ``nn.Linear`` with the update baked into its weights.

        Use it for inference without the extra LoRA cost. This module is unchanged.
        """
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(self.base.weight + self.scaling * (self.lora_B @ self.lora_A))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}"
