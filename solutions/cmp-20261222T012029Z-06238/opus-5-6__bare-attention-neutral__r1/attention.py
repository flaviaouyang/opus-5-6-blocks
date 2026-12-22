import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Self-attention by default; pass `context` for cross-attention.

    Args:
        dim: Input and output feature size. Must be divisible by `num_heads`.
        num_heads: Number of attention heads.
        context_dim: Feature size of `context`, if different from `dim`.
        dropout: Dropout on the attention weights (training only).
        bias: Whether the linear projections have a bias term.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        context_dim: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        context_dim = dim if context_dim is None else context_dim

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(context_dim, dim, bias=bias)
        self.v_proj = nn.Linear(context_dim, dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)

    def _split_heads(self, x: Tensor) -> Tensor:
        # (batch, seq, dim) -> (batch, heads, seq, head_dim)
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        mask: Tensor | None = None,
        causal: bool = False,
    ) -> Tensor:
        """
        Args:
            x: Queries, shape (batch, tgt_len, dim).
            context: Keys/values, shape (batch, src_len, context_dim). Defaults to `x`.
            mask: Boolean, True = may attend. Either a padding mask of shape
                (batch, src_len) or a full mask of shape (batch, tgt_len, src_len).
                Each query needs at least one position it may attend to.
            causal: If True, position i only attends to positions <= i.

        Returns:
            Tensor of shape (batch, tgt_len, dim).
        """
        if causal and context is not None:
            raise ValueError("causal=True is only supported for self-attention")
        context = x if context is None else context

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(context))
        v = self._split_heads(self.v_proj(context))

        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError(f"mask must be boolean, got {mask.dtype}")
            if mask.dim() == 2:
                mask = mask[:, None, None, :]
            elif mask.dim() == 3:
                mask = mask[:, None, :, :]
            else:
                raise ValueError(f"mask must be 2D or 3D, got {mask.dim()}D")
            if causal:
                # PyTorch rejects attn_mask together with is_causal, so merge them.
                n = x.size(1)
                mask = mask & torch.ones(n, n, dtype=torch.bool, device=x.device).tril()

        # softmax(q @ k^T / sqrt(head_dim)) @ v, using fused kernels when available.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal and mask is None,
        )

        # (batch, heads, seq, head_dim) -> (batch, seq, dim)
        return self.out_proj(out.transpose(1, 2).flatten(2))
