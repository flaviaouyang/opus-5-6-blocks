"""Multi-head attention."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Self-attention by default; pass `context` for cross-attention.

    Args:
        dim: Model dimension of the input and output.
        num_heads: Number of attention heads. Must divide `dim`.
        causal: If True, position i can only attend to positions <= i.
        dropout: Dropout probability on the attention weights (training only).
        bias: Whether the linear projections have bias terms.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        causal: bool = False,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal
        self.dropout = dropout

        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x: Queries, shape (batch, tgt_len, dim).
            context: Keys/values, shape (batch, src_len, dim). Defaults to `x`.
            mask: Boolean mask, True = may attend. Either a padding mask of
                shape (batch, src_len), or any 4-D shape broadcastable to
                (batch, num_heads, tgt_len, src_len). Every query needs at
                least one position it may attend to.

        Returns:
            Tensor of shape (batch, tgt_len, dim).
        """
        if context is None:
            context = x
        elif self.causal:
            raise ValueError("causal attention cannot be combined with a separate context")

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(context))
        v = self._split_heads(self.v_proj(context))

        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError(f"mask must be boolean, got {mask.dtype}")
            if mask.dim() == 2:
                mask = mask[:, None, None, :]
            elif mask.dim() != 4:
                raise ValueError(f"mask must be 2-D or 4-D, got shape {tuple(mask.shape)}")
            if self.causal:
                # SDPA doesn't accept attn_mask and is_causal together, so merge them.
                n = x.size(1)
                mask = mask & torch.ones(n, n, dtype=torch.bool, device=x.device).tril()

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal and mask is None,
        )
        # (batch, heads, tgt_len, head_dim) -> (batch, tgt_len, dim)
        return self.out_proj(out.transpose(1, 2).flatten(2))

    def _split_heads(self, t: Tensor) -> Tensor:
        # (batch, len, dim) -> (batch, heads, len, head_dim)
        return t.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
