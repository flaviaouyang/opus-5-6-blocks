import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Self-attention by default; pass `context` for cross-attention.

    Args:
        dim: Model width. Must be divisible by `num_heads`.
        num_heads: Number of attention heads.
        dropout: Dropout on the attention weights, active only in training.
        causal: If True, position i attends only to positions <= i.
        bias: Whether the linear projections have a bias term.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        causal: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.causal = causal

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
            mask: Boolean, True = may attend. Either a padding mask of shape
                (batch, src_len), or a 4D mask broadcastable to
                (batch, num_heads, tgt_len, src_len). 2D masks are always
                treated as padding masks, never as (tgt_len, src_len).

        Returns:
            Tensor of shape (batch, tgt_len, dim).
        """
        if self.causal and context is not None:
            raise ValueError("causal attention does not support a separate context")
        context = x if context is None else context

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(context))
        v = self._split_heads(self.v_proj(context))

        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError(f"mask must be boolean, got {mask.dtype}")
            if mask.dim() == 2:
                mask = mask[:, None, None, :]
            if self.causal:
                # SDPA doesn't accept attn_mask together with is_causal, so merge them.
                n = x.size(1)
                mask = mask & torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
            # A query with nothing to attend to (e.g. left padding + causal) would
            # softmax over all -inf and give NaN. Unmask those rows, zero them below.
            has_target = mask.any(dim=-1, keepdim=True)
            mask = mask | ~has_target

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal and mask is None,
        )
        if mask is not None:
            out = out.masked_fill(~has_target, 0.0)

        return self.out_proj(out.transpose(1, 2).flatten(2))

    def _split_heads(self, t: Tensor) -> Tensor:
        # (batch, len, dim) -> (batch, num_heads, len, head_dim)
        return t.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
