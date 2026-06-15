# EXERCISE 3 — A Self-Attention Layer
#
# Now wrap scaled dot-product attention in an nn.Module that owns its own
# learned projections. Given a sequence of vectors x, a self-attention layer:
#
#   1. Projects the input into queries, keys, and values using learned
#      linear maps (nn.Linear is exactly W @ x + b):
#         Q = q_proj(x)     K = k_proj(x)     V = v_proj(x)
#   2. Runs scaled dot-product attention over Q, K, V
#   3. Returns (context, attn_weights)
#
#   x:       [seq_len, d_model]
#   context: [seq_len, d_model]      <- same shape as input! This matters:
#                                        a later exercise adds context back
#                                        to x in a residual connection, and
#                                        residuals require matching shapes.
#   attn:    [seq_len, seq_len]
#
# We give you a working `attention` function below — use it. The point of
# this exercise is wiring up the projections, not re-deriving Exercise 1.

import torch
import torch.nn as nn
from typing import Optional, Tuple


def attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference scaled dot-product attention — provided, do not edit."""
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return attn @ V, attn


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, d_internal: int) -> None:
        """
        :param d_model: dimension of the input/output vectors
        :param d_internal: dimension of the queries and keys

        Create three projections:
          self.q_proj : nn.Linear(d_model -> d_internal)
          self.k_proj : nn.Linear(d_model -> d_internal)
          self.v_proj : nn.Linear(d_model -> d_model)      <- stays at d_model!
        """
        super().__init__()
        raise NotImplementedError("create self.q_proj, self.k_proj, self.v_proj, then delete this line")

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param x: [seq_len, d_model]
        :return: (context [seq_len, d_model], attn_weights [seq_len, seq_len])
        """
        raise NotImplementedError("project x into Q, K, V and call attention(Q, K, V, mask=mask)")


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


class TestSelfAttention(unittest.TestCase):
    def _build(self, d_model=8, d_internal=6, seed=0):
        torch.manual_seed(seed)
        return SelfAttention(d_model, d_internal)

    def test_projection_shapes(self):
        layer = self._build()
        self.assertEqual(tuple(layer.q_proj.weight.shape), (6, 8),
                         "q_proj should map d_model=8 -> d_internal=6 (nn.Linear stores weight as [out, in])")
        self.assertEqual(tuple(layer.k_proj.weight.shape), (6, 8),
                         "k_proj should map d_model=8 -> d_internal=6")
        self.assertEqual(tuple(layer.v_proj.weight.shape), (8, 8),
                         "v_proj should map d_model=8 -> d_model=8 (so the residual connection works later)")

    def test_output_shapes(self):
        layer = self._build()
        x = torch.randn(7, 8)
        context, attn = layer(x)
        self.assertEqual(tuple(context.shape), (7, 8))
        self.assertEqual(tuple(attn.shape), (7, 7))

    def test_matches_manual_computation(self):
        layer = self._build(d_model=8, d_internal=6, seed=42)
        x = torch.randn(5, 8)

        with torch.no_grad():
            context, attn = layer(x)
            Q, K, V = layer.q_proj(x), layer.k_proj(x), layer.v_proj(x)
            expected_context, expected_attn = attention(Q, K, V)

        self.assertTrue(torch.allclose(attn, expected_attn, atol=1e-5),
                        "attention weights should equal attention(q_proj(x), k_proj(x), v_proj(x))[1]")
        self.assertTrue(torch.allclose(context, expected_context, atol=1e-5),
                        "context should equal attention(q_proj(x), k_proj(x), v_proj(x))[0]")

    def test_respects_mask(self):
        layer = self._build(d_model=8, d_internal=6, seed=7)
        x = torch.randn(4, 8)
        mask = torch.triu(torch.ones(4, 4), diagonal=1).bool()
        _, attn = layer(x, mask=mask)
        self.assertTrue(torch.allclose(attn[0, 1:], torch.zeros(3), atol=1e-6),
                        "with a causal mask, position 0 should not attend to later positions — "
                        "is `mask` being forwarded into attention()?")


if __name__ == "__main__":
    unittest.main()
