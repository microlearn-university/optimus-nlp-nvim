# EXERCISE 5 — Assembling a Transformer Encoder Layer
#
# Time to put the pieces together. A single Transformer encoder layer is:
#
#   1. self-attention                          context, attn = self_attn(x, mask)
#   2. residual connection around it             res1 = x + context
#   3. feedforward + residual connection         out  = res1 + ffn(res1)
#
# (Steps 2-3 are exactly the "residual + FFN" pattern from Exercise 4 — here
#  the same pattern wraps the attention sublayer too, and then the FFN
#  sublayer is applied on top of THAT result.)
#
# We give you a working SelfAttention module (your Exercise 3, assembled) —
# focus on wiring the two residual connections correctly, in the right order.
#
# Implement TransformerBlock.forward(x, mask=None), returning
# (output [seq_len, d_model], attn_weights [seq_len, seq_len]).

import torch
import torch.nn as nn
import torch.nn.functional as F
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
    """Provided — a working self-attention sublayer (your Exercise 3)."""
    def __init__(self, d_model: int, d_internal: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_internal)
        self.k_proj = nn.Linear(d_model, d_internal)
        self.v_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        Q, K, V = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        return attention(Q, K, V, mask=mask)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, d_internal: int) -> None:
        super().__init__()
        self.self_attn = SelfAttention(d_model, d_internal)
        self.ff1 = nn.Linear(d_model, d_internal)
        self.ff2 = nn.Linear(d_internal, d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param x: [seq_len, d_model]
        :return: (output [seq_len, d_model], attn_weights [seq_len, seq_len])

        Wire up:
          1. context, attn = self.self_attn(x, mask)
          2. res1   = x + context
          3. output = res1 + self.ff2(relu(self.ff1(res1)))
          4. return output, attn
        """
        raise NotImplementedError("wire up self-attention, two residual connections, and the feedforward sublayer")


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


class TestTransformerBlock(unittest.TestCase):
    def _build(self, d_model=8, d_internal=6, seed=0):
        torch.manual_seed(seed)
        return TransformerBlock(d_model, d_internal)

    def test_output_shapes(self):
        block = self._build()
        x = torch.randn(5, 8)
        out, attn = block(x)
        self.assertEqual(tuple(out.shape), (5, 8),
                         "output must be the same shape as the input — Transformer layers are shape-preserving")
        self.assertEqual(tuple(attn.shape), (5, 5))

    def test_matches_manual_computation(self):
        block = self._build(seed=21)
        x = torch.randn(6, 8)
        with torch.no_grad():
            out, attn = block(x)
            context, expected_attn = block.self_attn(x)
            res1 = x + context
            expected_out = res1 + block.ff2(F.relu(block.ff1(res1)))
        self.assertTrue(torch.allclose(attn, expected_attn, atol=1e-5))
        self.assertTrue(torch.allclose(out, expected_out, atol=1e-5),
                        "expected: res1 = x + attention_context; output = res1 + ffn(res1)")

    def test_mask_is_forwarded(self):
        block = self._build(seed=99)
        x = torch.randn(4, 8)
        mask = torch.triu(torch.ones(4, 4), diagonal=1).bool()
        _, attn = block(x, mask=mask)
        self.assertTrue(torch.allclose(attn[0, 1:], torch.zeros(3), atol=1e-6),
                        "the `mask` argument should be passed through to self-attention")

    def test_two_residuals_present(self):
        # Zero every FFN weight: its contribution becomes exactly zero, so
        # output should reduce to res1 = x + attention_context. If the second
        # residual is missing, you'd get zeros instead of res1.
        block = self._build(seed=2)
        with torch.no_grad():
            block.ff1.weight.zero_(); block.ff1.bias.zero_()
            block.ff2.weight.zero_(); block.ff2.bias.zero_()
        x = torch.randn(4, 8)
        with torch.no_grad():
            out, _ = block(x)
            context, _ = block.self_attn(x)
            res1 = x + context
        self.assertTrue(torch.allclose(out, res1, atol=1e-6),
                        "with a zeroed FFN, output should reduce to res1 = x + attention_context — "
                        "check your second residual connection")


if __name__ == "__main__":
    unittest.main()
