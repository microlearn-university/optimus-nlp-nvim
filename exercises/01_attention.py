# EXERCISE 1 — Scaled Dot-Product Attention
#
# This is the operation at the heart of every Transformer. Given queries Q,
# keys K, and values V, compute:
#
#     Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
#
#   Q: [seq_len_q, d_k]   K: [seq_len_k, d_k]   V: [seq_len_k, d_v]
#
# Implement scaled_dot_product_attention(Q, K, V, mask=None), returning a
# tuple (output, attn_weights):
#
#   output:       [seq_len_q, d_v]         -- the attended values
#   attn_weights: [seq_len_q, seq_len_k]   -- softmax weights (each row sums to 1)
#
# `mask` (optional): a boolean tensor [seq_len_q, seq_len_k] where True means
# "block this position" — those entries should end up with ~0 attention
# weight. (Hint: set their score to -inf *before* the softmax — softmax of
# -inf is 0, and the row will renormalize around the remaining entries.)

import torch
from typing import Optional, Tuple


def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("implement scaled_dot_product_attention")


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


class TestScaledDotProductAttention(unittest.TestCase):
    def test_matches_reference_unmasked(self):
        torch.manual_seed(0)
        Q = torch.randn(5, 8)
        K = torch.randn(6, 8)
        V = torch.randn(6, 4)

        out, attn = scaled_dot_product_attention(Q, K, V)

        scores = Q @ K.transpose(-2, -1) / (8 ** 0.5)
        expected_attn = torch.softmax(scores, dim=-1)
        expected_out = expected_attn @ V

        self.assertEqual(tuple(out.shape), (5, 4))
        self.assertEqual(tuple(attn.shape), (5, 6))
        self.assertTrue(torch.allclose(attn, expected_attn, atol=1e-5),
                        "attention weights do not match softmax(QK^T / sqrt(d_k))")
        self.assertTrue(torch.allclose(out, expected_out, atol=1e-5),
                        "output does not match attn_weights @ V")

    def test_weights_sum_to_one(self):
        torch.manual_seed(1)
        Q = torch.randn(4, 8)
        K = torch.randn(7, 8)
        V = torch.randn(7, 3)
        _, attn = scaled_dot_product_attention(Q, K, V)
        row_sums = attn.sum(dim=-1)
        self.assertTrue(torch.allclose(row_sums, torch.ones(4), atol=1e-5),
                        "each row of the attention matrix should sum to 1 (it's a softmax)")

    def test_mask_blocks_attention(self):
        torch.manual_seed(2)
        Q = torch.randn(3, 8)
        K = torch.randn(3, 8)
        V = torch.randn(3, 4)
        # Causal mask: position i cannot attend to position j > i
        mask = torch.triu(torch.ones(3, 3), diagonal=1).bool()

        _, attn = scaled_dot_product_attention(Q, K, V, mask=mask)

        self.assertTrue(torch.allclose(attn[0, 1:], torch.zeros(2), atol=1e-6),
                        "position 0 should not attend to future positions 1, 2")
        self.assertTrue(torch.allclose(attn[1, 2:], torch.zeros(1), atol=1e-6),
                        "position 1 should not attend to future position 2")
        self.assertGreater(attn[0, 0].item(), 0.99,
                           "position 0 can only attend to itself, so its weight should be ~1.0")


if __name__ == "__main__":
    unittest.main()
