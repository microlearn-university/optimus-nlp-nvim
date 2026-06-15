# EXERCISE 4 — Residual Connections & the Feedforward Sublayer
#
# Every Transformer layer wraps each of its sublayers (attention, then
# feedforward) in a residual ("skip") connection: output = x + sublayer(x).
# This is what lets gradients flow cleanly through deep stacks of layers —
# each layer learns a *change* to apply to its input, rather than having to
# reproduce that input from scratch.
#
# The feedforward sublayer is a small 2-layer MLP applied independently to
# each position in the sequence:
#
#     FFN(x) = W2 @ relu(W1 @ x + b1) + b2
#
# Implement add_and_feedforward(x, ff1, ff2): apply the feedforward sublayer
# wrapped in a residual connection —
#
#     output = x + ff2(relu(ff1(x)))
#
#   x:   [seq_len, d_model]
#   ff1: nn.Linear(d_model -> d_internal)
#   ff2: nn.Linear(d_internal -> d_model)
#   output: [seq_len, d_model]   <- same shape as x! Residual connections
#                                   require the sublayer's output to match
#                                   its input's shape.

import torch
import torch.nn as nn
import torch.nn.functional as F


def add_and_feedforward(x: torch.Tensor, ff1: nn.Linear, ff2: nn.Linear) -> torch.Tensor:
    raise NotImplementedError("implement output = x + ff2(relu(ff1(x)))")


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


class TestAddAndFeedforward(unittest.TestCase):
    def _build(self, d_model=8, d_internal=5, seed=0):
        torch.manual_seed(seed)
        ff1 = nn.Linear(d_model, d_internal)
        ff2 = nn.Linear(d_internal, d_model)
        return ff1, ff2

    def test_shape_preserved(self):
        ff1, ff2 = self._build()
        x = torch.randn(6, 8)
        out = add_and_feedforward(x, ff1, ff2)
        self.assertEqual(tuple(out.shape), (6, 8),
                         "output must have the same shape as the input for the residual to work")

    def test_matches_manual_computation(self):
        ff1, ff2 = self._build(seed=11)
        x = torch.randn(4, 8)
        with torch.no_grad():
            out = add_and_feedforward(x, ff1, ff2)
            expected = x + ff2(F.relu(ff1(x)))
        self.assertTrue(torch.allclose(out, expected, atol=1e-5),
                        "expected x + ff2(relu(ff1(x))) — check the order of operations and the residual add")

    def test_is_not_identity(self):
        ff1, ff2 = self._build(seed=3)
        x = torch.randn(4, 8)
        with torch.no_grad():
            out = add_and_feedforward(x, ff1, ff2)
        self.assertFalse(torch.allclose(out, x),
                         "the feedforward sublayer should actually transform x, not just pass it through unchanged")

    def test_residual_present(self):
        # Zero out the FFN entirely. Its contribution becomes exactly zero,
        # so x + ff2(relu(ff1(x))) should reduce to just x. If you forgot the
        # residual, you'd get all zeros instead.
        ff1, ff2 = self._build(seed=5)
        with torch.no_grad():
            ff1.weight.zero_(); ff1.bias.zero_()
            ff2.weight.zero_(); ff2.bias.zero_()
        x = torch.randn(4, 8)
        with torch.no_grad():
            out = add_and_feedforward(x, ff1, ff2)
        self.assertTrue(torch.allclose(out, x, atol=1e-6),
                        "with a zeroed-out FFN, x + ff2(relu(ff1(x))) should reduce to just x — "
                        "did you forget the `x +` part of the residual connection?")


if __name__ == "__main__":
    unittest.main()
