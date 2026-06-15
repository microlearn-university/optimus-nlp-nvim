# EXERCISE 2 — Causal (Look-Ahead) Masks
#
# A causal mask prevents position i from attending to any position j > i —
# this is what makes a Transformer "autoregressive": at training and
# generation time, each position can only see itself and what came before it.
# (You used exactly this kind of mask in Exercise 1's masked test.)
#
# Implement build_causal_mask(seq_len), returning a boolean tensor of shape
# [seq_len, seq_len] where entry [i, j] is True if position i should be
# BLOCKED from attending to position j (i.e. j > i), and False otherwise:
#
#   build_causal_mask(4) ->
#       [[False,  True,  True,  True],
#        [False, False,  True,  True],
#        [False, False, False,  True],
#        [False, False, False, False]]
#
# This is exactly the mask you'd pass as `mask=` to
# scaled_dot_product_attention from Exercise 1.
#
# (Hint: torch.triu / torch.ones / torch.tril are your friends here — but try
# to derive the right combination yourself before reaching for the docs.)

import torch


def build_causal_mask(seq_len: int) -> torch.Tensor:
    raise NotImplementedError("implement build_causal_mask")


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


class TestBuildCausalMask(unittest.TestCase):
    def test_shape_and_dtype(self):
        mask = build_causal_mask(5)
        self.assertEqual(tuple(mask.shape), (5, 5))
        self.assertEqual(mask.dtype, torch.bool)

    def test_matches_expected_pattern(self):
        for n in (1, 2, 4, 7):
            mask = build_causal_mask(n)
            expected = torch.triu(torch.ones(n, n), diagonal=1).bool()
            self.assertTrue(torch.equal(mask, expected),
                            f"mask for seq_len={n} does not match the expected upper-triangular pattern")

    def test_diagonal_and_below_are_unmasked(self):
        mask = build_causal_mask(6)
        for i in range(6):
            for j in range(i + 1):
                self.assertFalse(mask[i, j].item(),
                                 f"position {i} should be able to attend to position {j} (j <= i)")

    def test_above_diagonal_is_masked(self):
        mask = build_causal_mask(6)
        for i in range(6):
            for j in range(i + 1, 6):
                self.assertTrue(mask[i, j].item(),
                                f"position {i} should NOT be able to attend to future position {j}")


if __name__ == "__main__":
    unittest.main()
