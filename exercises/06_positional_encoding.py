# EXERCISE 6 — Sinusoidal Positional Encoding
#
# Self-attention has no built-in notion of word order — shuffle the input
# positions and you'd get the same set of pairwise scores, just permuted.
# Positional encodings inject order information by adding a
# position-dependent vector to each token's embedding before it enters the
# first Transformer layer.
#
# The original "Attention Is All You Need" encoding uses sine and cosine
# waves of different frequencies:
#
#     PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
#     PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )
#
# where `pos` is the position (0, 1, 2, ...) and `i` indexes pairs of
# dimensions — dimensions 2i and 2i+1 share the same frequency, one taking
# the sine and the other the cosine of the resulting angle.
#
# Implement sinusoidal_positional_encoding(seq_len, d_model), returning a
# [seq_len, d_model] tensor where row `pos`, even column `2i` holds
# sin(pos / 10000^(2i/d_model)), and odd column `2i+1` holds the cosine of
# that SAME angle (same i, same frequency — just sin vs. cos).
#
# (d_model will always be even in the tests below, so every sine has a
# matching cosine right next to it.)

import torch


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    raise NotImplementedError("implement the sin/cos positional encoding formula")


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


def _reference_pe(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(seq_len).unsqueeze(1).float()
    i = torch.arange(0, d_model, 2).float()
    angle = position / (10000 ** (i / d_model))
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


class TestSinusoidalPositionalEncoding(unittest.TestCase):
    def test_shape(self):
        pe = sinusoidal_positional_encoding(10, 16)
        self.assertEqual(tuple(pe.shape), (10, 16))

    def test_matches_formula(self):
        for seq_len, d_model in [(5, 8), (12, 16), (1, 4)]:
            pe = sinusoidal_positional_encoding(seq_len, d_model)
            expected = _reference_pe(seq_len, d_model)
            self.assertTrue(torch.allclose(pe, expected, atol=1e-5),
                            f"mismatch for seq_len={seq_len}, d_model={d_model} — "
                            f"check the 10000^(2i/d_model) frequency term and the sin/cos interleaving")

    def test_position_zero_is_distinctive(self):
        # sin(0) == 0 and cos(0) == 1 at every frequency, so position 0 has a
        # very particular signature: every even dim is 0, every odd dim is 1.
        pe = sinusoidal_positional_encoding(3, 8)
        self.assertTrue(torch.allclose(pe[0, 0::2], torch.zeros(4), atol=1e-6),
                        "position 0's even-indexed dims should all be sin(0) == 0")
        self.assertTrue(torch.allclose(pe[0, 1::2], torch.ones(4), atol=1e-6),
                        "position 0's odd-indexed dims should all be cos(0) == 1")

    def test_each_position_is_unique(self):
        pe = sinusoidal_positional_encoding(20, 16)
        for i in range(20):
            for j in range(i + 1, 20):
                self.assertFalse(torch.allclose(pe[i], pe[j]),
                                 f"positions {i} and {j} produced identical encodings — "
                                 f"that would make the model unable to tell them apart")


if __name__ == "__main__":
    unittest.main()
