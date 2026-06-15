# EXERCISE 7 — Assembling the Full Model: the Forward Pass
#
# Now stack everything into a complete (tiny) Transformer encoder:
#
#   token ids
#     -> token embedding                 [seq_len, d_model]
#     -> + positional encoding           [seq_len, d_model]
#     -> N stacked TransformerBlocks     [seq_len, d_model]   (chained!)
#     -> output projection (Linear)      [seq_len, num_classes]
#     -> log_softmax                     [seq_len, num_classes]   (log-probabilities)
#
# We give you working embeddings, positional encoding, and TransformerBlocks
# (assembled from your earlier exercises) — your job is to chain them
# together correctly in TinyTransformer.forward, collecting each layer's
# attention map along the way (you'll want these later to visualize what the
# model learned — see plots/ in the original homework for what that looks
# like).
#
# Implement TinyTransformer.forward(token_ids), returning
# (log_probs [seq_len, num_classes], attn_maps), where attn_maps is a list
# with one [seq_len, seq_len] tensor per layer, in order.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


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


class TransformerBlock(nn.Module):
    """Provided — a working Transformer encoder layer (your Exercise 5)."""
    def __init__(self, d_model: int, d_internal: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_internal)
        self.k_proj = nn.Linear(d_model, d_internal)
        self.v_proj = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, d_internal)
        self.ff2 = nn.Linear(d_internal, d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        Q, K, V = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        context, attn = attention(Q, K, V, mask=mask)
        res1 = x + context
        out = res1 + self.ff2(F.relu(self.ff1(res1)))
        return out, attn


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """Provided — a working positional encoding (your Exercise 6)."""
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(seq_len).unsqueeze(1).float()
    i = torch.arange(0, d_model, 2).float()
    angle = position / (10000 ** (i / d_model))
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_positions: int,
        d_model: int,
        d_internal: int,
        num_classes: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.register_buffer("pos_encoding", sinusoidal_positional_encoding(num_positions, d_model))
        self.layers = nn.ModuleList([TransformerBlock(d_model, d_internal) for _ in range(num_layers)])
        self.output_layer = nn.Linear(d_model, num_classes)

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        :param token_ids: LongTensor [seq_len] of vocabulary indices
        :return: (log_probs [seq_len, num_classes],
                  attn_maps: list of [seq_len, seq_len], one per layer in order)

        Wire up:
          1. x = self.emb(token_ids)                               [seq_len, d_model]
          2. x = x + self.pos_encoding[:x.shape[0]]                add positional info
          3. feed x through each layer in self.layers IN SEQUENCE,
             collecting each layer's attention map — remember that each
             layer's OUTPUT becomes the next layer's INPUT
          4. log_probs = F.log_softmax(self.output_layer(x), dim=-1)
          5. return log_probs, attn_maps
        """
        raise NotImplementedError(
            "chain embedding -> positional encoding -> layers -> output projection -> log_softmax"
        )


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import unittest


class TestTinyTransformer(unittest.TestCase):
    def _build(self, seed=0, **kw):
        torch.manual_seed(seed)
        defaults = dict(vocab_size=10, num_positions=12, d_model=8, d_internal=6, num_classes=3, num_layers=2)
        defaults.update(kw)
        return TinyTransformer(**defaults)

    def test_output_shapes(self):
        model = self._build()
        tokens = torch.randint(0, 10, (7,))
        log_probs, attn_maps = model(tokens)
        self.assertEqual(tuple(log_probs.shape), (7, 3))
        self.assertEqual(len(attn_maps), 2, "should return one attention map per layer")
        for a in attn_maps:
            self.assertEqual(tuple(a.shape), (7, 7))

    def test_returns_log_probabilities(self):
        model = self._build(seed=3)
        tokens = torch.randint(0, 10, (5,))
        log_probs, _ = model(tokens)
        probs = log_probs.exp()
        row_sums = probs.sum(dim=-1)
        self.assertTrue(torch.allclose(row_sums, torch.ones(5), atol=1e-4),
                        "exp(log_probs) should sum to 1 across classes at each position — "
                        "did you apply log_softmax along the last dimension?")
        self.assertTrue((log_probs <= 0).all(), "log-probabilities must be <= 0")

    def test_layers_are_chained(self):
        # If layers are chained, layer 2 sees layer 1's *output* as input.
        model = self._build(seed=12)
        tokens = torch.randint(0, 10, (6,))
        with torch.no_grad():
            log_probs, attn_maps = model(tokens)

            x = model.emb(tokens) + model.pos_encoding[: tokens.shape[0]]
            expected_attns = []
            for layer in model.layers:
                x, a = layer(x)
                expected_attns.append(a)
            expected_log_probs = F.log_softmax(model.output_layer(x), dim=-1)

        self.assertTrue(torch.allclose(log_probs, expected_log_probs, atol=1e-5),
                        "final log-probs don't match a manual chain of layers — "
                        "make sure each layer's output feeds into the next layer's input")
        for got, exp in zip(attn_maps, expected_attns):
            self.assertTrue(torch.allclose(got, exp, atol=1e-5))

    def test_positions_get_distinct_representations(self):
        model = self._build(seed=44)
        # The exact same token repeated at every position. Without positional
        # encoding, self-attention is permutation-equivariant, so every
        # position would produce an *identical* output.
        tokens = torch.tensor([2, 2, 2, 2, 2])
        with torch.no_grad():
            log_probs, _ = model(tokens)
        self.assertFalse(torch.allclose(log_probs[0], log_probs[1]),
                         "identical tokens at different positions produced identical outputs — "
                         "is the positional encoding actually being added to the embeddings?")


if __name__ == "__main__":
    unittest.main()
