# EXERCISE 9 — Capstone: Train a Letter-Counting Transformer
#
# This is the task from the homework that inspired this plugin: given a
# string of lowercase letters (and spaces), label each character with how
# many times it appears *elsewhere* in the string (excluding this
# occurrence), capped at 2:
#
#   label_sequence("aab")  -> [1, 1, 0]     'a' appears once elsewhere, 'b' never
#   label_sequence("aaaa") -> [2, 2, 2, 2]  every 'a' has 3 others (capped at 2)
#
# We give you a complete, working TinyTransformer below — everything you
# built across Exercises 1, 3, 5, 6, and 7, assembled. Your job is to put it
# to work: label real data, train the model, and prove it learned the task.
#
# Implement TWO things:
#
#   1. label_sequence(s) -> list[int]
#      (the per-character labels described above)
#
#   2. train_letter_counter(train_strings, dev_strings, vocab_index)
#      which should:
#        a. label every string with label_sequence to build (input, target)
#           tensor pairs (use vocab_index.index_of(ch) to map characters to
#           vocabulary indices, and torch.LongTensor to build the tensors)
#        b. construct a TinyTransformer with the hyperparameters given below
#        c. train it for NUM_EPOCHS epochs with optim.Adam(model.parameters(),
#           lr=1e-3) and nn.NLLLoss, iterating over every training example
#           each epoch
#        d. evaluate per-character accuracy on the dev set (argmax the
#           model's log-probs at each position and compare to the gold label)
#        e. return (model, dev_accuracy) where dev_accuracy is a float in [0, 1]
#
# Hyperparameters to use — the test is tuned around these:
#   d_model=32, d_internal=24, num_classes=3, num_layers=1
#   optimizer: optim.Adam(model.parameters(), lr=1e-3)
#
# This takes a few seconds on a CPU — that's normal for a real (if tiny)
# training loop! Don't worry if :OptimusCheck takes a moment to report back.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from typing import List, Optional, Tuple


NUM_EPOCHS = 25


def label_sequence(s: str) -> List[int]:
    """
    Returns a list of ints, one per character in `s`: the number of times
    that character appears elsewhere in the string (i.e. excluding this very
    occurrence), capped at 2.

    label_sequence("aab")  -> [1, 1, 0]
    label_sequence("aba")  -> [1, 0, 1]
    label_sequence("aaaa") -> [2, 2, 2, 2]
    """
    raise NotImplementedError("for each position i, count occurrences of s[i] in s, minus itself, capped at 2")


def train_letter_counter(
    train_strings: List[str], dev_strings: List[str], vocab_index
) -> Tuple["TinyTransformer", float]:
    """
    :param train_strings: list of strings, all the same length
    :param dev_strings: list of strings, all the same length
    :param vocab_index: object with .index_of(char) -> int
    :return: (trained TinyTransformer, dev-set per-character accuracy as a float in [0, 1])
    """
    raise NotImplementedError(
        "label the data, build a TinyTransformer, train it with Adam + NLLLoss for "
        "NUM_EPOCHS epochs, evaluate per-character accuracy on dev_strings, "
        "and return (model, accuracy)"
    )


# ─── Provided: a complete, working TinyTransformer ───────────────────────────
# Everything below this line (until the test section) is given — it's exactly
# what you built across Exercises 1, 3, 5, 6, and 7, wired together.

def attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return attn @ V, attn


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(seq_len).unsqueeze(1).float()
    i = torch.arange(0, d_model, 2).float()
    angle = position / (10000 ** (i / d_model))
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


class TransformerBlock(nn.Module):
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
        x = self.emb(token_ids)
        x = x + self.pos_encoding[: x.shape[0]]
        attn_maps = []
        for layer in self.layers:
            x, attn = layer(x)
            attn_maps.append(attn)
        log_probs = F.log_softmax(self.output_layer(x), dim=-1)
        return log_probs, attn_maps


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.

import random
import time
import unittest


_ALPHABET = [chr(ord("a") + i) for i in range(12)]  # 'a'..'l'


class _Vocab:
    """Minimal stand-in for utils.Indexer: maps 'a'..'l' to 0..11.

    A small alphabet is used deliberately: with only 12 symbols, repeated
    characters show up often enough in a 10-character string that the
    "how many other copies of this letter are there?" labels are reasonably
    balanced across 0/1/2 — which is what makes it possible to tell whether
    a model actually learned to count, rather than just learning to always
    guess the most common label.
    """
    def __init__(self):
        self._index = {c: i for i, c in enumerate(_ALPHABET)}

    def index_of(self, c):
        return self._index[c]

    def __len__(self):
        return len(self._index)


def _make_strings(n, length, seed):
    rng = random.Random(seed)
    return ["".join(rng.choice(_ALPHABET) for _ in range(length)) for _ in range(n)]


class TestLabelSequence(unittest.TestCase):
    def test_examples_from_docstring(self):
        self.assertEqual(label_sequence("aab"), [1, 1, 0])
        self.assertEqual(label_sequence("aba"), [1, 0, 1])
        self.assertEqual(label_sequence("aaaa"), [2, 2, 2, 2])

    def test_caps_at_two(self):
        self.assertEqual(label_sequence("aaaaaa"), [2, 2, 2, 2, 2, 2])

    def test_distinct_chars_are_all_zero(self):
        self.assertEqual(label_sequence("abcde"), [0, 0, 0, 0, 0])

    def test_matches_brute_force_reference(self):
        rng = random.Random(0)
        alphabet = "abcde"
        for _ in range(20):
            s = "".join(rng.choice(alphabet) for _ in range(8))
            expected = [min(2, s.count(s[i]) - 1) for i in range(len(s))]
            self.assertEqual(label_sequence(s), expected, f"mismatch for input {s!r}")


class TestTrainLetterCounter(unittest.TestCase):
    def test_model_learns_the_task(self):
        torch.manual_seed(0)
        random.seed(0)

        vocab_index = _Vocab()
        seq_len = 10
        train_strings = _make_strings(300, seq_len, seed=1)
        dev_strings = _make_strings(60, seq_len, seed=2)

        start = time.time()
        model, accuracy = train_letter_counter(train_strings, dev_strings, vocab_index)
        elapsed = time.time() - start

        self.assertIsInstance(model, TinyTransformer,
                              "train_letter_counter should return the trained TinyTransformer instance")
        self.assertIsInstance(accuracy, float, "dev accuracy should be a plain Python float in [0, 1]")
        self.assertGreaterEqual(
            accuracy, 0.85,
            f"dev accuracy was only {accuracy:.3f} after {NUM_EPOCHS} epochs (expected >= 0.85). "
            f"Things to check: Adam optimizer with lr=1e-3? nn.NLLLoss with log_probs (not raw "
            f"logits)? is num_positions >= {seq_len}? are you actually iterating over every "
            f"example each epoch?"
        )
        self.assertLess(elapsed, 240,
                        f"training took {elapsed:.1f}s, which is too slow for this tiny setup — "
                        f"double-check you aren't rebuilding the model or relabeling the data "
                        f"inside the epoch loop")

        # The check above can be fooled: roughly half of the dev labels are 0
        # ("this letter appears nowhere else"), so a model that has learned
        # *nothing* and always predicts 0 would already score well on overall
        # accuracy. To confirm the model actually learned to COUNT — not just
        # to recognize the common case — we independently re-run it on the
        # positions where a repeat genuinely occurs (gold label != 0) and
        # check accuracy there too. A do-nothing model scores 0% on this;
        # yours shouldn't.
        model.eval()
        nonzero_correct, nonzero_total = 0, 0
        with torch.no_grad():
            for s in dev_strings:
                x = torch.LongTensor([vocab_index.index_of(c) for c in s])
                y = torch.LongTensor(label_sequence(s))
                preds = model(x)[0].argmax(dim=-1)
                is_repeat = y != 0
                nonzero_correct += (preds[is_repeat] == y[is_repeat]).sum().item()
                nonzero_total += int(is_repeat.sum().item())
        nonzero_accuracy = nonzero_correct / nonzero_total
        self.assertGreaterEqual(
            nonzero_accuracy, 0.6,
            f"on the positions where a letter genuinely DOES repeat elsewhere in the "
            f"string, the model was only right {nonzero_accuracy:.0%} of the time "
            f"(expected >= 60%) — even though its overall accuracy looked fine "
            f"({accuracy:.0%}). That pattern (decent overall, weak on the interesting "
            f"cases) usually means the model learned to predict 'no repeat' and little "
            f"else. Make sure you're really training for {NUM_EPOCHS} full epochs over "
            f"all {len(train_strings)} examples, with gradients flowing each step."
        )


if __name__ == "__main__":
    unittest.main()
