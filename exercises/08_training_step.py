# EXERCISE 8 — A Single Training Step
#
# Training a neural network is a loop of the same five operations, over and
# over, on different batches of data:
#
#   1. Zero out gradients left over from the previous step
#   2. Run the forward pass to get predictions (here: log-probabilities)
#   3. Compute the loss between predictions and targets
#   4. Backpropagate: loss.backward() computes d(loss)/d(parameter) for
#      every learnable parameter in the model
#   5. optimizer.step() nudges every parameter in the direction that
#      reduces the loss, scaled by the learning rate
#
# Implement train_step(model, optimizer, loss_fn, token_ids, targets), which
# performs exactly one such update and returns the scalar loss for that step
# as a plain Python float.
#
#   token_ids: LongTensor [seq_len]   -- input token indices
#   targets:   LongTensor [seq_len]   -- gold class label per position
#   loss_fn:   e.g. nn.NLLLoss() — expects (log_probs [seq_len, num_classes], targets [seq_len])
#
# Tip: model(token_ids) returns (log_probs, attn_maps) — you only need
# log_probs here. And `loss` (the tensor returned by loss_fn) has a
# `.item()` method that pulls out a plain Python float.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim


def train_step(
    model: nn.Module,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    token_ids: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    raise NotImplementedError(
        "zero_grad -> forward -> compute loss -> backward -> step -> return loss.item()"
    )


# ─── Tests ────────────────────────────────────────────────────────────────────
# Do not edit below this line.
#
# These tests use a tiny linear stand-in model (not a full Transformer —
# that would make the tests slow and seed-sensitive) so we can check the
# *training mechanics* in isolation: do gradients flow, do parameters change,
# does the loss actually go down?

import math
import unittest


class TinyModel(nn.Module):
    """Minimal stand-in with the same forward signature as TinyTransformer:
    forward(token_ids) -> (log_probs, attn_maps)."""
    def __init__(self, vocab_size, num_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, num_classes)

    def forward(self, token_ids):
        return F.log_softmax(self.emb(token_ids), dim=-1), []


class TestTrainStep(unittest.TestCase):
    def _build(self, seed=0, lr=0.5):
        torch.manual_seed(seed)
        model = TinyModel(vocab_size=6, num_classes=3)
        optimizer = optim.SGD(model.parameters(), lr=lr)
        loss_fn = nn.NLLLoss()
        return model, optimizer, loss_fn

    def test_returns_a_python_float(self):
        model, optimizer, loss_fn = self._build(seed=0)
        tokens = torch.tensor([0, 1, 2, 3])
        targets = torch.tensor([1, 1, 0, 2])
        loss = train_step(model, optimizer, loss_fn, tokens, targets)
        self.assertIsInstance(loss, float, "return loss.item() — a plain Python float, not a tensor")

    def test_parameters_change(self):
        model, optimizer, loss_fn = self._build(seed=1)
        tokens = torch.tensor([0, 1, 2, 3, 4])
        targets = torch.tensor([2, 0, 1, 1, 2])
        before = model.emb.weight.detach().clone()
        train_step(model, optimizer, loss_fn, tokens, targets)
        after = model.emb.weight.detach()
        self.assertFalse(torch.allclose(before, after),
                         "model parameters did not change after one step — "
                         "is optimizer.step() being called after loss.backward()?")

    def test_loss_stays_finite(self):
        # Forgetting optimizer.zero_grad() makes gradients accumulate across
        # steps. With a fixed-size update applied repeatedly to a growing
        # gradient, this tiny model's loss reliably blows up to inf/nan well
        # before 60 steps — a good, observable symptom of the missing call.
        model, optimizer, loss_fn = self._build(seed=4, lr=0.3)
        tokens = torch.tensor([0, 1, 2, 3])
        targets = torch.tensor([0, 1, 2, 0])
        for step in range(60):
            loss = train_step(model, optimizer, loss_fn, tokens, targets)
            self.assertTrue(math.isfinite(loss),
                            f"loss became inf/nan at step {step} — gradients may be accumulating "
                            f"unchecked (did you forget optimizer.zero_grad()?)")

    def test_loss_decreases_over_many_steps(self):
        model, optimizer, loss_fn = self._build(seed=3)
        tokens = torch.tensor([0, 1, 2, 3, 4, 5])
        targets = torch.tensor([0, 1, 2, 0, 1, 2])

        first_loss = train_step(model, optimizer, loss_fn, tokens, targets)
        last_loss = first_loss
        for _ in range(50):
            last_loss = train_step(model, optimizer, loss_fn, tokens, targets)

        self.assertLess(last_loss, first_loss * 0.5,
                        f"loss should drop substantially after 50 steps on a fixed example "
                        f"(went from {first_loss:.4f} to {last_loss:.4f}) — "
                        f"check that zero_grad/forward/loss/backward/step are all present, in order")


if __name__ == "__main__":
    unittest.main()
