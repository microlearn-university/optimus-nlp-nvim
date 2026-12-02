# optimus.nvim

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An interactive guide to building a Transformer from scratch — inside Neovim. Each exercise opens as a real `.py` file in your buffer. Save, and `python3` runs the exercise's own test suite — failures appear as inline diagnostics, results echo at the bottom. When every test passes, advance to the next exercise.

By the end, you will have hand-built scaled dot-product attention, causal masking, self-attention, residual connections, positional encodings, a full encoder stack, a training loop — and trained the result, end to end, on a real (if tiny) task.

No separate terminal. No context switching. Just PyTorch, in your editor.

## Features

- **9 progressive exercises** — from a single attention formula up to training and evaluating a complete Transformer encoder
- **Instant feedback** — `python3 <exercise>.py` runs your code's own `unittest` suite on every save; failures appear as native Neovim diagnostics on the exact line
- **Self-checking tests** — each test suite independently recomputes expected values from first principles, so passing means your code is *actually* correct, not just consistent with itself
- **Progressive hints** — `:OptimusHint` reveals hints one at a time, from conceptual nudges to (if you need it) the exact line of code
- **Persistent progress** — working copies and completion state saved to `~/.local/share/nvim/optimus-nvim/`; `:OptimusReset` restores any exercise to its original state
- **Zero-setup PyTorch** — no `torch`? optimus.nvim builds an isolated virtualenv and installs it for you, automatically, in the background, the first time you open an exercise — your system Python is never touched
- **Exercise picker** — `:Optimus` opens a `vim.ui.select` list of all exercises with completion markers
- **REPL** — `:OptimusRepl` drops you into an IPython shell (installed into the isolated venv on first use, falling back to plain `python -i` if unavailable) running against the exact same environment exercises are checked against, with the current exercise's imports, provided helpers, tests and your own code (when it parses) already loaded, so you can poke at things at any point of progress. Run a single test with `TestName.test_method()`, or `TestName.test_method(debug=True)` to print its local variables (tensor shapes, dtypes, small values) and keep them in `dbg` for inspection
- **Play with your model** — once the capstone passes, `:OptimusPlay` runs the model you trained on strings you type and shows its prediction for each character next to the right answer, with the attention map behind it. Letters outside the vocabulary or strings longer than the model's positional encoding fail with an explanation of why, instead of being blocked
- **Capstone with teeth** — the final exercise trains a real model and is graded against both overall accuracy *and* accuracy on the genuinely-hard cases, so a model that learned nothing can't sneak through

## Requirements

- Neovim 0.9+
- `python3` in `PATH` — that's it. If `torch` isn't already installed, optimus.nvim sets up an isolated virtualenv and installs it for you the first time you open an exercise (see below). No GPU required — everything here is small enough to train on a CPU in seconds.

## Installation

### lazy.nvim

```lua
{
  "microlearn-university/optimus-nvim",
  config = function()
    require('optimus').setup()
  end,
}
```

### Local path (lazy.nvim)

```lua
{
  dir = "~/path/to/optimus.nvim",
  config = function()
    require('optimus').setup()
  end,
}
```

### Manual

```lua
-- init.lua
vim.opt.runtimepath:append("~/path/to/optimus.nvim")
require('optimus').setup()
```

### Optional: chat with Optimus

Set `ANTHROPIC_API_KEY` in your environment (or pass `chat = { api_key = "..." }` to `setup()`) to enable `:OptimusChat` — a tutor that can see your current exercise and code.

## Commands

| Command            | Description                                           |
|--------------------|-------------------------------------------------------|
| `:Optimus`         | Open the exercise picker                              |
| `:OptimusNext`     | Advance to the next exercise                          |
| `:OptimusPrev`     | Go back one exercise                                  |
| `:OptimusHint`     | Reveal the next hint (call repeatedly for more)       |
| `:OptimusCheck`    | Check the current exercise manually                   |
| `:OptimusProgress` | Show a summary of completed exercises                 |
| `:OptimusReset`    | Reset the current exercise to its original state      |
| `:OptimusResetAll` | Reset every exercise and all progress                 |
| `:OptimusChat`     | Chat with Optimus about the current exercise (needs `ANTHROPIC_API_KEY`) |
| `:OptimusRepl`     | Open an IPython REPL with the current exercise and its tests preloaded |
| `:OptimusPlay`     | Try your trained capstone model on your own strings (after exercise 9 passes) |
| `:OptimusUpdate`   | Pull the latest version of the plugin via git         |

Exercises are checked automatically on every `:w`.

## Exercises

| #  | Title                                  | Concept                                    |
|----|----------------------------------------|--------------------------------------------|
| 1  | Scaled Dot-Product Attention           | `Q @ Kᵀ`, scaling, masking, softmax        |
| 2  | The Causal Mask                        | `torch.triu`, blocking future positions    |
| 3  | Self-Attention as a Module             | `nn.Linear` projections, `nn.Module`       |
| 4  | Position-wise Feedforward + Residual   | two-layer MLP, residual connections        |
| 5  | Assembling a Transformer Block         | wiring sublayers + residual streams        |
| 6  | Sinusoidal Positional Encoding         | `sin`/`cos` waves, broadcasting            |
| 7  | The Full Forward Pass                  | chaining layers, `log_softmax`             |
| 8  | A Single Training Step                 | `zero_grad` → forward → loss → `backward` → `step` |
| 9  | Capstone: Train a Letter-Counting Transformer | end-to-end training & evaluation on real data |

## How it works

### Environment setup (automatic)

The first time you open an exercise, optimus.nvim checks whether a Python with `torch` is available:

- If your system `python3` already has `torch`, it's used directly — nothing else happens.
- Otherwise, optimus.nvim creates an isolated virtualenv at `~/.local/share/nvim/optimus-nvim/venv` and installs `torch` into *that*, automatically, in the background, with progress notifications along the way. This happens once — typically a minute or two — and your system Python is never modified. Every exercise after that runs against the cached, ready environment instantly.

### Exercises

When you open an exercise, optimus.nvim copies it to `~/.local/share/nvim/optimus-nvim/exercises/` — the original is never modified. A floating window shows the exercise description and any hints you've unlocked.

On save, the plugin runs:

```
python3 <exercise>.py
```

which runs the exercise's own `unittest` suite. If a test fails, the final line of its traceback (e.g. `NotImplementedError: implement scaled_dot_product_attention`) echoes at the bottom and appears as an inline diagnostic on the relevant line. If every test passes, the exercise is complete.

Most exercises finish in well under a second. The capstone (#9) actually trains a small Transformer on real data — that one can take up to half a minute on a slow machine, which is normal.

Progress is written to `~/.local/share/nvim/optimus-nvim/progress.json`.

### Playing with the capstone model

`:OptimusPlay` trains your capstone model once, the same way the test does (same data, same seeds), and caches the weights in `~/.local/share/nvim/optimus-nvim/play/`. Later runs load the cache in under a second; editing exercise 9 retrains on the next `:OptimusPlay`. In the result window, `i` prompts for a new string, `r` plays a random one, and `q` closes it.

## Why this task?

The capstone is adapted from a real NLP homework assignment: given a string, label each character with how many times it appears elsewhere in the string, before or after it (capped at 2). It is small enough to train on a laptop CPU in a few seconds, yet it requires the model to actually attend over the other positions and compare letters — exactly what the self-attention you built in exercises 1–7 makes possible. The model uses no causal mask here: a character's label depends on letters after it too, so every position has to see the whole string. Passing it for real (not by memorizing the most common label) is good evidence that what you built actually works the way a Transformer is supposed to.

## License

[MIT](LICENSE)
