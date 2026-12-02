"""Model server for :OptimusPlay.

Loads the user's working copy of the capstone exercise, trains their model the
same way the test does (same seeds, same data), caches the weights, then
answers requests over stdin/stdout, one JSON object per line:

    -> {"text": "abcab"}
    <- {"type": "result", "chars": [...], "pred": [...], "gold": [...],
        "conf": [...], "attn": [[[...]]]}
    <- {"type": "error", "error": "KeyError: 'z'", "explain": "..."}

On startup it emits {"type": "status", ...} while training, then exactly one
{"type": "ready", ...} or {"type": "fatal", ...}.

The cache is keyed by a hash of the working copy, so editing the exercise
retrains on the next start and an unchanged file loads instantly.

Usage: python optimus_play.py <working_copy.py> <cache_dir>
"""

import hashlib
import importlib.util
import json
import os
import random
import sys
import traceback

# Everything the user's code prints (a training loop with print() in it, say)
# goes to stderr, so it can't corrupt the protocol on stdout.
_proto = sys.stdout
sys.stdout = sys.stderr


def send(obj):
    _proto.write(json.dumps(obj) + "\n")
    _proto.flush()


def load_module(path):
    spec = importlib.util.spec_from_file_location("optimus_capstone", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["optimus_capstone"] = mod
    spec.loader.exec_module(mod)
    return mod


def model_config(mod, model):
    return {
        "vocab_size": model.emb.num_embeddings,
        "num_positions": model.pos_encoding.shape[0],
        "d_model": model.emb.embedding_dim,
        "d_internal": model.layers[0].q_proj.out_features,
        "num_classes": model.output_layer.out_features,
        "num_layers": len(model.layers),
    }


def train(mod):
    """Train exactly as TestTrainLetterCounter does."""
    import torch

    torch.manual_seed(0)
    random.seed(0)
    vocab = mod._Vocab()
    train_strings = mod._make_strings(300, 10, seed=1)
    dev_strings = mod._make_strings(60, 10, seed=2)
    model, accuracy = mod.train_letter_counter(train_strings, dev_strings, vocab)
    return model, float(accuracy)


def load_or_train(mod, path, cache_dir):
    import torch

    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    cache = os.path.join(cache_dir, f"capstone-{digest}.pt")

    if os.path.exists(cache):
        try:
            saved = torch.load(cache)
            model = mod.TinyTransformer(**saved["config"])
            model.load_state_dict(saved["state_dict"])
            return model, saved["dev_accuracy"], True
        except Exception as e:
            print(f"[optimus] cached model unusable, retraining: {e}")

    send({"type": "status", "message": "training your capstone model (same data and seeds as the test)..."})
    model, accuracy = train(mod)

    os.makedirs(cache_dir, exist_ok=True)
    for name in os.listdir(cache_dir):
        if name.startswith("capstone-") and name.endswith(".pt"):
            os.remove(os.path.join(cache_dir, name))
    torch.save(
        {"config": model_config(mod, model), "state_dict": model.state_dict(), "dev_accuracy": accuracy},
        cache,
    )
    return model, accuracy, False


def explain(exc, text, mod, model):
    """A short account of *why* the model can't handle this input."""
    alphabet = "".join(getattr(mod, "_ALPHABET", []))
    n_pos = model.pos_encoding.shape[0]
    if isinstance(exc, KeyError):
        ch = exc.args[0] if exc.args else "?"
        return (
            f"{ch!r} has no vocabulary index. The model only knows {alphabet or 'its training alphabet'}: "
            f"nn.Embedding({model.emb.num_embeddings}, {model.emb.embedding_dim}) has one row per known "
            f"character, so there is no vector to look up for {ch!r}."
        )
    if len(text) > n_pos:
        return (
            f"pos_encoding has {n_pos} rows (num_positions={n_pos}), but this string has {len(text)} "
            f"characters. pos_encoding[:{len(text)}] is still only {n_pos} rows, so adding it to "
            f"{len(text)} embeddings fails. Position {n_pos + 1} has no encoding."
        )
    if not text:
        return "an empty string gives a [0, d_model] tensor: there are no positions to attend over."
    return None


def predict(mod, model, vocab, text):
    import torch

    if not text:
        raise ValueError("empty string")
    x = torch.LongTensor([vocab.index_of(c) for c in text])
    with torch.no_grad():
        log_probs, attn_maps = model(x)
    probs = log_probs.exp()
    pred = probs.argmax(dim=-1)
    return {
        "type": "result",
        "text": text,
        "chars": list(text),
        "pred": pred.tolist(),
        "gold": mod.label_sequence(text),
        "conf": probs.max(dim=-1).values.tolist(),
        "attn": [a.tolist() for a in attn_maps],
    }


def main():
    path, cache_dir = sys.argv[1], sys.argv[2]
    try:
        mod = load_module(path)
        model, accuracy, cached = load_or_train(mod, path, cache_dir)
        model.eval()
        vocab = mod._Vocab()
    except Exception as e:
        send({
            "type": "fatal",
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc().splitlines()[-6:],
        })
        return

    send({
        "type": "ready",
        "dev_accuracy": accuracy,
        "cached": cached,
        "num_positions": model.pos_encoding.shape[0],
        "alphabet": "".join(getattr(mod, "_ALPHABET", [])),
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            text = json.loads(line)["text"]
        except Exception as e:
            send({"type": "error", "error": f"bad request: {e}", "explain": None})
            continue
        try:
            send(predict(mod, model, vocab, text))
        except Exception as e:
            send({
                "type": "error",
                "text": text,
                "error": f"{type(e).__name__}: {e}".splitlines()[0],
                "explain": explain(e, text, mod, model),
            })


if __name__ == "__main__":
    main()
