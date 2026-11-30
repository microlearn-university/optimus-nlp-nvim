"""Bootstrap for :OptimusRepl.

Loads the verification side of an exercise into the REPL namespace: imports,
provided helpers, test fixtures and test classes. Skips the parts the user
writes (any top-level def/class whose original source raises
NotImplementedError) and the `if __name__ == "__main__"` guard.

The baseline comes from the original exercise source, so the REPL starts
cleanly at any point of progress. If the user's working copy is given and
parses, it is then loaded on top, statement by statement, so their code is
available too; a statement that raises is reported and skipped.

Usage: python -i optimus_repl.py <original.py> [<working_copy.py>]
"""

import ast as _optimus_ast
import sys as _optimus_sys


def _optimus_is_main_guard(node):
    if not isinstance(node, _optimus_ast.If) or not isinstance(node.test, _optimus_ast.Compare):
        return False
    names = [node.test.left, *node.test.comparators]
    return any(isinstance(n, _optimus_ast.Name) and n.id == "__name__" for n in names)


def _optimus_is_stub(node):
    for child in _optimus_ast.walk(node):
        if isinstance(child, _optimus_ast.Raise) and child.exc is not None:
            exc = child.exc.func if isinstance(child.exc, _optimus_ast.Call) else child.exc
            if isinstance(exc, _optimus_ast.Name) and exc.id == "NotImplementedError":
                return True
    return False


def _optimus_load(path):
    with open(path) as f:
        tree = _optimus_ast.parse(f.read(), path)

    keep, skipped = [], []
    for node in tree.body:
        if _optimus_is_main_guard(node):
            continue
        if isinstance(node, (_optimus_ast.FunctionDef, _optimus_ast.AsyncFunctionDef, _optimus_ast.ClassDef)) and _optimus_is_stub(node):
            skipped.append(node.name)
            continue
        keep.append(node)

    module = _optimus_ast.Module(body=keep, type_ignores=[])
    exec(compile(module, path, "exec"), globals())
    return skipped


def _optimus_load_working(path):
    try:
        with open(path) as f:
            tree = _optimus_ast.parse(f.read(), path)
    except (OSError, SyntaxError) as e:
        print(f"[optimus] your code was not loaded: {type(e).__name__}: {e}")
        return False

    for node in tree.body:
        if _optimus_is_main_guard(node):
            continue
        module = _optimus_ast.Module(body=[node], type_ignores=[])
        try:
            exec(compile(module, path, "exec"), globals())
        except Exception as e:
            print(f"[optimus] line {node.lineno} of your file raised {type(e).__name__}: {e}")
    return True


def _optimus_install_test_runners(ns):
    """Make every test method in `ns` callable straight off its class:

        TestFoo.test_bar()            # run it
        TestFoo.test_bar(debug=True)  # run it, then print its local variables
                                      # and keep them in `dbg` (dbg.x, dbg.attn)

    unittest still calls them as ordinary bound methods. Everything this
    needs is captured in closures, since the bootstrap's own globals are
    deleted once loading finishes.
    """
    import functools
    import sys
    import types
    import unittest

    def describe(value):
        try:
            import torch
            if isinstance(value, torch.Tensor):
                s = f"Tensor{list(value.shape)} {str(value.dtype).replace('torch.', '')}"
                if value.numel() <= 12:
                    s += f" {value.detach().tolist()}"
                return s
            if isinstance(value, torch.nn.Module):
                n = sum(p.numel() for p in value.parameters())
                return f"{type(value).__name__} ({n} params)"
        except ImportError:
            pass
        r = repr(value)
        r = r.splitlines()[0] if r else r
        return r if len(r) <= 80 else r[:77] + "..."

    def report(label, outcome, captured):
        print(f"[optimus] {label}: {outcome}")
        names = [k for k in captured if k != "self"]
        if not names:
            print("  (no local variables)")
        width = max((len(k) for k in names), default=0)
        for k in names:
            print(f"  {k.ljust(width)} = {describe(captured[k])}")
        ns["dbg"] = types.SimpleNamespace(**{k: captured[k] for k in names})
        if names:
            print("  (kept in dbg, e.g. dbg." + names[0] + ")")

    def wrap(cls, name, fn):
        code = fn.__code__

        @functools.wraps(fn)
        def runner(*args, debug=False):
            self = args[0] if args and isinstance(args[0], cls) else cls(name)
            if not debug:
                return fn(self)

            captured = {}

            def profiler(frame, event, arg):
                if event == "return" and frame.f_code is code:
                    captured.update(frame.f_locals)

            label = f"{cls.__name__}.{name}"
            previous = sys.getprofile()
            sys.setprofile(profiler)
            try:
                fn(self)
            except BaseException as e:
                sys.setprofile(previous)
                msg = str(e).splitlines()[0] if str(e) else ""
                report(label, f"FAILED ({type(e).__name__}: {msg})", captured)
                raise
            sys.setprofile(previous)
            report(label, "passed", captured)

        runner._optimus_wrapped = True
        return runner

    for obj in list(ns.values()):
        if isinstance(obj, type) and issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
            for name, fn in list(vars(obj).items()):
                if name.startswith("test") and callable(fn) and not getattr(fn, "_optimus_wrapped", False):
                    setattr(obj, name, wrap(obj, name, fn))


if len(_optimus_sys.argv) > 1:
    _optimus_skipped = _optimus_load(_optimus_sys.argv[1])
    print(f"[optimus] loaded {_optimus_sys.argv[1].rsplit('/', 1)[-1]} (provided code + tests)")
    if len(_optimus_sys.argv) > 2 and _optimus_load_working(_optimus_sys.argv[2]):
        print(f"[optimus] loaded your code from {_optimus_sys.argv[2]}")
    elif _optimus_skipped:
        print(f"[optimus] not loaded (your code): {', '.join(_optimus_skipped)}")
    del _optimus_skipped
    _optimus_install_test_runners(globals())
    print("[optimus] run a test with TestName.test_method(); add debug=True to see its variables")

del _optimus_is_main_guard, _optimus_is_stub, _optimus_load, _optimus_load_working, _optimus_install_test_runners, _optimus_ast, _optimus_sys
