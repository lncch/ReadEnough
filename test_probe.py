"""Strict-probe checks.

1. the 1e-9 floor and the uniform-0.25 fallback are unreachable in a live run
2. allow_floor=True reproduces the PRE-FIX function exactly, on every input class

(2) is not cosmetic. The token strip set was widened in the same commit that added
the floor guard, and the two interact: under the narrow strip a top-k entry
tokenized as "(A" is unmatched, so A is floored and the ARGMAX moves to another
letter. A replay of a pre-fix run needs both halves or it silently disagrees.

    python3 test_probe.py
"""
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LETTERS, ProbeInvalid, posterior_from_logprobs  # noqa: E402

# The commit that introduced the guard; its parent is the last pre-fix version.
PRE_FIX = "f1f128f^:common.py"


def resp(tokens, text=""):
    """Fake an OpenAI response. tokens=None means no logprobs at all."""
    content = None if tokens is None else [types.SimpleNamespace(
        top_logprobs=[types.SimpleNamespace(token=t, logprob=lp) for t, lp in tokens])]
    return types.SimpleNamespace(choices=[types.SimpleNamespace(
        logprobs=types.SimpleNamespace(content=content) if content else None,
        message=types.SimpleNamespace(content=text))])


FULL = [("A", -0.1), ("B", -2.0), ("C", -3.0), ("D", -4.0)]
CASES = {
    "plain-full":          (FULL, ""),
    "plain-missing-D":     (FULL[:3], "A"),
    "only-A":              (FULL[:1], "A"),
    "no-logprobs-text-A":  (None, "A"),
    "no-logprobs-text-(A)": (None, "(A)"),
    "no-logprobs-empty":   (None, ""),
    "wrapped-top-(A":      ([("(A", -0.1)] + FULL[1:], "(A)"),
    "wrapped-top-**A":     ([("**A", -0.1)] + FULL[1:], "**A**"),
    "wrapped-all":         ([("(A", -0.1), ("**B", -2.0), ("[C]", -3.0), ("D", -4.0)], "(A)"),
    "whitespace-token":    ([(" A", -0.1), ("B", -2.0), ("C", -3.0), ("D", -4.0)], "A"),
}


def load_pre_fix():
    """Exec the pre-fix function out of git, so the comparison is against the real
    old code and not a hand-copied approximation of it."""
    import ast
    import math
    src = subprocess.check_output(["git", "-C", str(HERE), "show", PRE_FIX], text=True)
    tree = ast.parse(src)
    fn = [n for n in tree.body
          if isinstance(n, ast.FunctionDef) and n.name == "posterior_from_logprobs"]
    assert len(fn) == 1, "pre-fix posterior_from_logprobs not found in git"
    ns = {"math": math, "LETTERS": LETTERS}
    exec(compile(ast.Module(body=fn, type_ignores=[]), "<pre-fix>", "exec"), ns)
    return ns["posterior_from_logprobs"]


def main():
    # --- 1. strict mode: no fabrication reachable -------------------------------
    p = posterior_from_logprobs(resp(FULL))
    assert abs(sum(p.values()) - 1.0) < 1e-9 and max(p, key=p.get) == "A", p

    for name, (tokens, text) in CASES.items():
        complete = tokens is not None and len(tokens) == 4
        try:
            got = posterior_from_logprobs(resp(tokens, text))
        except ProbeInvalid:
            assert not complete, f"{name}: raised on a complete top-k"
            continue
        assert complete, f"{name}: returned {got} instead of raising"
        assert abs(sum(got.values()) - 1.0) < 1e-9, f"{name}: {sum(got.values())}"
        # a strict result is never the fabricated uniform
        assert got != {l: 0.25 for l in LETTERS}, f"{name}: fabricated uniform"

    # --- 2. legacy replay is bit-for-bit the pre-fix function -------------------
    old = load_pre_fix()
    for name, (tokens, text) in CASES.items():
        a = old(resp(tokens, text))
        b = posterior_from_logprobs(resp(tokens, text), allow_floor=True)
        assert a == b, f"{name}: legacy replay diverged\n  pre-fix {a}\n  now     {b}"

    print(f"probe OK: floor unreachable strictly; legacy replay matches {PRE_FIX} "
          f"on {len(CASES)} cases")


if __name__ == "__main__":
    main()
