"""Regression tests for extract_letter — lambda-RLM's MCQ answer parser.

This parser scores the BASELINE arm only: sigma-fold's MCQ answer is the argmax of
a measured posterior and is never text-parsed. So every mis-parse here silently
costs lambda-RLM a question it answered correctly, and moves the headline
comparison in our favour. Treat a failure in this file as an unfair-evaluation
bug, not a parsing nit.

    python3 test_extract_letter.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import extract_letter  # noqa: E402

# (text, expected, why)
CASES = [
    # --- explicit statements of the answer -------------------------------------
    ("The answer is C", "C", "plain"),
    ("Answer: D", "D", "colon form"),
    ("The answer is (B).", "B", "parenthesised"),
    ("Answer: **A**", "A", "bold"),
    ("Based on the notes, the correct choice is B.", "B", "'choice is'"),
    ("The best option is D.", "D", "'option is'"),
    # --- an earlier bare letter must NOT win (the bug) --------------------------
    ("Options A and B are wrong; the answer is C.", "C", "distractor letters first"),
    ("A) 1990  B) 1991\nAnswer: D", "D", "option list echoed first"),
    ("The passage discusses A LOT of detail. Answer: B", "B", "'A' as an English word"),
    ("A, B, and C are plausible, but the answer is D", "D", "three distractors first"),
    # --- no explicit statement: fall back to the first bare letter --------------
    ("I think A.", "A", "bare letter, no marker"),
    ("**C**", "C", "bold only"),
    ("(C)", "C", "parens only"),
    ("B", "B", "letter alone"),
    # --- reasoning traces are stripped before parsing ---------------------------
    ("<think>maybe A</think>The answer is C", "C", "think block ignored"),
    # --- nothing to find --------------------------------------------------------
    ("", "", "empty"),
    ("I cannot determine this from the notes.", "", "refusal, no letter"),
]


def main():
    bad = []
    for text, want, why in CASES:
        got = extract_letter(text)
        if got != want:
            bad.append(f"  got {got!r} want {want!r}  [{why}]  from {text!r}")
    if bad:
        raise SystemExit("extract_letter regressions:\n" + "\n".join(bad))

    # The fallback must still find a letter by matching the option TEXT when no
    # letter is stated at all — this is the `choices` path.
    got = extract_letter("It was nineteen ninety.", {"A": "1990", "B": "1991",
                                                     "C": "nineteen ninety", "D": "x"})
    assert got == "C", f"choices-text fallback returned {got!r}"

    print(f"extract_letter OK: {len(CASES)} cases + choices-text fallback")


if __name__ == "__main__":
    main()
