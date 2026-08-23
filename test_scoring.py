"""Regression tests for the scorers every reported number passes through.

    python3 test_scoring.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402
from analyze import score_answer, step_answer  # noqa: E402
from common import auroc, mcnemar, oolong_score  # noqa: E402


def tr(at, answer, shape="open", **kw):
    return {"task_shape": shape, "answer_type": at, "answer": answer, "id": "q1", **kw}


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def main():
    # --- substring / S-NIAH ----------------------------------------------------
    assert score_answer(tr("substring", ["cat", "dog"]), "the cat and dog") == 1.0
    assert score_answer(tr("substring", ["cat", "dog"]), "the cat") == 0.5
    # "" is a substring of everything: an empty gold used to award a free point
    assert raises(lambda: score_answer(tr("substring", [""]), "anything"), ValueError)
    assert raises(lambda: score_answer(tr("substring", ["cat", ""]), "nope"), ValueError)
    assert raises(lambda: score_answer(tr("substring", []), "anything"), ValueError)

    # --- numeric_exact: a JSON int gold must not score every answer 0 ----------
    assert score_answer(tr("numeric_exact", "42"), "the answer is 42") == 1.0
    assert score_answer(tr("numeric_exact", 42), "the answer is 42") == 1.0
    assert score_answer(tr("numeric_exact", 42), "the answer is 43") == 0.0
    assert score_answer(tr("numeric_exact", 42), "no digits") == 0.0

    # --- oolong: a gold parsing to nothing is a broken row, not a wrong answer --
    assert raises(lambda: oolong_score("x", "[]", "text"), ValueError)
    assert oolong_score("the answer is 5", "['5']", "numeric") == 1.0

    # --- prior correction reaches the ANSWER, not only the stopping rule -------
    raw = {"A": 0.4, "B": 0.6, "C": 0.0, "D": 0.0}
    base = {"A": 0.1, "B": 0.7, "C": 0.1, "D": 0.1}   # prior already favours B
    t = tr("", "A", shape="mcq", steps=[{"t": 1, "posterior": raw}],
           baseline_posterior=base)
    assert step_answer(t, 1, use_correction=False)[0] == "B", "raw argmax"
    # dividing out the prior flips it to A — so the two must differ, or the
    # "no prior correction" row is not an ablation at all
    assert step_answer(t, 1, use_correction=True)[0] == "A", "corrected argmax"

    # a missing baseline must fail loudly rather than quietly skip correction
    t2 = tr("", "A", shape="mcq", steps=[{"t": 1, "posterior": raw}])
    assert raises(lambda: step_answer(t2, 1, use_correction=True), ValueError)
    assert step_answer(t2, 1, use_correction=False)[0] == "B"

    # --- statistics sanity ------------------------------------------------------
    assert abs(auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert mcnemar([1, 1, 0], [1, 1, 0]) == 1.0          # no discordant pairs

    print("scoring OK: substring, numeric_exact, oolong, prior-correction ablation, stats")


if __name__ == "__main__":
    main()
