"""Regression tests for the BrowseComp-Plus grader path.

The grader decides correct/incorrect for an entire benchmark arm, so a
malfunction here is indistinguishable from the system under test being wrong.

    python3 test_judge.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from browsecomp_plus_judge import (  # noqa: E402
    _GRADER_TEMPLATE_HASH, JudgeItem, JudgeSettings, parse_judge_response)


def main():
    # --- verdict parsing --------------------------------------------------------
    ok = parse_judge_response(
        "extracted_final_answer: Lee\nreasoning: matches\ncorrect: yes\nconfidence: 90")
    assert ok.correct and not ok.parse_error
    no = parse_judge_response("**correct:** no")
    assert not no.correct and not no.parse_error

    # "correct:" appears inside "incorrect:". Without \b, a grader writing
    # "the response is incorrect: no doubt" parsed as a CLEAN verdict of no, and
    # "incorrect: yes" would have parsed as a clean YES — an inverted verdict
    # reported as a successful parse.
    for text in ("The response is incorrect: no doubt about it", "**incorrect:** yes"):
        p = parse_judge_response(text)
        assert p.parse_error, f"{text!r} parsed as a verdict"

    # an unreadable verdict must be flagged, not silently returned as "wrong"
    assert parse_judge_response("I cannot grade this.").parse_error

    # --- cache key covers the grader prompt ------------------------------------
    # Editing browsecomp_plus_grader_prompt.txt must invalidate cached verdicts,
    # or the cache reports agreement with a grader that no longer exists.
    import browsecomp_plus_judge as J

    class _FakeCache(J.BrowseCompPlusJudge):
        def __init__(self, settings):
            self._settings = settings
            self._cache = {}
            self._pending = 0
            self._cache_path = Path("/dev/null")

    item = JudgeItem(question="q", response="r", correct_answer="a")
    j = _FakeCache(JudgeSettings())
    before = j._key(item)
    original = J._GRADER_TEMPLATE_HASH
    try:
        J._GRADER_TEMPLATE_HASH = "different-prompt"
        assert j._key(item) != before, "cache key ignores the grader prompt"
    finally:
        J._GRADER_TEMPLATE_HASH = original
    assert j._key(item) == before

    # sampling settings are part of the key too
    assert _FakeCache(JudgeSettings(temperature=0.0))._key(item) != before

    print(f"judge OK: verdict parsing, incorrect:/correct: boundary, "
          f"cache key (prompt {_GRADER_TEMPLATE_HASH})")


if __name__ == "__main__":
    main()
