"""verify_constrained_decoding must catch a server that IGNORES the constraint.

This is the failure a completeness check cannot see: if the server accepts
`guided_choice` and silently does nothing, an unconstrained top-20 usually still
contains all of A/B/C/D, so posterior_from_logprobs finds nothing missing and
returns a plausible normalized posterior built from unconstrained scores. Codex
reproduced exactly that: {A:.597, B:.268, C:.099, D:.036}, indistinguishable from
a real measurement anywhere downstream.

    python3 test_constraint_preflight.py
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import ProbeInvalid, verify_constrained_decoding  # noqa: E402

common.time = types.SimpleNamespace(sleep=lambda _: None)  # no real backoff


def client(reply, *, accepts=True):
    """Fake server. accepts=False rejects the constraint key like vLLM >= 0.11."""
    def create(**kw):
        extra = kw["extra_body"]
        constrained = "guided_choice" in extra or "structured_outputs" in extra
        if constrained and not accepts:
            raise RuntimeError("unknown field")
        text = reply(extra) if callable(reply) else reply
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content=text), logprobs=None)])
    return types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))


def main():
    sent = common._CONSTRAINT_SENTINELS

    # 1. honest server: obeys the constraint -> passes
    assert verify_constrained_decoding(client(sent[0]), "m") is True

    # 2. server that ACCEPTS the key and ignores it -> must be caught.
    #    This is the case a completeness check passes.
    for ignored in ("Sure!", "A", "ZQXJ", "", "The allowed strings are ZQXJ_ALPHA."):
        try:
            verify_constrained_decoding(client(ignored), "m")
            raise AssertionError(f"ignored constraint not caught (reply {ignored!r})")
        except ProbeInvalid:
            pass

    # 3. vLLM >= 0.11 style: rejects guided_choice, honours structured_outputs.
    #    chat() must switch keys and the preflight must PASS, not kill the job.
    def only_structured(extra):
        if "guided_choice" in extra:
            raise RuntimeError("unknown field guided_choice")
        return sent[1]
    c = client(only_structured)
    orig = c.chat.completions.create

    def create(**kw):
        extra = kw["extra_body"]
        if "guided_choice" in extra:
            raise RuntimeError("unknown field guided_choice")
        return orig(**kw)
    c.chat.completions.create = create
    assert verify_constrained_decoding(c, "m") is True, "0.11-style server rejected"

    # 4. server that rejects BOTH keys -> the call fails loudly, never silently
    #    proceeds unconstrained
    try:
        verify_constrained_decoding(client(sent[0], accepts=False), "m")
        raise AssertionError("a server rejecting both keys should not pass")
    except (RuntimeError, ProbeInvalid):
        pass

    print("preflight OK: catches an ignored constraint, passes a >=0.11 server, "
          "fails loudly when neither key works")


if __name__ == "__main__":
    main()
