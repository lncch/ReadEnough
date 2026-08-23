"""sigma_fold common: client, probes, scoring, io, statistics.
Every fix from the preliminary phase is consolidated here:
no-think per-call flag, letter-token renormalization with fallback,
question-only null correction, OOLONG gold-list parsing and prefix stripping,
resume with failed-record retry, dedupe preferring successes, hash dev/test split.
"""
from __future__ import annotations
import ast
import hashlib
import json
import math
import os
import re
import string
import time
from pathlib import Path
import yaml
from openai import OpenAI

LETTERS = ["A", "B", "C", "D"]


def load_config(path="config.yaml"):
    """Load config with every path resolved absolute, against the config file's own
    directory. run_lambda.py chdirs into the scratch dir before importing, so a
    relative repo_path would resolve against the scratch dir and every baseline
    child would die on import — yielding a run where lambda scores 0 and merely
    looks weak. Absolute values pass through unchanged (pathlib `/` semantics).
    """
    cfg = yaml.safe_load(open(path))
    root = Path(path).resolve().parent

    def _abs(v):
        return str((root / os.path.expandvars(os.path.expanduser(str(v)))).resolve())

    s = cfg["server"]
    for k in ("cache_dir", "scratch_dir"):
        if k in s:
            s[k] = _abs(s[k])
    if "repo_path" in cfg.get("lambda_rlm", {}):
        cfg["lambda_rlm"]["repo_path"] = _abs(cfg["lambda_rlm"]["repo_path"])
    # so the launcher's MODEL/port reach the clients too, not just vLLM
    s["base_url"] = os.environ.get("SIGMA_BASE_URL", s["base_url"])
    s["model"] = os.environ.get("MODEL", s["model"])
    return cfg


def make_client(cfg):
    return OpenAI(base_url=cfg["server"]["base_url"], api_key=cfg["server"]["api_key"])


def chat(client, model, system, user, *, max_tokens, logprobs=False, retries=4,
         temperature=0.0, top_p=None, top_k=None, choices=None):
    """Deterministic by default. temperature/top_p/top_k exist only so the judge can
    reproduce the official BrowseComp-Plus evaluator's sampling settings; every probe
    and fold call must stay at temperature 0."""
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    if choices:
        # Constrain the output to exactly these strings so every option is scored
        # and none can fall outside the returned top-k. vLLM >= 0.11 removed
        # `guided_choice` in favour of structured_outputs={"choice": [...]}; on
        # such a server the first call raises and the retry below switches keys.
        # If neither key constrains, posterior_from_logprobs raises ProbeInvalid
        # rather than letting the run quietly fabricate probabilities again.
        extra["guided_choice"] = list(choices)
    if top_k is not None:          # vLLM takes top_k through extra_body, not the API
        extra["top_k"] = top_k
    last = None
    # Each constraint key needs its OWN retry budget. Sharing one budget means the
    # keys alternate and each gets retries/2 attempts, so two transient failures on
    # the supported key can end the call having spent its last attempt on the
    # unsupported one.
    for attempt in range(retries * 2 if choices else retries):
        try:
            return client.chat.completions.create(
                model=model,
                messages=([{"role": "system", "content": system}] if system else [])
                + [{"role": "user", "content": user}],
                temperature=temperature, max_tokens=max_tokens,
                **({"top_p": top_p} if top_p is not None else {}),
                logprobs=logprobs, top_logprobs=20 if logprobs else None,
                extra_body=extra)
        except Exception as e:  # noqa: BLE001
            last = e
            if choices:
                # Alternate the constraint key between retries: vLLM < 0.11 only
                # knows `guided_choice`, vLLM >= 0.11 only knows structured_outputs
                # and rejects the old one. Alternating covers both without sniffing
                # the version, and covers a transient error under either. Dropping
                # the constraint instead would silently reintroduce the fabricated-
                # probability bug, so it is never dropped.
                if "guided_choice" in extra:
                    extra.pop("guided_choice")
                    extra["structured_outputs"] = {"choice": list(choices)}
                else:
                    extra.pop("structured_outputs", None)
                    extra["guided_choice"] = list(choices)
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"LLM call failed: {last}")


def usage(resp):
    return (resp.usage.prompt_tokens or 0) + (resp.usage.completion_tokens or 0)


# ---- measured probe -----------------------------------------------------------
class ProbeInvalid(RuntimeError):
    """The probe did not return a measured score for every candidate.

    Raised instead of substituting a floor. A letter absent from the returned
    top-k has NO probability, and inventing one is not a measurement: on
    unconstrained probes the old 1e-9 floor fired on 53.9% of logged 14B steps
    (9.9% carried three invented letters), which is what made `peak` saturate
    near 1.0 and drove ECE to 0.55.
    """


# Two strings no model emits unprompted. Used to prove the constraint is applied.
_CONSTRAINT_SENTINELS = ["ZQXJ_ALPHA", "ZQXJ_BETA"]


def verify_constrained_decoding(client, model):
    """Prove the server actually APPLIES the decoding constraint. Call once per run.

    A complete set of A-D logprobs does not prove it. An unconstrained probe with
    top_logprobs=20 very often contains all four letters anyway, so
    posterior_from_logprobs sees nothing missing, never raises, and returns a
    plausible normalized posterior built from unconstrained scores — which is
    exactly the fabricated-measurement failure the ProbeInvalid guard exists to
    stop, wearing a valid disguise. Codex reproduced it: an ignored constraint
    yielding {A:.597, B:.268, C:.099, D:.036}, indistinguishable downstream.

    So ask for one of two strings the model would never produce on its own. If the
    reply is not one of them, the constraint is being ignored and every posterior
    this run would write is unconstrained.
    """
    resp = chat(client, model, "", "Reply with exactly one of the allowed strings.",
                max_tokens=8, choices=_CONSTRAINT_SENTINELS)
    got = (resp.choices[0].message.content or "").strip()
    if got not in _CONSTRAINT_SENTINELS:
        raise ProbeInvalid(
            f"constrained decoding is NOT in effect on this server: asked for one of "
            f"{_CONSTRAINT_SENTINELS}, got {got!r}. Completeness checks cannot catch "
            f"this — an unconstrained top-20 usually contains all of A/B/C/D, so the "
            f"run would produce plausible but unconstrained posteriors. Refusing to "
            f"start.")
    return True


def posterior_from_logprobs(resp, allow_floor=False):
    """Renormalize the first token's top-logprobs over A-D.

    Every letter must carry a measured logprob or this raises ProbeInvalid. That
    is guaranteed by passing choices=LETTERS to chat(), which constrains the probe
    to emit exactly one of A/B/C/D so all four are always scored. The raise is
    also the tripwire for constrained decoding silently going away — see chat().

    allow_floor=True is LEGACY REPLAY: it restores the pre-fix behaviour whole —
    the narrow ").:" token strip AND the 1e-9 floor AND the uniform 0.25 fallback.
    Both halves are needed together. The strip set was widened in the same commit
    that added the floor guard, and widening it alone changes the answer even when
    the floor never fires: a top-k entry tokenized as "(A" or "**A" is unmatched
    under the narrow strip, so the letter it names gets floored to ~1e-9 and the
    argmax moves to a different letter. Reproducing a number from a run predating
    that commit therefore requires the old strip too. Never pass it in a live run.
    """
    logps = {letter: -math.inf for letter in LETTERS}
    try:
        top = resp.choices[0].logprobs.content[0].top_logprobs
    except Exception:  # noqa: BLE001
        top = []
    # models really do emit "(A", "**A", "A)", "A." — strip all of it. The narrow
    # ").:" is what runs pre-fix and is kept only for legacy replay.
    strip_chars = ").:" if allow_floor else "()[]*\"'`.:,"
    for c in top:
        tok = (c.token or "").strip().strip(strip_chars).upper()
        if tok in logps:
            logps[tok] = max(logps[tok], float(c.logprob))
    if all(v == -math.inf for v in logps.values()):
        if not allow_floor:
            raise ProbeInvalid(
                "probe returned no logprob for any of A/B/C/D; the response carries "
                "no usable first-token distribution")
        # legacy: parse the text and call it a one-hot. "(A)" and "**A**" fail
        # startswith and fall through to a uniform posterior counted as measured.
        text = (resp.choices[0].message.content or "").strip().upper()
        for letter in LETTERS:
            if text.startswith(letter):
                logps[letter] = 0.0
                break
        else:
            return {letter: 0.25 for letter in LETTERS}
    n_missing = sum(1 for v in logps.values() if v == -math.inf)
    if n_missing and not allow_floor:
        raise ProbeInvalid(
            f"probe returned {n_missing} unscored letters of {len(LETTERS)}; "
            f"constrained decoding is not in effect on this server")
    mx = max(logps.values())
    e = {
        letter: math.exp(value - mx) if value > -math.inf else 1e-9
        for letter, value in logps.items()
    }
    z = sum(e.values())
    return {letter: e[letter] / z for letter in LETTERS}


def prior_corrected(p, baseline):
    """Divide out the question-only baseline (the model's prior guess with no
    document), then renormalize. Paper term: prior correction."""
    w = {
        letter: p[letter] / max(baseline[letter], 1e-6)
        for letter in LETTERS
    }
    z = sum(w.values())
    return {letter: w[letter] / z for letter in LETTERS}


null_corrected = prior_corrected  # legacy alias for preliminary-phase files


# ---- abstention detection ------------------------------------------------------
# The stability gate asks "has the draft stopped changing?" and treats that as
# "the notes are sufficient". Those are not the same question, and refusals break
# the equivalence: a model that keeps saying "the information provided does not
# contain enough details" produces a PERFECTLY stable sequence of non-answers, so
# the gate fires at the earliest possible step and the fold is scored on a refusal.
# Observed on browsecomp_plus: the fold stopped on a refusal for 3-13% of questions,
# and reading further turned those into real answers (bcp_1111 chunk 2 "does not
# contain enough details" -> chunk 8 "Dr. Yune S. Lee").
#
# Deliberately conservative and deliberately dumb: an explicit phrase list, English
# only, matching only unambiguous abstentions. A cleverer classifier would be harder
# to audit and could suppress genuine short answers. If it misses a phrasing, the
# cost is the old behaviour, not a new failure.
_NON_ANSWER = re.compile(
    r"\b("
    r"do(es)? not (contain|provide|specify|mention|include)"
    r"|not enough (information|details|context)"
    r"|insufficient (information|details|context)"
    r"|cannot (be )?(determin|answer|identif|establish)"
    r"|can(no|')t (be )?(determin|answer|identif)"
    r"|unable to (determin|answer|identif)"
    r"|is not (mentioned|specified|provided|stated|given)"
    r"|no (relevant |such )?(information|details|record|mention)"
    r"|unknown from the (notes|context|information)"
    r")",
    re.I,
)


def is_non_answer(text):
    """True if the draft is an abstention rather than an answer.

    A stopping rule must never treat this as convergence — the fold has not settled
    on an answer, it has settled on not having one, and later chunks may still supply
    it. Empty or whitespace-only drafts count too.
    """
    t = (text or "").strip()
    return not t or bool(_NON_ANSWER.search(t))



# ---- window-free stability accumulator -----------------------------------------
# From the author_sigma_online variant. Replaces the fixed window w with a leaky
# integrator:
#
#     stability_t = max(0, stability_{t-1} + 1 - divergence_t / eps)
#     stop when confidence >= theta AND stability >= kappa
#
# Each step that moves less than eps adds up to ~1; a larger move subtracts in
# proportion. One fewer hyperparameter than the window rule, no discontinuity at the
# window edge, and evidence accumulates rather than being forgotten when it falls out
# of a fixed window. Divergence is JSD between consecutive posteriors on MCQ and
# 1 - token-F1 between consecutive drafts on open tasks, so eps means the same thing
# on both shapes.
ACCUMULATOR_DEFAULTS = {"theta": 0.90, "eps": 0.005, "kappa": 2.0}


def accumulator_stability(prev_stability, divergence, eps):
    """One update of the leaky integrator. divergence None => first step."""
    if divergence is None:
        return 0.0
    return max(0.0, prev_stability + 1.0 - divergence / eps)


def accumulator_stop(divergences, confidences, cfg=None):
    """1-based stop step under the accumulator rule, or len(...) if it never fires.

    divergences[0] must be None (no predecessor). Both lists are same-length and
    aligned to steps.
    """
    cfg = {**ACCUMULATOR_DEFAULTS, **(cfg or {})}
    stability = 0.0
    for i, (d, c) in enumerate(zip(divergences, confidences), start=1):
        stability = accumulator_stability(stability, d, cfg["eps"])
        if i >= 2 and c >= cfg["theta"] and stability >= cfg["kappa"]:
            return i
    return len(divergences)


def jsd(p, q):
    m = {k: 0.5 * (p[k] + q[k]) for k in p}
    def kl(a, b):
        return sum(a[k] * math.log((a[k] + 1e-12) / (b[k] + 1e-12)) for k in a)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ---- answer extraction and scoring --------------------------------------------
def strip_think(text):
    """Drop reasoning blocks so grading sees the ANSWER, not the scratchpad.

    Only matters for arms that emit them: our fold arm reads an argmax posterior off a
    no-think server, while lambda-RLM returns a full chain of thought. Under substring
    grading that trace let the baseline pass on "the number appeared somewhere while I
    was thinking", which is a strictly weaker bar than the one our arm is held to.
    """
    if not text:
        return ""
    t = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    return t.split("</think>")[-1].strip() if "</think>" in t else t.strip()


def extract_letter(text, choices=None):
    if not text:
        return ""
    t = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    t = t.split("</think>")[-1].strip() if "</think>" in t else t.strip()
    # An EXPLICIT statement of the answer beats a bare letter appearing earlier.
    # The old order tried the loose scan first, so "Options A and B are wrong; the
    # answer is C" scored A, "A) 1990 B) 1991\nAnswer: D" scored A, and "discusses
    # A LOT of detail. Answer: B" scored A. This is lambda-RLM's answer parser
    # (run_lambda.py), and our arm reads argmax of a posterior instead of being
    # parsed, so every one of those mis-parses cost the BASELINE a question it had
    # answered correctly.
    m = re.search(r"\b(?:answer|choice|option)\b[^A-D\n]{0,20}\(?\*{0,2}([ABCD])\b",
                  t, re.I) or \
        re.search(r"\b([ABCD])\b", t[:200])
    if m:
        return m.group(1).upper()
    if choices:
        tl = t.lower()
        for letter, opt in choices.items():
            if opt and str(opt).lower()[:60] in tl:
                return letter
    return ""


def _parse_gold(g):
    try:
        v = ast.literal_eval(g)
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v]
    except Exception:  # noqa: BLE001
        pass
    return [g]


def _clean(s):
    s = s.lower()
    for pre in ("label:", "answer:", "relation:"):
        s = s.replace(pre, " ")
    return " ".join(s.replace('"', "").replace("'", "").split())


def oolong_score(pred, gold, answer_type):
    """Official OOLONG scoring: 0.75**|y-yhat| numeric, exact match otherwise.
    Includes the gold-list parsing and prefix-stripping fixes."""
    golds = [_clean(x) for x in _parse_gold(gold)]
    p = _clean(pred)
    at = str(answer_type).lower()
    if not golds:
        # A gold that parses to nothing (e.g. the literal "[]") used to reach the
        # numeric branch — all() is vacuously True on an empty list — and die on
        # golds[0] with a bare IndexError halfway through an analysis run. That is
        # a broken benchmark row, not a wrong answer: say so instead of scoring it.
        raise ValueError(
            f"empty gold: {gold!r} parsed to no answers (answer_type={answer_type!r})")
    if "numeric" in at or all(re.fullmatch(r"-?\d+", g) for g in golds):
        mp, mg = re.search(r"-?\d+", p), re.search(r"-?\d+", golds[0])
        if not (mp and mg):
            return 0.0
        return 0.75 ** abs(int(mp.group()) - int(mg.group()))
    return float(any(g == p or (len(g) > 2 and g in p) for g in golds))


def f1_tokens(pred, gold):
    p, g = _clean(pred).split(), _clean(gold).split()
    if not p or not g:
        return 0.0
    # Counter intersection is the same bag overlap the loop-with-.count() computed,
    # in O(n) instead of O(n^2): 227ms -> 0.7ms on a 4096-token draft.
    from collections import Counter
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


# ---- lambda-RLM-compatible token F1 --------------------------------------------
# Verbatim port of lambda-RLM benchmarks/benchmark.py::_norm and ::_f1, kept
# bug-for-bug. It is NOT the same measurement as f1_tokens above, and the
# difference is not a constant rescaling:
#
#   * the overlap is over SETS, not bags, so repeated tokens are counted once. A
#     prediction identical to the gold scores below 1.0 whenever the gold repeats
#     a token: gold "the cat and the dog" is 5 tokens but 4 distinct, so an exact
#     match scores 0.8. On S-NIAH golds (median 164 tokens, dated list items, many
#     repeats) this bites hard.
#   * it strips ASCII string.punctuation and does not strip the "answer:" /
#     "label:" / "relation:" prefixes that _clean removes.
#
# Do not "fix" either property. The only reason this function exists is to make a
# number from this repo placeable next to a published lambda-RLM F1; correcting
# the metric would silently break exactly that. Report bag F1 (f1_tokens) as the
# separate, saner column instead.
def rlm_norm(text):
    text = str(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def rlm_f1(pred, gold):
    p_toks, g_toks = rlm_norm(pred).split(), rlm_norm(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    prec, rec = len(common) / len(p_toks), len(common) / len(g_toks)
    return 2 * prec * rec / (prec + rec)


F1_IMPLS = {"bag": f1_tokens, "rlm": rlm_f1}


# ---- io -----------------------------------------------------------------------
def read_jsonl(p):
    return [json.loads(line) for line in Path(p).open() if line.strip()]


def append_jsonl(p, rec):
    with Path(p).open("a") as f:
        f.write(json.dumps(rec) + "\n")


def resume_ids(out_path, retry_failed=True):
    """Ids to skip. With retry_failed, failed records are retried on rerun."""
    done = set()
    if Path(out_path).exists():
        for line in Path(out_path).open():
            try:
                r = json.loads(line)
                if not (retry_failed and r.get("failed")):
                    done.add(r["id"])
            except Exception:  # noqa: BLE001
                pass
    return done


def dedupe_prefer_success(recs):
    by = {}
    for r in recs:
        if r["id"] not in by or by[r["id"]].get("failed"):
            by[r["id"]] = r
    return list(by.values())


def is_dev(qid):
    return int(hashlib.md5(str(qid).encode()).hexdigest(), 16) % 2 == 0


# ---- statistics ----------------------------------------------------------------
def auroc(scores, labels):
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    rs, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rs += (i + j + 1) / 2.0 * sum(label for _, label in pairs[i:j])
        i = j
    return (rs - pos * (pos + 1) / 2) / (pos * neg)


def ece(scores, labels, bins=10):
    total, err = len(scores), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, s in enumerate(scores)
               if lo <= s < hi or (b == bins - 1 and s == 1.0)]
        if idx:
            conf = sum(scores[i] for i in idx) / len(idx)
            acc = sum(labels[i] for i in idx) / len(idx)
            err += len(idx) / total * abs(conf - acc)
    return err


def mcnemar(c1, c2):
    b = sum(1 for x, y in zip(c1, c2) if x and not y)
    c = sum(1 for x, y in zip(c1, c2) if not x and y)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def bootstrap_diff(c1, c2, iters=5000, seed=0):
    import random
    rng = random.Random(seed)
    n = len(c1)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(c1[i] for i in idx) / n - sum(c2[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]
