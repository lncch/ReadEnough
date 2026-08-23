"""Analysis suite. Subcommands:
  policies : offline stopping policies on fold trajectories (dev/test discipline),
             including random-stop control, sigma knockouts, sensitivity grid
  paired   : McNemar + bootstrap between a fold results row and a lambda row
  grid     : assemble the paradigm x task macro table from results files

  python analyze.py policies --traj results/fold_lbv2.jsonl
  python analyze.py paired --fold results/fold_lbv2.jsonl --lam results/lambda_lbv2_run1.jsonl
  python analyze.py grid --pattern 'results/{sys}_{bench}.jsonl'
"""
from __future__ import annotations
import argparse
import math
import random
from pathlib import Path
from browsecomp_plus_judge import (
    OFFICIAL_JUDGE_MODEL,
    BrowseCompPlusJudge,
    JudgeItem,
    JudgeParseError,
    JudgeSettings,
)
from run_fold import online_stop_decision
from common import (ACCUMULATOR_DEFAULTS, F1_IMPLS, accumulator_stop, auroc, bootstrap_diff, dedupe_prefer_success, ece,
                    f1_tokens, is_dev, is_non_answer, jsd, load_config, mcnemar,
                    prior_corrected, oolong_score, read_jsonl, strip_think,)


def _baseline(tr):
    return tr.get("baseline_posterior", tr.get("null_posterior"))


def corrected_steps(tr):
    if tr["task_shape"] == "mcq":
        return [prior_corrected(s["posterior"], _baseline(tr)) for s in tr["steps"]]
    return None


def step_answer(tr, t, use_correction=True):
    if tr["task_shape"] == "mcq":
        # corrected_steps() rebuilds the WHOLE trajectory to read one element, and
        # this is the hot path of every policy evaluation. Correct only the step asked
        # for; the result is identical.
        p = tr["steps"][t - 1]["posterior"]
        if use_correction:
            base = _baseline(tr)
            if base is None:
                # Silently skipping correction here would make an "uncorrected" run
                # masquerade as a corrected one, which is the exact question the
                # prior-correction dispute turns on.
                raise ValueError(
                    f"trajectory {tr.get('id')!r} has no baseline_posterior/"
                    f"null_posterior, so prior correction cannot be applied")
            p = prior_corrected(p, base)
        return max(p, key=p.get), max(p.values())
    s = tr["steps"][t - 1]
    return s["draft"], s.get("draft_conf", 0.0)


# Binary correctness for McNemar and for AUROC/ECE labels. Exact match is right
# for mcq, oolong and numeric golds. A free-text token-F1 gold is a full sentence,
# so a 0.999 bar would binarize every row to 0 and the paired test would report
# 0% vs 0%. Defaults to 0.999 (old behaviour); --correct-at only moves f1 tasks.
# ponytail: module global, set once in __main__. Threading it as a parameter would
# touch 12 evaluate() call sites in cmd_policies for no behavioural gain.
CORRECT_AT_F1 = 0.999

# Which token-F1 to score answer_type=="f1" with. "bag" is this repo's own
# multiset F1 and stays the default so no existing number moves silently; "rlm"
# is lambda-RLM's set-based F1, required for any figure printed next to theirs.
# See common.rlm_f1 for why the two disagree. ponytail: module global for the same
# reason CORRECT_AT_F1 is one — threading it would touch every evaluate() call site.
F1_IMPL = "bag"


def is_correct(tr, score):
    thr = CORRECT_AT_F1 if str(tr.get("answer_type", "")) == "f1" else 0.999
    return int(score >= thr)


# BrowseComp-Plus grades with an LLM judge on semantic equivalence, not substring
# matching. Off by default so nothing changes silently; --judge turns it on and it
# only affects answer_type == "string" (the browsecomp_plus arm).
JUDGE: BrowseCompPlusJudge | None = None


def _enable_judge(a, cfg):
    global JUDGE
    if not getattr(a, "judge", False):
        return
    from common import make_client
    official = getattr(a, "judge_official", False)
    settings = (
        JudgeSettings(model=OFFICIAL_JUDGE_MODEL)
        if official
        else JudgeSettings(
            model=cfg["server"]["model"],
            temperature=0.0,
            top_p=None,
            top_k=None,
            max_tokens=512,
        )
    )
    path = Path(getattr(a, "judge_cache", None) or
                "results/.judge_cache_browsecomp_plus.json")
    JUDGE = BrowseCompPlusJudge(make_client(cfg), settings, path)
    sampling = {
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        **({"top_p": settings.top_p} if settings.top_p is not None else {}),
        **({"top_k": settings.top_k} if settings.top_k is not None else {}),
    }
    proto = "OFFICIAL sampling" if official else "deterministic"
    print(f"judge: {settings.model} via {cfg['server']['base_url']} "
          f"[{proto}: " + ", ".join(f"{k}={v}" for k, v in sorted(sampling.items()))
          + f"] ({JUDGE.cache_size} cached)")


def _check_build(trajs, label="trajectories"):
    """Results files are append-and-resume keyed on question id alone, so a rebuilt
    dataset lands its new rows NEXT TO trajectories from the previous construction
    and every metric silently averages two different experiments. Refuse that."""
    builds = {t.get("build_id") for t in trajs}
    if len(builds) > 1:
        counts = {b: sum(1 for t in trajs if t.get("build_id") == b) for b in builds}
        raise SystemExit(
            f"REFUSING TO ANALYSE: {label} span {len(builds)} dataset builds "
            f"{ {(k or '<pre-build_id>'): v for k, v in counts.items()} }.\n"
            f"These came from different context constructions and cannot be pooled.\n"
            f"Delete the stale results file and rerun, or split it by build_id.")
    return builds.pop() if builds else None


def score_answer(tr, ans):
    if tr["task_shape"] == "mcq":
        return float(ans == tr["answer"])
    at = str(tr.get("answer_type", ""))
    if at == "string" and JUDGE is not None:
        outcome = JUDGE.judge(JudgeItem(
            question=tr.get("question", ""),
            response=ans,
            correct_answer=tr["answer"],
        ))
        if outcome.parsed.parse_error:
            # parse_error was recorded in two places and consulted in none, so an
            # ungradeable verdict arrived here as correct=False and scored 0 — a
            # grader malfunction charged to the system under test. Refuse it.
            raise JudgeParseError(
                f"trajectory {tr.get('id')!r}: grader verdict unreadable "
                f"(no correct: yes/no). Raw: {outcome.raw_response[:200]!r}")
        return float(outcome.correct)
    if at == "substring":              # RULER string_match_all, NVIDIA/RULER
        golds = tr["answer"] if isinstance(tr["answer"], list) else [tr["answer"]]
        golds = [str(g) for g in golds]
        # "" is a substring of every string, so an empty gold awards a free point:
        # answer ["cat", ""] scored 0.5 on a prediction containing neither. And an
        # empty gold list divided by zero. Both are broken rows, not wrong answers.
        if not golds or any(not g.strip() for g in golds):
            raise ValueError(
                f"trajectory {tr.get('id')!r} has an empty substring gold: "
                f"{tr['answer']!r}")
        low = strip_think(ans).lower()
        return sum(g.lower() in low for g in golds) / len(golds)
    if at == "f1":
        return F1_IMPLS[F1_IMPL](ans, tr["answer"])
    if at == "numeric_exact":
        import re
        m = re.search(r"-?\d+", ans or "")
        # str(gold): JSON numbers load as int, and "42" == 42 is False, so an int
        # gold silently scored EVERY question 0 — a whole benchmark reading as
        # total method failure rather than as a type mismatch.
        return float(bool(m) and m.group() == str(tr["answer"]).strip())
    return oolong_score(ans, tr["answer"], at)


# ---- stopping policies ---------------------------------------------------------
def stop_full(tr, **_):
    return len(tr["steps"])


def stop_fixed(tr, frac, **_):
    return max(1, math.ceil(frac * len(tr["steps"])))


def stop_random(tr, rng, **_):
    return rng.randint(1, len(tr["steps"]))


def stop_verbalized(tr, v, **_):
    for s in tr["steps"]:
        if s["verbalized"] >= v:
            return s["t"]
    return len(tr["steps"])


def _open_instability(s, lo, t):
    """Mean dissimilarity of consecutive drafts in the window — the continuous
    analogue of the MCQ branch's mean JSD, so eps means the same thing on both
    task shapes. 0 = drafts identical, 1 = no tokens in common. Exact string
    equality is the eps -> 0 limit, so the old rule is a special case of this one.
    """
    win = [s[i]["draft_norm"] for i in range(lo, t)]
    if len(win) < 2:
        return 1.0
    return sum(1.0 - f1_tokens(win[i], win[i + 1])
               for i in range(len(win) - 1)) / (len(win) - 1)


# config stopping.stability_window was never passed by cmd_policies, so editing it
# did nothing. Set once from config below; default 3 preserves existing behaviour.
# NOTE: w=3 does NOT require three probes — the window is s[max(0,t-w):t], so at
# t=2 it already holds 2 drafts and can stop. Ablate this, do not silently change it.
STABILITY_W = 3


# Question-only drafts, keyed by trajectory id, loaded by --null-drafts. Empty means
# the open-task prior-correction row cannot be computed and is omitted rather than
# silently reported as a duplicate of the uncorrected rule.
NULL_DRAFTS = {}


def stop_measured(tr, theta, eps, w=None, use_correction=True, statistic="peak",
                  open_rule="confidence", open_prior=False, **_):
    """Measured stop. Both branches gate on confidence >= theta, then require the
    last w probes to have settled (mean divergence <= eps).

    The open branch previously held a dead `if ...: pass`, so theta, eps and the
    statistic were all ignored and it stopped on exact draft-string equality —
    making the theta x eps grid vacuous on every open task. open_rule="equality"
    restores that old rule as a named ablation, so any number produced before this
    fix stays reproducible.
    """
    w = w or STABILITY_W
    if tr["task_shape"] != "mcq":
        s = tr["steps"]
        # Open-task analogue of prior correction: the question-only draft, i.e. what
        # the model answers having read nothing. A draft indistinguishable from it is
        # the model's prior talking, not the document, so it must not close the stop.
        null = NULL_DRAFTS.get(tr.get("id")) if open_prior else None
        for t in range(1, len(s) + 1):
            if open_rule == "equality":
                if t >= w and len({s[i]["draft_norm"] for i in range(t - w, t)}) == 1:
                    return t
                continue
            # Never treat an abstention as convergence. Left OUT of the
            # open_rule=="equality" branch above on purpose: that branch exists to
            # reproduce pre-fix numbers and must keep its old behaviour.
            if is_non_answer(s[t - 1].get("draft", "")):
                continue
            if s[t - 1].get("draft_conf", 0.0) < theta:
                continue
            # Same divergence and same eps as the stability test, so "settled on the
            # prior" and "settled on the evidence" are measured on one scale.
            if null is not None and \
                    1.0 - f1_tokens(s[t - 1].get("draft_norm", ""), null) <= eps:
                continue
            if _open_instability(s, max(0, t - w), t) <= eps:
                return t
        return len(s)
    ps = [prior_corrected(s["posterior"], _baseline(tr)) if use_correction
          else s["posterior"] for s in tr["steps"]]
    for t in range(1, len(ps) + 1):
        p = ps[t - 1]
        conf = {"peak": max(p.values()),
                "margin": sorted(p.values())[-1] - sorted(p.values())[-2],
                "entropy": 1 + sum(v * math.log(v + 1e-12) for v in p.values()) / math.log(4)
                }[statistic]
        if conf < theta:
            continue
        lo = max(0, t - w)
        win = ps[lo:t]
        mj = (sum(jsd(win[i], win[i+1]) for i in range(len(win)-1)) / (len(win)-1)
              if len(win) >= 2 else 1.0)
        if mj <= eps:
            return t
    return len(ps)


# random-stop is a stochastic policy, so ONE draw per question is a single Monte
# Carlo sample, not the policy's expected score. At n=151 the 95% spread across
# draws is 4.6 accuracy points; at n=16 it is roughly three times that, which is
# how random-stop came to "beat" measured stopping on some ordering arms. Average
# it instead, and report the sd so the reader can see the control's own noise.
RANDOM_DRAWS = 200


def evaluate_random(trajs, draws=None, uses=()):
    """Expected score/cost of stop-uniformly-at-random, averaged over `draws`."""
    draws = draws or RANDOM_DRAWS
    if not trajs:
        nan = float("nan")
        return {"score": nan, "tokens": nan, "auroc": nan, "ece": nan, "score_sd": nan}
    per_draw = []
    toks = []
    for d in range(draws):
        rng = random.Random(d)
        scs = []
        for tr in trajs:
            t = stop_random(tr, rng)
            ans, _ = step_answer(tr, t)
            scs.append(score_answer(tr, ans))
            if d == 0:
                # random-stop reads the answer once at its stop step and gates on
                # nothing, so it pays no per-step probe.
                toks.append(policy_tokens(tr, t, uses))
        per_draw.append(sum(scs) / len(scs))
    mean = sum(per_draw) / len(per_draw)
    var = sum((x - mean) ** 2 for x in per_draw) / len(per_draw)
    return {"score": mean, "tokens": sum(toks) / len(toks),
            "auroc": float("nan"), "ece": float("nan"), "score_sd": var ** 0.5}


def policy_tokens(tr, t, uses=("probe",)):
    """Token cost of stopping at step t under a policy that consumes only `uses`.

    cum_tokens lumps fold + answer-probe + verbalized + sufficiency together, so every
    policy was charged for probes it never reads: measured stop paid for the verbalized
    comparator, verbalized@80 paid for the draft probe, and after the sufficiency fork
    both paid for a probe neither uses. Price each policy from the split fields instead.

    Every policy pays the fold cost, and every policy reads the answer ONCE at its stop
    step. A policy that gates on a signal pays for that signal at every step it read.

    Legacy trajectories have no split fields; those fall back to the lumped total, which
    over-counts. `token_accounting` below reports which mode was used.
    """
    s = tr["steps"][t - 1]
    if "cum_probe_tokens" not in s:
        return s["cum_tokens"]
    probe = s.get("cum_probe_tokens", 0) or 0
    verb = s.get("cum_verb_tokens", 0) or 0
    suff = s.get("cum_suff_tokens", 0) or 0
    fold = s["cum_tokens"] - probe - verb - suff
    prev = tr["steps"][t - 2] if t >= 2 else None
    one_probe = probe - ((prev.get("cum_probe_tokens", 0) or 0) if prev else 0)
    total = fold + (probe if "probe" in uses else one_probe)
    if "verb" in uses:
        total += verb
    if "suff" in uses:
        total += suff
    return total


def token_accounting(trajs):
    return ("split (per-policy)" if trajs and "cum_probe_tokens" in trajs[0]["steps"][0]
            else "LUMPED (legacy file: every policy over-charged)")


# Set from config in cmd_* below, like STABILITY_W.
ACCUMULATOR_CFG = dict(ACCUMULATOR_DEFAULTS)

# The ONLINE gate is the shipped system; the offline rules below are analysis
# instruments. Import the runtime decision rather than restating it, so the two
# cannot drift. They already had: stop_measured gates on peak >= theta and mean
# JSD <= eps only, while the runtime gate ALSO requires margin >= 0.20, a stable
# argmax across the window, and min_chunks — and derives the window per question
# from window_fraction (max(5, ceil(0.33*n_chunks))) rather than using the fixed
# stability_window of 3. Tuning theta/eps against stop_measured therefore tuned a
# strictly more permissive rule than the one that runs.
ONLINE_STOP_CFG: dict | None = None


def _online_cfg_for(tr, cfg):
    """Per-question runtime config, including the window_fraction override that
    run_fold applies before the first probe."""
    scfg = dict(cfg)
    wf = scfg.get("window_fraction")
    if wf is not None:
        n_chunks = tr.get("n_chunks") or len(tr["steps"])
        window = max(5, math.ceil(float(wf) * n_chunks))
        scfg["window"] = window
        scfg["min_chunks"] = window
    return scfg


def stop_online(tr, cfg=None, **_):
    """Replay the RUNTIME stop rule on a full trajectory, step by step.

    This is what the deployed system does. Any offline number meant to describe
    the shipped method must come from here, not from stop_measured.
    """
    scfg = _online_cfg_for(tr, cfg or ONLINE_STOP_CFG or {})
    base = _baseline(tr)
    steps = tr["steps"]
    for t in range(1, len(steps) + 1):
        stop, _reason, _ev = online_stop_decision(
            steps[:t], tr["task_shape"], base, scfg)
        if stop:
            return t
    return len(steps)


def stop_accumulator(tr, cfg=None, use_correction=True, **_):
    """Window-free accumulator rule (see common.accumulator_stop).

    Divergence is JSD between consecutive posteriors on MCQ and 1 - token-F1 between
    consecutive drafts on open tasks, so eps means the same thing on both shapes --
    the same convention the window rule uses.
    """
    cfg = cfg or ACCUMULATOR_CFG
    steps = tr["steps"]
    if tr["task_shape"] == "mcq":
        ps = [prior_corrected(x["posterior"], _baseline(tr)) if use_correction
              else x["posterior"] for x in steps]
        div = [None] + [jsd(ps[i - 1], ps[i]) for i in range(1, len(ps))]
        conf = [max(p.values()) for p in ps]
    else:
        div = [None] + [1.0 - f1_tokens(steps[i - 1].get("draft", ""),
                                        steps[i].get("draft", ""))
                        for i in range(1, len(steps))]
        conf = [x.get("draft_conf", 0.0) for x in steps]
    return accumulator_stop(div, conf, cfg)

def evaluate(trajs, stopper, uses=("probe",), **kw):
    # the hash split can empty a half on small runs (a 6-question pilot easily
    # lands 6/0), and every metric below divides by n
    if not trajs:
        nan = float("nan")
        return {"score": nan, "tokens": nan, "auroc": nan, "ece": nan}
    scs, toks, confs = [], [], []
    # use_correction must reach the ANSWER too, not just the stopping rule. It used
    # to go only to the stopper, so the "no prior correction" row stopped on raw
    # posteriors and was then scored — and its AUROC/ECE computed — on CORRECTED
    # ones. That row measured "uncorrected stopping, corrected readout", which is
    # not the ablation its name promises and not a question anyone asked.
    use_corr = kw.get("use_correction", True)
    for tr in trajs:
        t = stopper(tr, **kw)
        ans, conf = step_answer(tr, t, use_correction=use_corr)
        scs.append(score_answer(tr, ans))
        toks.append(policy_tokens(tr, t, uses))
        confs.append(conf)
    n = len(trajs)
    labels = [is_correct(tr, s) for tr, s in zip(trajs, scs)]
    return {"score": sum(scs)/n, "tokens": sum(toks)/n,
            "auroc": auroc(confs, labels), "ece": ece(confs, labels)}


def tune_measured(dev_trajs, cfg, label=""):
    """Pick (theta, eps) on dev: FEWEST TOKENS among configs whose dev score is within
    `tolerance` of the best dev score.

    The previous objective was lexicographic (score, -tokens). Whenever full reading is
    perfect -- which is the regime where stopping is most valuable -- the score-maximising
    policy is "never stop", so the tuner selected a theta above the model's confidence
    range and the method degenerated to full reading (S-NIAH @32B: 1.000 acc, 0% savings).
    Accuracy-within-tolerance-then-minimise-cost is the operating point a stopping method
    is actually for, and it is chosen on dev only.
    """
    tol = float(cfg["stopping"].get("tolerance", 0.02))
    cands = []
    for th in cfg["stopping"]["theta_grid"]:
        for ep in cfg["stopping"]["eps_grid"]:
            r = evaluate(dev_trajs, stop_measured, theta=th, eps=ep)
            cands.append((th, ep, r["score"], r["tokens"]))
    if not cands:
        return None, None
    top = max(c[2] for c in cands)
    ok = [c for c in cands if c[2] >= top - tol]
    th, ep, sc, tk = min(ok, key=lambda c: (c[3], -c[2]))
    if label:
        print(f"{label}: theta={th} eps={ep} "
              f"(dev score {sc:.3f} vs best {top:.3f}, tolerance {tol}, dev tokens {tk:,.0f})")
    return th, ep


def cmd_policies(a):
    global STABILITY_W
    cfg = load_config(a.config)
    _enable_judge(a, cfg)
    STABILITY_W = int(cfg["stopping"].get("stability_window", 3))
    globals()["ACCUMULATOR_CFG"] = {**ACCUMULATOR_DEFAULTS,
                                    **(cfg.get("accumulator") or {})}
    # The shipped rule's config, so stop_online can replay exactly what runs.
    globals()["ONLINE_STOP_CFG"] = cfg.get("online_stop")
    if getattr(a, "null_drafts", None):
        globals()["NULL_DRAFTS"] = {r["id"]: r["null_draft_norm"]
                                    for r in read_jsonl(a.null_drafts)}
        print(f"loaded {len(NULL_DRAFTS)} question-only drafts for the "
              f"prior-correction ablation")
    trajs = [t for t in read_jsonl(a.traj) if t.get("steps")]
    _check_build(trajs, "fold trajectories")
    if any(t.get("online_stop_config") for t in trajs):
        raise SystemExit(
            "REFUSING TO SIMULATE OFFLINE POLICIES ON RUNTIME-STOPPED TRAJECTORIES.\n"
            "They are truncated at the actual stop step. Use analyze.py paired to "
            "score the runtime result, and keep a separate full-trajectory file for "
            "policies/grid tuning."
        )
    is_mcq = bool(trajs) and trajs[0]["task_shape"] == "mcq"
    dev = [t for t in trajs if is_dev(t["id"])]
    test = [t for t in trajs if not is_dev(t["id"])]
    print(f"{len(trajs)} trajectories | dev {len(dev)} test {len(test)}")
    print(f"token accounting: {token_accounting(trajs)}\n")
    if not dev or not test:
        print("WARNING: the hash split emptied a half. Tuning and/or the reported\n"
              "         numbers below are not meaningful — this needs more questions.\n")
    th, ep = tune_measured(dev, cfg)
    print(f"measured stop tuned on dev: theta={th} eps={ep}\n")
    rows = [("full", evaluate(test, stop_full, uses=())),
            ("fixed@25%", evaluate(test, stop_fixed, uses=(), frac=0.25)),
            ("fixed@50%", evaluate(test, stop_fixed, uses=(), frac=0.5)),
            ("fixed@75%", evaluate(test, stop_fixed, uses=(), frac=0.75)),
            ("random-stop", evaluate_random(test)),
            ("verbalized@80", evaluate(test, stop_verbalized, uses=("verb",), v=80)),
            ("measured stop (ours)", evaluate(test, stop_measured, theta=th, eps=ep)),
            ("measured, confidence test only", evaluate(test, stop_measured, theta=th, eps=99)),
            # open tasks only: the pre-fix rule, kept so older numbers reproduce
            ("measured, string-equality (old)", evaluate(test, stop_measured, theta=th,
                                      eps=ep, open_rule="equality")),
            ("measured, ACCUMULATOR (window-free)", evaluate(test, stop_accumulator))]
    # The SHIPPED rule. Every other row here is an analysis instrument; this is the
    # one the deployed system executes, replayed on full trajectories. Verified to
    # reproduce the recorded runtime stop step on 80/80 runtime-stopped
    # trajectories. It belongs in the table because "measured stop (ours)" is NOT
    # it: on the browsecomp 1k arm stop_measured fires ~952 chunks earlier and
    # agrees with runtime on 1 question in 50.
    if ONLINE_STOP_CFG:
        rows.append(("ONLINE rule (shipped)", evaluate(test, stop_online)))
    # `use_correction` and `statistic` are read ONLY in the mcq branch. On open tasks
    # the old "no prior correction" row was a duplicate of measured stop (identical
    # numbers) and "margin statistic" was just theta-0.3 under a false label. Emit
    # them only where they mean something, and name the open-task one honestly.
    if is_mcq:
        rows += [("measured, no prior correction",
                  evaluate(test, stop_measured, theta=th, eps=ep, use_correction=False)),
                 ("measured, margin statistic",
                  evaluate(test, stop_measured, theta=max(0.2, th - 0.3), eps=ep,
                           statistic="margin"))]
    else:
        rows += [(f"measured, lower theta ({max(0.2, th-0.3):g})",
                  evaluate(test, stop_measured, theta=max(0.2, th - 0.3), eps=ep))]
        # The open-task prior-correction ablation. run_fold.py records a baseline only
        # for mcq, so on open tasks correction is a no-op by construction and this row
        # requires question-only drafts harvested separately (harvest_null_drafts.py).
        if NULL_DRAFTS:
            covered = sum(t["id"] in NULL_DRAFTS for t in test)
            if covered < len(test):
                print(f"WARNING: null drafts cover {covered}/{len(test)} test "
                      f"trajectories; the row below is NOT comparable to the others.\n")
            rows += [("measured, + open prior correction",
                      evaluate(test, stop_measured, theta=th, eps=ep, open_prior=True))]
    print(f"{'policy':22s} {'score':>7s} {'tokens':>10s} {'AUROC':>6s} {'ECE':>6s}")
    for name, r in rows:
        print(f"{name:22s} {r['score']:7.3f} {r['tokens']:10,.0f} "
              f"{r['auroc']:6.3f} {r['ece']:6.3f}")
    print("\nsensitivity grid (test score @ tokens):")
    for th2 in cfg["stopping"]["theta_grid"]:
        line = f"  th={th2:<6g}: "     # .1f collapsed 0.98/0.99/0.995 to one label
        for ep2 in cfg["stopping"]["eps_grid"]:
            r = evaluate(test, stop_measured, theta=th2, eps=ep2)
            line += f"{r['score']:.3f}@{r['tokens']/1000:.0f}K  "
        print(line)


def cmd_paired(a):
    global STABILITY_W
    cfg = load_config(a.config)
    _enable_judge(a, cfg)
    STABILITY_W = int(cfg["stopping"].get("stability_window", 3))
    globals()["ACCUMULATOR_CFG"] = {**ACCUMULATOR_DEFAULTS,
                                    **(cfg.get("accumulator") or {})}
    # The shipped rule's config, so stop_online can replay exactly what runs.
    globals()["ONLINE_STOP_CFG"] = cfg.get("online_stop")
    # Both arms must contribute their failures. run_fold writes failed records with
    # steps=[]; keep them in `fold_all` so they score 0 like a failed lambda record,
    # and use `trajs` (steps only) where a trajectory is actually needed. Dropping
    # them would condition sigma-fold on success while lambda eats its failures.
    fold_all = {t["id"]: t for t in read_jsonl(a.fold)}
    _check_build(list(fold_all.values()), "fold trajectories")
    trajs = {i: t for i, t in fold_all.items() if t.get("steps")}
    runtime_flags = {bool(t.get("online_stop_config")) for t in trajs.values()}
    if len(runtime_flags) > 1:
        raise SystemExit(
            "REFUSING TO ANALYSE: fold file mixes full and runtime-stopped trajectories."
        )
    runtime_online = runtime_flags == {True}
    lam_paths = a.lam if isinstance(a.lam, list) else [a.lam]
    lam_runs = [{r["id"]: r for r in dedupe_prefer_success(read_jsonl(p))}
                for p in lam_paths]
    ids = sorted(set(fold_all).intersection(*[set(r) for r in lam_runs]))
    only_one_arm = (set(fold_all) | set().union(*[set(r) for r in lam_runs])) - set(ids)
    if only_one_arm:
        print(f"WARNING: {len(only_one_arm)} ids missing from an arm and EXCLUDED. "
              f"Rerun every arm to completion before reporting — a one-sided "
              f"exclusion biases the comparison.")
    if not runtime_online:
        dev_ids = {i for i in ids if is_dev(i) and i in trajs}
        th, ep = tune_measured([trajs[i] for i in dev_ids], cfg)
    # theta/eps were selected on dev above, so every reported statistic must come
    # from the held-out half. Reporting over all ids would contaminate p-values and
    # CIs with the very examples used to tune the stopping rule.
    ids = [i for i in ids if not is_dev(i)]
    if not ids:
        print("no held-out ids; nothing to report")
        return
    if runtime_online:
        executed = [trajs[i] for i in ids if i in trajs]
        if executed:
            mean_tokens = sum(t["steps"][-1]["cum_tokens"] for t in executed) / len(executed)
            mean_read = sum(len(t["steps"]) for t in executed) / len(executed)
            mean_total = sum(t["n_chunks"] for t in executed) / len(executed)
            early_rate = sum(bool(t.get("stopped_early")) for t in executed) / len(executed)
            print(
                f"runtime execution: {mean_tokens:,.0f} mean tokens | "
                f"{mean_read:.1f}/{mean_total:.1f} mean chunks | "
                f"stopped early {early_rate:.1%}"
            )
    ours, theirs, parsed_idx = [], [], []
    ours_c, theirs_c = [], []          # continuous scores, for graded metrics
    # Raw predictions, kept so the alternate F1 can be computed without rerunning
    # anything. None means the arm produced no answer and is scored 0 either way.
    ours_pred, theirs_pred = [], []
    n_fold_fail = n_lam_fail = 0
    for j, i in enumerate(ids):
        meta = fold_all[i]
        if i in trajs:
            tr = trajs[i]
            t = len(tr["steps"]) if runtime_online else stop_measured(
                tr, theta=th, eps=ep
            )
            ans, _ = step_answer(tr, t)
            s_ours = score_answer(tr, ans)
        else:                          # fold failed: scored 0, exactly like lambda
            ans = None
            s_ours = 0.0
            n_fold_fail += 1
        ours.append(is_correct(meta, s_ours))
        ours_c.append(s_ours)
        ours_pred.append(ans)
        # their run-twice protocol: average the replicates per item, so a single
        # lucky or unlucky run cannot stand in for the baseline
        per_run, per_run_pred = [], []
        for run in lam_runs:
            r = run[i]
            per_run.append(0.0 if r.get("failed")
                           else score_answer(meta, r.get("pred", "")))
            per_run_pred.append(None if r.get("failed") else r.get("pred", ""))
        n_lam_fail += sum(1 for run in lam_runs if run[i].get("failed"))
        s_theirs = sum(per_run) / len(per_run)
        theirs.append(is_correct(meta, s_theirs))
        theirs_c.append(s_theirs)
        theirs_pred.append(per_run_pred)
        if any(not run[i].get("failed") and run[i].get("pred") for run in lam_runs):
            parsed_idx.append(j)
    n = len(ids)
    if runtime_online:
        print(
            f"runtime online stop (frozen config); reporting on {n} held-out ids"
            f" | lambda replicates: {len(lam_runs)}"
        )
    else:
        print(f"tuned theta={th} eps={ep} on dev; reporting on {n} held-out ids"
              f" | lambda replicates: {len(lam_runs)}")
    if n_fold_fail or n_lam_fail:
        print(f"failures scored 0 — fold {n_fold_fail}/{n}, "
              f"lambda {n_lam_fail}/{n * len(lam_runs)} run-items")
    p = mcnemar(ours, theirs)
    lo, hi = bootstrap_diff(ours, theirs)
    print(f"paired n={n} | ours {sum(ours)/n:.1%} vs lambda {sum(theirs)/n:.1%} "
          f"(binary @ {CORRECT_AT_F1 if 'f1' in {str(fold_all[i].get('answer_type','')) for i in ids} else 0.999})")
    print(f"McNemar p={p:.4f}  CI [{lo*100:+.1f}, {hi*100:+.1f}] pts")
    # graded view: the honest headline for a token-F1 benchmark, where binarizing
    # throws away most of the signal
    if any(str(fold_all[i].get("answer_type", "")) == "f1" for i in ids):
        glo, ghi = bootstrap_diff(ours_c, theirs_c)
        print(f"mean F1 [{F1_IMPL}] pooled n={n} | ours {sum(ours_c)/n:.3f} vs lambda "
              f"{sum(theirs_c)/n:.3f}  CI [{glo:+.3f}, {ghi:+.3f}]")
        # The other F1 as a second column, so the choice of metric is visible rather
        # than implicit in a flag someone has to remember was passed.
        other = "rlm" if F1_IMPL == "bag" else "bag"
        alt = F1_IMPLS[other]
        alt_o = [0.0 if p is None else alt(p, fold_all[i]["answer"])
                 for p, i in zip(ours_pred, ids)]
        alt_t = [sum(0.0 if p is None else alt(p, fold_all[i]["answer"])
                     for p in preds) / len(preds)
                 for preds, i in zip(theirs_pred, ids)]
        print(f"mean F1 [{other}] pooled n={n} | ours {sum(alt_o)/n:.3f} vs lambda "
              f"{sum(alt_t)/n:.3f}"
              + ("   (rlm = lambda-RLM set-based; use this one next to their numbers)"
                 if other == "rlm" else ""))
    _macro_by_bucket(ids, fold_all, ours_c, theirs_c)
    # SECONDARY estimand, never the headline. The primary result above scores a
    # failure as 0, which is the honest fixed-budget number: a system that hangs
    # produces no answer. But lambda-RLM's hangs are an infrastructure fault, not a
    # method result, so also report the symmetric complete-case view — questions
    # where EVERY arm returned something. Report both, with n, and say which is which.
    comp = [j for j, i in enumerate(ids)
            if i in trajs and not any(run[i].get("failed") for run in lam_runs)]
    if comp and len(comp) != n:
        co = [ours_c[j] for j in comp]
        ct = [theirs_c[j] for j in comp]
        clo, chi = bootstrap_diff(co, ct)
        print(f"complete-case (secondary) n={len(comp)}/{n} | ours {sum(co)/len(co):.3f} "
              f"vs lambda {sum(ct)/len(ct):.3f}  CI [{clo:+.3f}, {chi:+.3f}]")

    op = [ours[j] for j in parsed_idx]
    tp = [theirs[j] for j in parsed_idx]
    if op:
        p2 = mcnemar(op, tp)
        lo2, hi2 = bootstrap_diff(op, tp)
        print(f"parsed-only n={len(op)}: ours {sum(op)/len(op):.1%} vs "
              f"{sum(tp)/len(tp):.1%}, p={p2:.4f}, CI [{lo2*100:+.1f}, {hi2*100:+.1f}]")


def _macro_by_bucket(ids, fold_all, ours_c, theirs_c):
    """lambda-RLM reports the mean WITHIN each context-length bucket and then the
    unweighted mean of those bucket means (benchmarks/benchmark.py::_avg_row), so
    every length gets equal say. Pooling all questions instead weights by how many
    rows each bucket happens to contain, which on S-NIAH means the 8k bucket counts
    4% instead of 20% and 32k counts 32% instead of 20%. Print both; the macro row
    is the one comparable to their published table."""
    groups = {}
    for j, i in enumerate(ids):
        bucket = fold_all[i].get("bucket")
        if bucket is None:
            return                     # benchmark has no length buckets (lbv2, codeqa)
        groups.setdefault(int(bucket), []).append(j)
    if len(groups) < 2:
        return                         # one bucket: macro and pooled are identical
    print("macro-average over buckets (lambda-RLM protocol):")
    print(f"  {'bucket':>8} {'n':>4} {'ours':>7} {'lambda':>7}")
    o_means, t_means, thin = [], [], []
    for bucket, js in sorted(groups.items()):
        o = sum(ours_c[j] for j in js) / len(js)
        t = sum(theirs_c[j] for j in js) / len(js)
        o_means.append(o)
        t_means.append(t)
        flag = "  <- THIN" if len(js) < 5 else ""
        if len(js) < 5:
            thin.append((bucket, len(js)))
        print(f"  {bucket:>8} {len(js):>4} {o:>7.3f} {t:>7.3f}{flag}")
    n_b = len(o_means)
    # n is the row total, not the bucket count — lambda-RLM's AVG row reports it
    # that way (_avg_row sets n=sum of bin ns) even though the mean is unweighted.
    print(f"  {'MACRO':>8} {len(ids):>4} {sum(o_means)/n_b:>7.3f} {sum(t_means)/n_b:>7.3f}"
          f"   <- unweighted over {n_b} buckets; comparable to lambda-RLM's AVG row")
    # Equal weight per bucket is their protocol, but it is only a stable estimator
    # if every bucket has enough rows to estimate a mean. Held-out halving can leave
    # a bucket with one or two questions, and that single question then carries
    # 1/n_buckets of the headline. Say so rather than printing a confident number.
    if thin:
        detail = ", ".join(f"{b} has n={c}" for b, c in thin)
        print(f"  WARNING: {detail}. Each bucket carries 1/{n_b} of the MACRO row, "
              f"so a bucket this small makes it unstable — report the pooled row, "
              f"widen the buckets, or report MACRO with a per-bucket n column.")


def _first_evidence_chunk(tr):
    """1-based index of the chunk where evidence first appears, or None."""
    starts = tr.get("evidence_char_starts") or []
    if not starts:
        return None
    return min(starts) // int(tr.get("chunk_chars") or 24000) + 1


def cmd_evidence(a):
    """Did the policy stop BEFORE it could have seen the evidence?

    Separates the two failure modes a score alone cannot: stopping too early
    (evidence never read) versus reading the evidence and still answering wrong.
    Only meaningful on browsecomp_plus, where evidence position is known.
    """
    global STABILITY_W
    cfg = load_config(a.config)
    _enable_judge(a, cfg)
    STABILITY_W = int(cfg["stopping"].get("stability_window", 3))
    globals()["ACCUMULATOR_CFG"] = {**ACCUMULATOR_DEFAULTS,
                                    **(cfg.get("accumulator") or {})}
    # The shipped rule's config, so stop_online can replay exactly what runs.
    globals()["ONLINE_STOP_CFG"] = cfg.get("online_stop")
    trajs = [t for t in read_jsonl(a.traj) if t.get("steps")]
    _check_build(trajs, "fold trajectories")
    have = [t for t in trajs if t.get("evidence_char_starts")]
    if not have:
        print("no evidence_char_starts in these trajectories.\n"
              "Rebuild with the current prepare_data.py browsecomp_plus, then rerun run_fold.")
        return
    dev = [t for t in have if is_dev(t["id"])]
    rows = [t for t in have if not is_dev(t["id"])] or have

    th, ep = tune_measured(dev or have, cfg)

    es = [_first_evidence_chunk(t) for t in rows]
    ns = [len(t["steps"]) for t in rows]
    print(f"{len(rows)} questions with known evidence positions "
          f"(tuned theta={th} eps={ep} on {len(dev)} dev)\n")
    print(f"first evidence chunk : min={min(es)} median={sorted(es)[len(es)//2]} max={max(es)}")
    print(f"chunks per question  : min={min(ns)} median={sorted(ns)[len(ns)//2]} max={max(ns)}")
    print(f"evidence depth       : {sum(e/n for e, n in zip(es, ns))/len(es):.2f} "
          f"of the document on average (0.5 = uniformly placed)\n")

    import random as _random
    print(f"{'policy':22s} {'P(stop<ev)':>10s} {'acc|early':>10s} {'acc|late':>9s} "
          f"{'n_early':>8s} {'n_late':>7s} {'overread':>8s} {'acc':>6s} {'regret':>7s} {'savecap':>8s}")
    # Oracle stop = halt AT the first evidence chunk: the earliest any rule could stop
    # having read the evidence. Ceiling for every stopping policy (handoff Sec 5).
    oracle_saved = sum(n - e for e, n in zip(es, ns))
    _oacc = []
    for tr, e in zip(rows, es):
        ans, _ = step_answer(tr, e)
        _oacc.append(score_answer(tr, ans))
    oracle_acc = sum(_oacc) / len(_oacc)
    for name, fn, kw in [("full", stop_full, {}),
                         ("fixed@25%", stop_fixed, {"frac": 0.25}),
                         ("random-stop", stop_random, {"rng": _random.Random(0)}),
                         ("verbalized@80", stop_verbalized, {"v": 80}),
                         ("measured stop (ours)", stop_measured, {"theta": th, "eps": ep}),
                         ("confidence only", stop_measured, {"theta": th, "eps": 99}),
                         ("oracle stop", None, {})]:
        early, late, scs, over, saved = [], [], [], [], 0
        for tr, e, nn in zip(rows, es, ns):
            s = e if fn is None else fn(tr, **kw)
            ans, _ = step_answer(tr, s)
            sc = score_answer(tr, ans)
            scs.append(sc)
            (early if s < e else late).append(sc)
            if s >= e:
                over.append(s - e)
            saved += nn - s
        n = len(rows)
        ae = sum(early) / len(early) if early else float("nan")
        al = sum(late) / len(late) if late else float("nan")
        acc = sum(scs) / n
        regret = oracle_acc - acc
        savecap = (saved / oracle_saved) if oracle_saved else float("nan")
        mo = (sum(over) / len(over)) if over else float("nan")
        print(f"{name:22s} {len(early)/n:10.1%} {ae:10.3f} {al:9.3f} "
              f"{len(early):8d} {len(late):7d} {mo:8.2f} {acc:6.3f} {regret:+7.3f} {savecap:8.1%}")
    print("\nacc|early = accuracy when the policy stopped before the evidence chunk.\n"
          "A high P(stop<ev) with acc|late >> acc|early means the stopping signal is\n"
          "premature, not that the reasoning is weak.\n"
          "overread = mean chunks consumed after the evidence chunk (late stops only).\n"
          "regret = oracle-stop accuracy minus this policy's accuracy (handoff Sec 5).\n"
          "savecap = chunks saved / chunks oracle stopping saves (ceiling = 100%).")


def cmd_grid(a):
    """Assemble macro-averaged paradigm x task cells from whatever results exist."""
    import glob
    from collections import defaultdict
    cells = defaultdict(dict)
    for path in glob.glob(a.pattern.replace("{sys}", "*").replace("{bench}", "*")):
        name = path.split("/")[-1].replace(".jsonl", "")
        recs = dedupe_prefer_success(read_jsonl(path))
        if not recs:
            continue
        if recs[0].get("steps"):     # fold trajectories: use full-execution answer
            scs = []
            for tr in recs:
                ans, _ = step_answer(tr, len(tr["steps"]))
                scs.append(score_answer(tr, ans))
            cells[name]["score"] = sum(scs) / len(scs)
        else:
            scs = []
            for r in recs:
                pred = r.get("pred", r.get("pred_corrected", ""))
                fake = {"task_shape": r["task_shape"], "answer": r["answer"],
                        "answer_type": r.get("answer_type", "")}
                scs.append(0.0 if r.get("failed") else score_answer(fake, pred))
            cells[name]["score"] = sum(scs) / len(scs)
        cells[name]["n"] = len(recs)
    for name, c in sorted(cells.items()):
        print(f"{name:40s} n={c['n']:4d}  score={c['score']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("policies")
    p1.add_argument("--traj", required=True)
    p1.add_argument("--config", default="config.yaml")
    p1.add_argument("--null-drafts", default=None,
                    help="harvest_null_drafts.py output; enables the open-task "
                         "prior-correction ablation row")
    p1.add_argument("--correct-at", type=float, default=0.999)
    p1.add_argument("--judge-official", action="store_true",
                    help="use the official BrowseComp-Plus evaluator sampling "
                         "(temp 0.7, top_p 0.8, top_k 20, 4096 tokens) instead of "
                         "deterministic decoding")
    p1.add_argument("--judge", action="store_true",
                    help="grade answer_type=string with the BrowseComp-Plus semantic judge")
    p1.add_argument("--f1", choices=["bag", "rlm"], default="bag",
                    help="token-F1 used for answer_type=f1: bag (this repo) or "
                         "rlm (lambda-RLM set-based, required to compare to their numbers)")
    p2 = sub.add_parser("paired")
    p2.add_argument("--fold", required=True)
    p2.add_argument("--lam", required=True, nargs="+",
                    help="one path per lambda replicate; averaged per item "
                         "(their run-twice protocol)")
    p2.add_argument("--config", default="config.yaml")
    p2.add_argument("--correct-at", type=float, default=0.999)
    p2.add_argument("--judge-official", action="store_true")
    p2.add_argument("--judge", action="store_true")
    p2.add_argument("--f1", choices=["bag", "rlm"], default="bag",
                    help="token-F1 used for answer_type=f1: bag (this repo) or "
                         "rlm (lambda-RLM set-based, required to compare to their numbers)")
    p3 = sub.add_parser("grid")
    p3.add_argument("--pattern", default="results/{sys}_{bench}.jsonl")
    p4 = sub.add_parser("evidence")
    p4.add_argument("--traj", required=True)
    p4.add_argument("--config", default="config.yaml")
    p4.add_argument("--judge-official", action="store_true")
    p4.add_argument("--judge", action="store_true")
    p4.add_argument("--f1", choices=["bag", "rlm"], default="bag",
                    help="token-F1 used for answer_type=f1: bag (this repo) or "
                         "rlm (lambda-RLM set-based, required to compare to their numbers)")
    a = ap.parse_args()
    CORRECT_AT_F1 = getattr(a, "correct_at", 0.999)   # f1 tasks only; see is_correct
    F1_IMPL = getattr(a, "f1", "bag")                 # f1 tasks only; see score_answer
    {"policies": cmd_policies, "paired": cmd_paired, "grid": cmd_grid,
     "evidence": cmd_evidence}[a.cmd](a)
