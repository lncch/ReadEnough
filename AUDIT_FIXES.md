# Correctness audit — 2026-08-13/14

> **Note for readers of the public release.** This is the working audit log kept
> during development. It refers to internal working copies (`sigma_fold_core`,
> `sufficiency_fold`, `option_leak`) that were consolidated into the single
> codebase in this repository; the fixes below all landed here. It is included
> because the measurement pitfalls it records are the substance of the paper's
> reproducibility section, not because the file structure it describes still
> exists.

Hostile correctness audit of `sigma_fold_core`, with the same fixes mirrored into
`sufficiency_fold` and `option_leak` where they apply. 23 verified bugs fixed
across 6 commits. Several were found or confirmed by an independent Codex review
that did not share this session's reasoning.

Scope note: `sufficiency_fold` and `option_leak` are **not git repositories**, so
their mirrored changes are working-tree only. Only `sigma_fold_core` is committed.

**Which fixes move a published number**

| fix | moves a number? |
|---|---|
| #13 `numeric_exact` int gold | yes, if any benchmark used int golds — scored everything 0 |
| #16 prior-correction ablation | yes, that row only: −3 to +3 questions across 9 files |
| #18/#19 grader parse errors | yes, if any verdict was ever unreadable |
| #8 `extract_letter` | no — logged λ MCQ rows are bare letters (checked all 21 files) |
| #22 online vs offline rule | no published runtime number; the offline table was never the shipped system |
| everything else | no |

---

## 1. Fabricated probabilities (`f1f128f`)

The probe renormalized A–D over the returned top-k logprobs and substituted a
hardcoded `1e-9` for any letter the server never scored. On unconstrained probes
that fired on **53.9% of logged 14B steps**, 9.9% carrying three invented letters.

1. **`posterior_from_logprobs` raises `ProbeInvalid`** instead of flooring.
2. **…and instead of returning a uniform 0.25 posterior** when the response
   carries no logprobs at all. `"(A)"` and `"**A**"` failed the `startswith` text
   fallback and became a flat distribution counted as a measurement.
3. **The null/baseline probe was unchecked.** `run_fold.py:201` called the
   unvalidated path, so prior correction divided by an unvalidated denominator.
   Strictness now lives in the function, not at each call site.
4. **`chat()` alternates the constraint key** `guided_choice` ↔
   `structured_outputs={"choice": [...]}`. vLLM ≥0.11 removed the first; without
   this the probe silently stops being constrained on upgrade. The constraint is
   never dropped.
5. Hygiene: dead `rng = random.Random(0)`; `THIRD_PARTY_NOTICES.md` restored (MIT
   for lambda-RLM and BrowseComp-Plus, Apache-2.0 for NVIDIA/RULER);
   `benchmark_data/` recorded in git.

**Measured on IBEX job 50440458**, 40 questions per arm, 355 steps each:

```
file                     steps   any floored   3 floored   mean/step
arm_sigma_legacy.jsonl     355        14.6%        2.8%        0.26
arm_sigma.jsonl            355         0.0%        0.0%        0.00
```

---

## 2. `ProbeInvalid` was swallowed and scored 0 (`c91b9c4`)

6. `run_fold.py`'s worker catches `Exception` broadly and writes
   `failed: true, steps: []`; `analyze.py` scores those **0**. A server that
   stopped applying the constraint would have produced 150 failed records and
   reported σ-fold at **0.000** against a healthy λ-RLM — an instrument fault
   published as a method result, after burning a full allocation.

   `ProbeInvalid` now propagates out of the worker and aborts with the cause
   named. Every other exception still becomes a durable failed record, which is
   what keeps the arms symmetric. `--out` resumes.

   In `sufficiency_fold` the sufficiency probe keeps its own inner handler
   (`sufficiency_valid=False`), so only the MCQ posterior and baseline probes abort.

   Known limit: `Executor.__exit__` calls `shutdown(wait=True)` and
   `cancel_futures` only drops *queued* work, so the abort waits for in-flight
   questions. Measured at 0.65 s in a 3-worker harness; on a broken server those
   questions fail fast.

---

## 3. Audit round 1 (`859faf7`)

7. **Constraint verification was circular.** A complete set of A–D logprobs does
   **not** prove constrained decoding applied — an unconstrained `top_logprobs=20`
   usually contains all four letters anyway, so the completeness check passes and
   the run writes plausible posteriors built from unconstrained scores. Codex
   reproduced it: `{A:.597, B:.268, C:.099, D:.036}`, indistinguishable
   downstream. Added `verify_constrained_decoding()`, which asks for one of two
   sentinel strings no model emits unprompted, wired into both runners before any
   work starts.

8. **`extract_letter` mis-parsed the baseline's answers, in our favour.** The
   loose `\b([ABCD])\b` scan ran *before* the explicit answer pattern:

   ```
   "Options A and B are wrong; the answer is C"  -> A
   "A) 1990  B) 1991\nAnswer: D"                 -> A
   "The passage discusses A LOT of detail. Answer: B" -> A
   ```

   This parser scores **λ-RLM only** — our MCQ answer is the argmax of a measured
   posterior and is never text-parsed — so each mis-parse cost the baseline a
   question it had answered correctly. Explicit statement now wins.
   **No historical number moves**: all 21 logged λ files have 1-character
   `raw_response` on MCQ rows.

9. **`allow_floor=True` did not reproduce pre-fix numbers** as its docstring
   claimed. The token strip set widened from `").:"` to ``"()[]*\"'`.:,"`` in the
   same commit as the floor guard, and the two interact: under the narrow strip a
   top-k entry tokenized `"(A"` is unmatched, floored, and the **argmax moves**.
   Legacy replay now restores both halves together and is diffed against the real
   pre-fix function pulled out of git.

10. **Retry budget was halved.** Alternating keys gave each 2 of 4 attempts, so
    two transient failures on the supported key could end a call having spent its
    last attempt on the unsupported one. Each key now gets a full budget.

11. **`option_leak` dropped failed questions and exited 0.** A raised exception
    was printed, never written, and the analysis then reported the arm on its
    survivors. The two arms fail on *different* questions (the strict probe can
    raise; `--legacy-probe` cannot raise at all), so this compared a
    survivor-filtered guided arm against a complete legacy arm — corrupting the
    legacy-vs-guided experiment itself. Also `done_ids` counted failed records as
    done, so resume could never retry them. Now: durable failure records, resume
    excludes them, non-zero exit before any comparison, loud warnings in all three
    loaders.

12. **The sbatch preflight was worse than nothing.** It hardcoded `guided_choice`
    (killing a ≥0.11 job that `chat()` would have recovered) and passed whenever
    tokens starting `S` and `I` appeared in the top-20 — which an *unconstrained*
    model answering "SUFFICIENT" satisfies by itself. A false pass on exactly the
    failure it existed to catch. Now calls the shared verifier.

---

## 4. The scoring engine (`0c601c9`)

13. **`numeric_exact` scored every question 0 on an int gold.**
    `re.search(...).group()` is a `str`; JSON numbers load as `int`; `"42" == 42`
    is `False`. Any benchmark with numeric golds read as **total method failure**
    rather than a type mismatch. Now compares `str(gold).strip()`.

14. **Empty substring gold awarded free credit.** `"" in anything` is `True`, so
    gold `["cat", ""]` scored **0.5** on a prediction containing neither; gold
    `[]` raised `ZeroDivisionError`. Both are broken rows and now raise.

15. **`oolong_score` died on an empty gold list** — `all()` is vacuously true on
    `[]`, so it entered the numeric branch and hit `golds[0]` with a bare
    `IndexError` mid-analysis. Now names the broken row.

16. **The "no prior correction" ablation was not one.** `use_correction` reached
    only the *stopper*; `step_answer` corrected unconditionally, so the row
    stopped on raw posteriors and was then **scored** — and had its AUROC/ECE
    computed — on corrected ones. It measured "uncorrected stopping, corrected
    readout". This matters because prior correction is the live dispute
    (`PAPER_UPDATE_v5 §1.3` vs `OVERNIGHT_FINDINGS §0`) and that row is evidence in it.

    Measured across 9 logged trajectory files:

    ```
    traj_32b     n=150   reported 0.320 -> true 0.327   | shipped 0.340
    traj_32b_0   n= 50   reported 0.340 -> true 0.400   | shipped 0.380
    traj_32b_2   n= 50   reported 0.300 -> true 0.240   | shipped 0.360
    trajectories n=151   reported 0.291 -> true 0.305   | shipped 0.331
    ```

    −3 to +3 questions, direction mixed, still below the shipped corrected method
    on 8 of 9 files. **No conclusion flips.**

17. **`step_answer` silently accepted a missing baseline posterior.** Skipping
    correction there would make an uncorrected run look corrected — again, the
    exact question the dispute turns on. Now raises.

---

## 5. The BrowseComp grader (`fd26500`)

The grader decides correct/incorrect for an entire benchmark arm, so its
malfunctions are indistinguishable from the system under test being wrong.

18. **`parse_error` was recorded in two places and consulted in none.** An
    unreadable verdict arrived at `score_answer` as `correct=False` and scored
    `0.0` — a grader malfunction charged to the arm. The two arms produce
    different response styles (32-token drafts vs long prose), so those
    malfunctions are not guaranteed to fall symmetrically. Now raises
    `JudgeParseError`.

19. **Same bug in the second judge's headline.** `accuracy` divided by a
    denominator including parse errors while `parse_errors` sat in the same JSON,
    reported and never subtracted. Added `accuracy_gradeable` + `n_gradeable` +
    a warning; the original field is unchanged (that would be methodology).

20. **`correct:` matched inside `incorrect:`.** No word boundary, so a grader
    writing *"the response is incorrect: no doubt"* parsed as a **clean verdict of
    no**, and *"incorrect: yes"* would have parsed as a clean **yes** — an
    inverted verdict reported as a successful parse. `\b` fixes it: "in" and
    "correct" are both word characters, so no boundary exists between them.

21. **The cache key omitted the grader prompt.** Editing
    `browsecomp_plus_grader_prompt.txt` silently reused every verdict produced by
    the old prompt. Key now includes its hash.

---

## 6. The online rule is the shipped rule (`5e565b0`)

22. **Offline and runtime were different rules**, and had drifted far:

    | gate | runtime `online_stop_decision` | offline `stop_measured` |
    |---|---|---|
    | peak ≥ θ | θ = **0.95** | θ from grid |
    | margin ≥ 0.20 | **yes** | **absent** |
    | argmax stable across window | **yes** | **absent** |
    | mean JSD ≤ ε | ε = 0.02 | ε from grid |
    | min_chunks | **yes** | **absent** |
    | window | `max(5, ceil(0.33·n_chunks))` per question | fixed `stability_window: 3` |

    Measured on the runtime-stopped browsecomp files, `stop_measured(0.9, 0.02)`
    fires **952 chunks earlier** than runtime on the 1k arm and agrees on **1
    question in 50** (10-doc arm: 4.9 chunks earlier, agrees on 8 of 30). The
    offline policy table was describing a system nobody runs.

    `analyze.py` now **imports** `online_stop_decision` from `run_fold` rather
    than restating it, so the two cannot drift again, and adds `stop_online()`
    which replays it step by step including the `window_fraction` override.
    Reported as **"ONLINE rule (shipped)"** alongside the instruments.

23. **`theta_grid` capped at 0.9 while the deployed θ is 0.95** — the tuner could
    not select the operating point the system actually runs, so "θ tuned on dev"
    never described the shipped rule. Grid extended to `[…, 0.9, 0.95, 0.99]`.

**Validation:** `test_online_replay.py` replays each question with its own
recorded `online_stop_config` and reproduces the runtime stop step on
**110/110** trajectories across 3 files.

---

## 7. Legacy vs guided under the shipped rule

Job 50440458, 40 questions per arm, replayed through `stop_online` at
θ=0.95 / ε=0.02 / margin=0.20 / window=5:

```
arm       n  stop step  of chunks    acc   tokens   full acc  full tok
legacy   40       7.28       8.88  0.300   59,384      0.325    73,488
guided   40       7.42       8.88  0.325   61,446      0.325    73,488

stop step differs on 1/40   answers differ on 1/40   tokens -3.4%
```

The arms nearly coincide under the shipped rule, and the reason matters: raw peak
confidence exceeds 0.999 on ~37% of steps in **both** arms, so the model is
already saturated on its own and the floor's extra inflation rarely decides
whether θ=0.95 is crossed. The offline sweep saw a gap only at θ=0.99/0.995,
above the deployed point.

Where the fix bites is calibration, which is what it was always about:

```
          ECE (corrected peak)    AUROC
legacy           0.609            0.613
guided           0.574            0.641
```

Better on both. Modest at n=40 — but ECE and AUROC are the only quantities the
fabricated mass could ever have moved, and they moved the right way.

Deployed operating point: **0.325 at 61,446 tokens vs full read 0.325 at 73,488**
— same accuracy, 16% fewer tokens. (This differs from the job's own
`full read acc=0.300` because prior correction is applied here and not in that
per-step curve; +2.5pp from correction, not a data discrepancy.)

Token accounting: fold cost through the stop step plus the probe the gate reads at
every step. The one-off null probe is not tokenised per-step in these files; it is
identical in both arms and cancels.

---

## Verified correct — no change needed

- **`auroc`**: 0/300 mismatches against brute-force Mann-Whitney including ties.
- **`mcnemar`**: 0/143 mismatches against `scipy.stats.binomtest` exact.
- **`bootstrap_diff`**: coverage 0.945 / 0.955 / 0.958 at this project's operating
  points. Undercovers to 0.917 only at p≈0.02, far below any observed accuracy.
- **`is_dev`**: 51.4/48.6 split, deterministic, disjoint. `cmd_paired` and
  `cmd_policies` both tune on dev and report on test. **No train/test contamination.**
- **λ-RLM timeout handling**: failures are counted, printed, and a symmetric
  complete-case secondary is reported over questions where *both* arms answered
  (`analyze.py:557`). An earlier claim that this was an unfixed bias was wrong.
- **`benchmark_data/sniah_data.py`**: validates row shape at construction
  (`len(outputs) != 1` raises; question/context split enforced).

## Remaining risks — not changed

- **The offline `stop_measured` rows describe an instrument, not the deployed
  system.** Any token-savings or accuracy number taken from "measured stop (ours)"
  is not σ-fold's deployed number; on the 1k arm it is not close. Quote the
  **ONLINE rule (shipped)** row.
- **Aborting on the first `ProbeInvalid` may be too aggressive** (Codex's #4). One
  bad response does not prove a systemic fault. The preflight now catches the
  systemic case up front, which makes a mid-run raise genuinely anomalous. The
  principled fix — an instrument-invalid state that analysis *refuses to score*
  rather than scoring 0 — is a change to the failure taxonomy, so it is flagged,
  not made.
- **`prior_corrected` floors its denominator at `1e-6`** (`common.py:175`). A
  genuinely measured baseline below that has its correction silently capped.
  Changing it moves published numbers.
- **ε is compared against JSD (≤0.693 nats) on MCQ and `1−F1` (≤1.0) on open
  tasks**, despite the comment claiming they mean the same thing. Different
  ranges. Experimental design, not an implementation bug.
- **`accumulator_stop` and `mcnemar` `zip` unequal-length lists** without checking.
- **Five sibling trees still carry the full `1e-9` floor**: `sigma_fold_unified`,
  `sigma_fold`, `sigma_fold1`, `sigma_fold_original`, `lambda-RLM_E1`. Each has its
  own `common.py`, so nothing cross-contaminates — but any of them still being run
  produces fabricated posteriors.
- **`policy_tokens`** charges the one-off null probe to step-1 policies only.

## Tests

```
python3 test_probe.py                 # floor unreachable; legacy replay == f1f128f^ (10 cases)
python3 test_extract_letter.py        # 17 cases + choices-text fallback
python3 test_constraint_preflight.py  # ignored constraint, >=0.11 server, both keys rejected
python3 test_scoring.py               # substring, numeric_exact, oolong, ablation, stats
python3 test_judge.py                 # verdict parsing, incorrect:/correct:, cache key
python3 test_online_replay.py         # 110/110 runtime stop steps reproduced
```

All six pass. `test_online_replay.py` skips cleanly where the runtime-stopped
trajectory files are not present.

## Commits

```
5e565b0  Make the ONLINE rule the reported rule; replay it instead of restating it
fd26500  Audit round 3: the BrowseComp grader
0c601c9  Audit round 2: scoring engine, prior-correction ablation, gold validation
859faf7  Audit fixes: prove the constraint, fix the baseline parser, legacy replay
c91b9c4  Abort the run on ProbeInvalid instead of scoring every question 0
f1f128f  Make the fabricated-probability floor unreachable; audit fixes
```
