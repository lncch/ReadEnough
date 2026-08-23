# Third-Party Notices

This repository incorporates code and prompt text from the projects below.
lambda-RLM and BrowseComp-Plus are MIT-licensed; NVIDIA/RULER is Apache-2.0.
Their notices are reproduced as those licenses require. Where a function was ported, it was ported deliberately unchanged —
including behaviour we would otherwise call a bug — because the only purpose of
the port is to make our numbers comparable to theirs. Those places are marked in
the source and listed here.

---

## lambda-RLM

https://github.com/lambda-calculus-LLM/lambda-RLM — MIT License,
Copyright (c) 2026 Lambda-RLM Contributors.

Ported from `benchmarks/benchmark.py`:

| Ours | Theirs | Note |
|---|---|---|
| `common.rlm_norm`, `common.rlm_f1` | `_norm`, `_f1` | Bug-for-bug. The overlap is over sets, not bags, so a prediction identical to the gold scores below 1.0 whenever the gold repeats a token. Selected by `analyze.py --f1 rlm`. |
| `analyze._macro_by_bucket` | `_avg_row` | Mean within each length bucket, then the unweighted mean of those means. |
| `browsecomp_plus_data._bcp_bucket` | `assign_bin` | Nearest power-of-two bucket, boundaries at 2^(e+0.5). Independently written, verified equivalent over the full range. |

lambda-RLM itself adapts the upstream RLM repository
(https://github.com/alexzhang13/rlm, MIT). See that project's
`THIRD_PARTY_NOTICES.md`.

## BrowseComp-Plus

https://github.com/texttron/BrowseComp-Plus and the `Tevatron/browsecomp-plus`
dataset — MIT License.

`common.GRADER_TEMPLATE` is the official grader prompt, reproduced verbatim from
`scripts_evaluation/evaluate_run.py`. Their evaluator judges semantic
equivalence with an LLM rather than string overlap, so a string-matching score is
not a BrowseComp-Plus score; `analyze.py --judge` selects the official path.

The dataset obfuscates queries and answers by XOR against a published canary
string, to reduce the chance of the benchmark being absorbed into training data.
`browsecomp_plus_data` decrypts locally, which is the documented intended use.
**Decrypted content must not be committed.** `data/` and `results/` are
gitignored for this reason, the judge cache stores only hashes and scores, and no
decrypted text has ever been committed to this repository's history.

## RULER

https://github.com/NVIDIA/RULER — Apache License 2.0, Copyright (c) 2024 NVIDIA
CORPORATION. A copy of the license is at
http://www.apache.org/licenses/LICENSE-2.0.

`ruler_niah_data.py` is a port of `scripts/data/synthetic/niah.py` for the
`niah_single_1` configuration (`scripts/synthetic.yaml`), and `analyze.py`'s
`answer_type == "substring"` branch reproduces `string_match_all` from
`scripts/eval/synthetic/constants.py`. Modified from the original: the port
draws its keys from local word lists rather than the `wonderwords` package,
sizes the sequence budget with a characters-per-token estimate rather than a
real tokenizer, and splits RULER's single prompt string into the separate
`context` / `question` fields this repository's runners expect. The needle text,
noise haystack, singularized template, insertion range and answer reserve follow
upstream.

## Sequential-NIAH

https://github.com/miraclefish/Sequential-NIAH-Benchmark. No longer used: `sniah`
was this benchmark until 2026-08-10 and is now RULER `niah_single_1`, which is
the task the RLM paper defines. Nothing from it is downloaded or redistributed
here. Retained as a note because results produced before that date scored it with
lambda-RLM's token F1, which is not the metric its authors define — theirs is
order-sensitive. Any such number must be called "S-NIAH, lambda-RLM compatible
F1", never "the Sequential-NIAH metric".
