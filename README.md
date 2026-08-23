# ReadEnough: Training-Free Early Stopping for Long-Context Reading
**Authors:** <!-- TBD: final author list --> Anonymous et al.

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-TBD-b31b1b)](https://arxiv.org/abs/TBD)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

<div align="center">
  <img src="figures/fig5_context_length.png" width="900">
  <p><em>Accuracy against document length on S-NIAH (Qwen3-14B, held-out questions). Inside the context window a single call ties everything. Beyond it, single-call reading collapses in proportion to the fraction of the document it can see (0.238 at 128K), while ReadEnough retains 0.86-0.93 at a fraction of exhaustive reading's cost.</em></p>
</div>

---

## Highlights
- **Stopping is a measurement, not a capability to be trained.** Every published stopping signal for long-context reading is learned: activation probes fit on labeled evidence spans, or RL-trained exit gates. ReadEnough reads the frozen model's own answer distribution after each chunk and halts when the belief is **confident and has stopped moving**.
- **Measured beats asked, consistently.** The common training-free alternative -- *asking* the model whether it has read enough -- is erratic: 8-58% premature stops across models, unrelated to model capability. The measured signal stays in a 0-12.5% band on the same trajectories.
- **No training, no labels, no dev set, no tuning.** One fixed operating point (`theta=0.995, eps=0.05, w=3`), selected leave-one-model-out, applied unchanged to five models from two families. Fixed constants *beat* per-model tuning (0.925 vs 0.892 mean accuracy).
- **The stopping decision is evaluated, not assumed.** Needle benchmarks expose the evidence position by construction, which yields for free the labels that latent methods train on. We use them only to *evaluate*: premature-stop rate, over-read, regret, and savings capture against an oracle ceiling.
- **Calibrated confidence at the stop** (ECE 0.052), because the signal *is* the answer distribution -- something no trained gate or probe provides.
- **Black-box.** Needs only top-`k` log probabilities. No activations, no training access, no architecture changes.

---

## Method

After every chunk the reader issues one short probe on the running notes and reads a belief `b_t` -- an answer posterior for multiple choice, a draft answer for open-ended tasks. It stops at the first step passing **both** tests:

```
confidence(b_t) >= theta        AND        mean divergence over the last w steps <= eps
```

The confidence test alone fires on transient spikes; the stability test alone cannot tell a settled belief from a settled *wrong* belief. Together they are load-bearing: removing stability costs 0.108 mean accuracy across five models (+0.333 on Gemma-3-27B).

<div align="center">
  <img src="figures/fig2_oracle_scatter.png" width="620">
  <p><em>Where each policy stopped against where the evidence actually is. Points below the diagonal stopped before the evidence could have been read.</em></p>
</div>

> **Figures are generated, not committed.** Run the `make_figures.py` commands under [Figures](#figures) to populate `figures/`.

---

## Results

**Oracle-referenced stopping** — S-NIAH, Qwen3-14B, 115 held-out questions. `P(stop<ev)` is the fraction halting *before* the chunk containing the answer.

| Stopping signal | P(stop<ev) ↓ | Over-read | Acc | Regret | Savings capture |
|---|---|---|---|---|---|
| fixed @25% | 59.1% | 0.60 | 0.409 | +0.583 | — |
| random stop | 32.2% | 2.15 | 0.678 | +0.313 | — |
| verbalized gate (*asked*) | 9.6% | 0.00 | 0.904 | +0.087 | — |
| confidence test only | 7.0% | 0.01 | 0.922 | +0.070 | — |
| **ReadEnough (*measured*)** | **4.3%** | 1.35 | **0.948** | **+0.043** | **79.3%** |
| full reading | 0.0% | 4.00 | 0.991 | +0.000 | 0.0% |
| oracle stop | 0.0% | 0.00 | 0.991 | +0.000 | 100.0% |

Savings capture is only meaningful alongside the premature rate — a policy can "save" by stopping illegally early, so it is left blank for policies that do.

**Every error is a timing error.** For every policy, accuracy conditioned on stopping *after* the evidence equals full-reading accuracy, and accuracy before it is 0. Early stopping's entire failure mode here is *when*, not whether the model can answer.

**One fixed operating point, five models, two families** (`n=24` held-out per model):

| Model | ReadEnough acc | premature | asked acc | asked premature |
|---|---|---|---|---|
| Qwen2.5-7B | 0.875 | 12.5% | 0.500 | 50.0% |
| Qwen3-14B | 0.958 | 4.2% | 0.917 | 8.3% |
| Qwen3-32B | **1.000** | **0.0%** | 0.500 | 50.0% |
| Gemma-3-12B | 0.917 | 4.2% | 0.417 | 58.3% |
| Gemma-3-27B | 0.875 | 12.5% | 0.750 | 25.0% |
| **mean** | **0.925** | **6.7%** | 0.617 | 38.3% |

The claim is **consistency**, not a sweep: you cannot predict in advance which deployment will be the one where an asked gate fails.

---

## Prerequisites
- Python **3.10+** (results produced on 3.13.7)
- A CUDA GPU able to serve your chosen model (**A100 80GB** for 14B–32B)
- `conda` or `pip`

## Installation

```bash
git clone https://github.com/<user>/ReadEnough.git
cd ReadEnough
pip install -r requirements.txt
pip install vllm          # serving box only; CUDA-only, pin to your driver
```

Generate the no-think chat template from the tokenizer of the model you serve (a
committed `qwen3_nothink.jinja` is included for Qwen3):

```bash
python -c "from pathlib import Path; from transformers import AutoTokenizer; Path('qwen3_nothink.jinja').write_text(AutoTokenizer.from_pretrained('Qwen/Qwen3-14B').chat_template.replace('{%- if enable_thinking is defined and enable_thinking is false %}', '{%- if true %}'))"
```

Then edit `config.yaml` — at minimum `server.base_url`, `server.model`, and `server.cache_dir`.

---

## Serving

`--max-logprobs 25` is **required**: the probe reads top-`k` token log probabilities, and the server silently returns fewer without it.

```bash
MODEL=Qwen/Qwen3-14B PORT=8001 CACHE=/path/to/hf_cache bash serve_vllm.sh
```

---

## Reproducing the headline result

**1. Build the data.** S-NIAH is RULER's single needle-in-a-haystack, 50 instances per length bucket across {8K, 16K, 32K, 64K, 128K} tokens.

```bash
python prepare_data.py sniah
```

**2. Record full trajectories.** `--rule none` reads every chunk and logs the belief at each step, so every stopping policy can be replayed offline from one run. This is what makes all comparisons paired by construction.

```bash
python run_fold.py --data data/sniah.jsonl --out results/traj_sniah_14b.jsonl \
  --rule none --record-verbalized --record-gate --workers 8
```

**3. Attach oracle labels.** The needle contains the gold answer, so its character offset *is* the evidence position — recovered post-hoc, never seen by the method.

```bash
python add_oracle_labels.py results/traj_sniah_14b.jsonl data/sniah.jsonl
```

**4. Score.** `policies` prints the signal comparison and the theta/eps sensitivity grid; `evidence` prints the oracle table.

```bash
python analyze.py policies --traj results/traj_sniah_14b.jsonl
python analyze.py evidence --traj results/traj_sniah_14b.jsonl
```

To reproduce the paper's tuning-free setting exactly, pin the grids to the fixed
operating point in `config.yaml`:

```yaml
stopping:
  theta_grid: [0.995]
  eps_grid: [0.05]
```

---

## Baselines

All in-fold baselines (full reading, fixed fractions, random, the verbalized
*asked* gate, confidence-only, accumulator) are replayed from the same
trajectories by `analyze.py` — no extra runs needed. Two system-level baselines
run separately:

```bash
# single-call direct reading; cap must exceed the model window to be fair
python run_direct.py --data data/sniah.jsonl --out results/direct_sniah.jsonl --cap_chars 150000

# lambda-RLM (clone the baseline first; see config.lambda_rlm.repo_path)
python run_lambda.py --data data/sniah.jsonl --out results/lambda_sniah.jsonl --workers 4
python analyze.py paired --fold results/traj_sniah_14b.jsonl --lam results/lambda_sniah.jsonl
```

---

## Ablations

```bash
# chunk-order shuffle: does timing track the EVIDENCE or just read depth?
python shuffle_chunks.py --data data/sniah.jsonl --out data/sniah_shuf.jsonl --seed 0
# then re-run steps 2-4 above against the shuffled build
# (pass the SHUFFLED data file to add_oracle_labels.py -- the needle moved)

# prior correction on open-ended tasks: harvest question-only drafts, then replay
python harvest_null_drafts.py --data data/sniah.jsonl --out results/null_drafts.jsonl
python analyze.py policies --traj results/traj_sniah_14b.jsonl --null-drafts results/null_drafts.jsonl
```

## Figures

```bash
python make_figures.py buckets --traj results/traj_sniah_14b.jsonl --direct results/direct_sniah.jsonl
python make_figures.py scatter --traj results/traj_sniah_14b.jsonl
python make_figures.py belief  --traj results/traj_lbv2_14b.jsonl     # needs an MCQ build
python make_figures.py degrade --traj results/traj_sniah_7b.jsonl:Qwen2.5-7B \
                                      results/traj_sniah_14b.jsonl:Qwen3-14B \
                                      results/traj_sniah_32b.jsonl:Qwen3-32B
```

Every figure imports its policies, scoring and tuning from `analyze.py`, so a
figure cannot silently disagree with a table. (An earlier version re-implemented
them and drifted — see `AUDIT_FIXES.md`.)

---

## Configuration

### Core

| Key | Description | Default |
|---|---|---|
| `server.base_url` | vLLM OpenAI-compatible endpoint | `http://127.0.0.1:8001/v1` |
| `server.model` | Model id, stamped into every record | `Qwen/Qwen3-14B` |
| `fold.chunk_chars` | Characters per chunk | `24000` |
| `fold.notes_chars` | Running-notes cap | `6000` |
| `fold.workers` | Concurrent questions | `8` |
| `stopping.theta_grid` | Confidence grid; pin to `[0.995]` for the paper setting | 13 values |
| `stopping.eps_grid` | Stability grid; pin to `[0.05]` | `[0.005 … 0.05]` |
| `stopping.stability_window` | `w` | `3` |
| `stopping.tolerance` | Dev objective: fewest tokens within this of best score | `0.02` |
| `online_stop.rule` | `none` (record) \| `windowed` (deploy) \| `light` (ablation) | `none` |

### `run_fold.py`

| Flag | Description |
|---|---|
| `--rule {none,windowed,light}` | Override the config's stopping rule |
| `--record-verbalized` | Log the numeric *asked*-confidence (needed for the asked-gate row) |
| `--record-gate` | Log the binary sufficiency gate |
| `--no-prior-correction` | Disable prior correction (MCQ only) |
| `--limit N` / `--workers N` | Subset / concurrency |

---

## Notes on measurement

Four classes of silent error moved numbers materially during development; the
pipeline now guards against each, and `AUDIT_FIXES.md` documents them:

1. **Fabricated posteriors** — unconstrained MCQ probes invented or floored letters on 54% of logged steps. Probes are now constrained to the option set.
2. **Tuner degeneracy** — a score-maximizing objective selects "never stop" whenever full reading is perfect, which is exactly when stopping matters. The objective is cost-minimizing within an accuracy tolerance.
3. **Lumped token accounting** — charging every policy for every probe type biases comparisons toward heavier policies. Costs are now split per policy.
4. **Unstamped provenance** — records without a `model` field once produced a false counter-example to the central claim. Every record now stamps model and endpoint; unstamped files are uncitable.

Run the test suite:

```bash
python test_scoring.py && python test_extract_letter.py && python test_constraint_preflight.py
```

---

## Citation

```bibtex
@misc{readenough2026,
  title  = {ReadEnough: Training-Free Early Stopping for Long-Context Reading},
  author = {TBD},
  year   = {2026},
  eprint = {TBD},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
