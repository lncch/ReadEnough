#!/usr/bin/env python3
"""Harvest question-only drafts, so prior correction can be ablated on OPEN tasks.

run_fold.py computes the question-only baseline ONLY for mcq (`shape == "mcq" and
STOP["use_prior_correction"]`), so on S-NIAH/OOLONG there is no baseline recorded and
correction is a no-op by construction -- "with" and "without" print identical tables.
This adds the missing half at one call per question instead of re-running the fold:
the recorded trajectories already hold every step's draft.

The probe template, the max_tokens, and the draft normalization are imported from /
copied out of run_fold.py verbatim, so a null draft is comparable to a step draft. If
they ever diverge, the ablation silently measures formatting instead of priors.

  python harvest_null_drafts.py --data data/sniah_n250.jsonl \
      --out results/null_drafts_sniah_n250.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import append_jsonl, chat, load_config, make_client, read_jsonl, resume_ids, usage
from run_fold import PROBE_OPEN, normalize_draft, qblock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--workers", type=int, default=0, help="0 = use fold.workers")
    a = ap.parse_args()

    cfg = load_config(a.config)
    model = cfg["server"]["model"]
    workers = a.workers or int(cfg["fold"]["workers"])
    rows = [r for r in read_jsonl(a.data) if r["task_shape"] != "mcq"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = resume_ids(a.out)
    rows = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(rows)} to harvest ({model}, {workers} workers)")

    client = make_client(cfg)
    lock = threading.Lock()

    def work(row):
        t0 = time.time()
        # notes="(no notes yet)" is the exact string run_fold.py uses for the mcq
        # baseline call, so both shapes ask the same question: what would you answer
        # having read nothing?
        r = chat(client, model, "",
                 PROBE_OPEN.format(qblock=qblock(row), notes="(no notes yet)"),
                 max_tokens=12, logprobs=True)
        txt = (r.choices[0].message.content or "").strip()
        lps = [t.logprob for t in (r.choices[0].logprobs.content or [])] \
            if getattr(r.choices[0], "logprobs", None) else []
        rec = {"id": row["id"], "model": model,
               "null_draft": txt,
               "null_draft_norm": normalize_draft(txt),
               "null_draft_conf": math.exp(sum(lps) / len(lps)) if lps else 0.0,
               "tokens": usage(r), "wall_s": round(time.time() - t0, 1)}
        with lock:
            append_jsonl(a.out, rec)
        return rec

    n_match_gold = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, r): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(rows)}] FAILED {row['id']}: {e}")
                continue
            golds = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
            hit = any(str(g).lower() in rec["null_draft_norm"] for g in golds if str(g))
            n_match_gold += hit
            print(f"[{i}/{len(rows)}] {row['id']} {rec['null_draft'][:40]!r}"
                  f"{'  <- GUESSED THE GOLD' if hit else ''}")

    print(f"\nharvested {len(rows)} null drafts -> {a.out}")
    if n_match_gold:
        # A question-only draft that already contains the gold means the answer was
        # guessable without the document. Those rows cannot support a claim about
        # evidence-timed stopping and should be reported, not averaged in.
        print(f"WARNING: {n_match_gold} null drafts already contain the gold answer "
              f"-- those questions are answerable with no document at all.")


if __name__ == "__main__":
    main()
