#!/usr/bin/env python3
"""Chunk-order ablation: permute a benchmark's chunks, keeping every id and answer.

Tests whether the stopping rule tracks WHERE THE EVIDENCE IS or merely HOW FAR IT HAS
READ. Shuffling moves the evidence to a new position without changing its content, so a
rule that tracks evidence keeps its timing and a rule riding a read-depth prior loses it.

The cut must match run_fold.py exactly (fixed-width slices of fold.chunk_chars,
run_fold.py:161), otherwise this splits needles instead of permuting chunks and the
ablation measures document corruption. A needle that straddles a chunk boundary CANNOT
survive any permutation -- those rows are excluded and their ids written to
<out>.excluded.txt so the same ids can be dropped from the unshuffled arm and the two
remain paired.

  python shuffle_chunks.py --data data/sniah_n250.jsonl \
      --out data/sniah_n250_shuf.jsonl --seed 0
"""
import argparse
import json
import random
from pathlib import Path

from common import load_config, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = load_config(a.config)
    cc = int(cfg["fold"]["chunk_chars"])
    rows = read_jsonl(a.data)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    kept, excluded, single = [], [], 0
    for row in rows:
        ctx = row["context"]
        chunks = [ctx[i:i + cc] for i in range(0, len(ctx), cc)]
        if len(chunks) < 2:
            # one chunk: nothing to permute. Keeping it unchanged is correct -- it is
            # the same document in both arms, not a silent drop.
            single += 1
            kept.append({**row, "shuffle_perm": [0], "shuffle_seed": a.seed})
            continue

        # Deterministic per row, so reruns reproduce and one id's permutation does not
        # depend on how many rows preceded it in the file.
        rng = random.Random(f"{a.seed}:{row['id']}")
        perm = list(range(len(chunks)))
        rng.shuffle(perm)
        new_ctx = "".join(chunks[i] for i in perm)

        golds = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
        lost = [str(g) for g in golds if str(g) and str(g) not in new_ctx]
        if lost:
            # Present before, absent after => it spanned a cut. Scoring this row would
            # charge the method for a question whose answer we deleted.
            excluded.append(row["id"])
            continue

        kept.append({**row, "context": new_ctx,
                     "shuffle_perm": perm, "shuffle_seed": a.seed})

    with Path(a.out).open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if excluded:
        ex = a.out + ".excluded.txt"
        Path(ex).write_text("\n".join(excluded) + "\n", encoding="utf-8")
        print(f"EXCLUDED {len(excluded)} rows whose answer straddled a chunk boundary "
              f"-> {ex}\n  Drop these ids from the unshuffled arm too, or the two arms "
              f"are not paired.")
    print(f"wrote {len(kept)}/{len(rows)} rows to {a.out} "
          f"(chunk_chars={cc:,}, seed={a.seed}, {single} single-chunk rows unchanged)")


if __name__ == "__main__":
    main()
