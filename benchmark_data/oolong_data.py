from __future__ import annotations

import json
import math
import os
from collections import defaultdict

from .data_utils import balanced_quota, output_path


def oolong(cfg):
    os.environ.setdefault("HF_HOME", cfg["server"]["cache_dir"])
    from datasets import load_dataset

    config = cfg["benchmarks"]["oolong"]
    buckets = cfg["benchmarks"]["buckets_tokens"]
    dataset = load_dataset(
        "oolongbench/oolong-synth",
        split=config["split"],
        streaming=True,
        cache_dir=cfg["server"]["cache_dir"],
    )
    # Streaming source with no known end, so collection needs its own ceiling.
    per_bucket = math.ceil(config["n"] / len(buckets))
    kept = defaultdict(list)
    for row in dataset:
        if row["dataset"] != config["subset"]:
            continue
        context_length = row["context_len"]
        target = min(buckets, key=lambda bucket: abs(bucket - context_length))
        if (
            abs(target - context_length) / target > 0.25
            or len(kept[target]) >= per_bucket
        ):
            continue
        kept[target].append(
            {
                "id": f"oolong_{row['id']}",
                "bucket": target,
                "question": row["question"],
                "answer": str(row["answer"]).strip(),
                "answer_type": str(row["answer_type"]),
                "task": str(row["task"]),
                "context": row["context_window_text"],
                "n_chars": len(row["context_window_text"]),
                "task_shape": "open",
            }
        )
        if all(len(kept[bucket]) >= per_bucket for bucket in buckets):
            break
    quota = balanced_quota(
        {bucket: len(kept[bucket]) for bucket in buckets}, config["n"]
    )
    kept = {bucket: rows[: quota[bucket]] for bucket, rows in kept.items()}
    built = sum(len(rows) for rows in kept.values())
    if built < config["n"]:
        print(
            f"WARNING: oolong built {built} of n={config['n']}. A bucket ran short "
            f"and its shortfall CANNOT move to the others (per-bucket collection "
            f"ceiling of {per_bucket}). Report the counts below, not n."
        )
    output = output_path(cfg, "oolong")
    with output.open("w") as file:
        for bucket in buckets:
            for row in kept[bucket]:
                file.write(json.dumps(row) + "\n")
    print(
        f"oolong: {sum(len(rows) for rows in kept.values())} across buckets "
        f"{ {key: len(rows) for key, rows in sorted(kept.items())} } -> {output}"
    )
