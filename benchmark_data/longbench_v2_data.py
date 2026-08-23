from __future__ import annotations

import json
import os
import random
from collections import defaultdict

from .data_utils import output_path


def longbench_v2_rows(cfg, domain=None):
    os.environ.setdefault("HF_HOME", cfg["server"]["cache_dir"])
    from datasets import load_dataset

    dataset = load_dataset(
        "THUDM/LongBench-v2",
        split="train",
        cache_dir=cfg["server"]["cache_dir"],
    )
    for row in dataset:
        if domain and str(row.get("domain")) != domain:
            continue
        choices = {
            letter: str(row.get(f"choice_{letter}"))
            for letter in "ABCD"
            if row.get(f"choice_{letter}") is not None
        }
        answer = str(row.get("answer", "")).strip().upper()[:1]
        if len(choices) != 4 or answer not in "ABCD":
            continue
        yield {
            "id": str(row["_id"]),
            "domain": str(row.get("domain")),
            "difficulty": str(row.get("difficulty")),
            "length_bin": str(row.get("length")),
            "question": str(row["question"]),
            "choices": choices,
            "answer": answer,
            "context": row["context"] or "",
            "n_chars": len(row["context"] or ""),
            "task_shape": "mcq",
        }


def longbench_v2(cfg):
    config = cfg["benchmarks"]["longbench_v2"]
    rng = random.Random(config["seed"])
    by_domain = defaultdict(list)
    for row in longbench_v2_rows(cfg):
        if config["min_chars"] <= row["n_chars"] <= config["max_chars"]:
            by_domain[row["domain"]].append(row)
    for domain_rows in by_domain.values():
        rng.shuffle(domain_rows)
    picked, index, domains = [], 0, sorted(by_domain)
    while len(picked) < config["n"] and any(by_domain.values()):
        domain = domains[index % len(domains)]
        if by_domain[domain]:
            picked.append(by_domain[domain].pop())
        index += 1
    output = output_path(cfg, "longbench_v2")
    with output.open("w") as file:
        for row in picked:
            file.write(json.dumps(row) + "\n")
    print(f"longbench_v2: {len(picked)} -> {output}")
