from __future__ import annotations

import json
import random

from .data_utils import output_path
from .longbench_v2_data import longbench_v2_rows


def codeqa(cfg):
    rows = list(longbench_v2_rows(cfg, domain="Code Repository Understanding"))
    random.Random(0).shuffle(rows)
    rows = rows[: cfg["benchmarks"]["codeqa"]["n"]]
    output = output_path(cfg, "codeqa")
    with output.open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    print(f"codeqa: {len(rows)} -> {output}")
