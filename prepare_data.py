"""CLI dispatcher for benchmark-specific data builders.

python prepare_data.py longbench_v2
python prepare_data.py codeqa
python prepare_data.py oolong
python prepare_data.py sniah
python prepare_data.py browsecomp_plus
"""

from __future__ import annotations

import argparse

from benchmark_data import (
    browsecomp_plus,
    codeqa,
    longbench_v2,
    oolong,
    sniah,
)
from common import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "bench",
        choices=[
            "longbench_v2",
            "codeqa",
            "oolong",
            "sniah",
            "browsecomp_plus",
        ],
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        import datasets  # noqa: F401
    except ImportError:
        raise SystemExit(
            f"'{args.bench}' needs the `datasets` package, which is not installed.\n"
            "  pip install -r requirements.txt"
        )
    {
        "longbench_v2": longbench_v2,
        "codeqa": codeqa,
        "oolong": oolong,
        "sniah": sniah,
        "browsecomp_plus": browsecomp_plus,
    }[args.bench](config)


if __name__ == "__main__":
    main()
