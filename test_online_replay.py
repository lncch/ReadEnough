"""The offline replay of the ONLINE rule must reproduce what runtime actually did.

The online gate is the shipped system. Every other stopping rule in analyze.py is
an analysis instrument. If this test fails, the offline numbers describe a system
nobody runs.

It is not a hypothetical: `stop_measured` gates on peak >= theta and mean JSD <=
eps only, while the runtime gate ALSO requires margin >= 0.20, a stable argmax
across the window, and min_chunks — and derives the window per question from
window_fraction rather than the fixed stability_window of 3. On the browsecomp 1k
arm the two agree on 1 question in 50.

Runs against any runtime-stopped trajectory files present; skips cleanly if none
are on this machine.

    python3 test_online_replay.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import stop_online  # noqa: E402

CANDIDATES = [
    HERE / ".." / "browsecomp_runs" / "Downloads__results"
    / "fold_browsecomp_plus_1k_n50_seed0_runtime_w033.jsonl",
    HERE / ".." / "browsecomp_runs" / "Downloads__sigma_fold1-1__results"
    / "fold_browsecomp_plus_10doc_runtime_w033_n30.jsonl",
    HERE / ".." / "option_leak" / "results_bcp"
    / "fold_browsecomp_plus_10doc_runtime_w033_n30.jsonl",
]


def main():
    checked = files = 0
    for path in CANDIDATES:
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.open() if l.strip()]
        rows = [r for r in rows if r.get("steps") and r.get("online_stop_config")]
        if not rows:
            continue
        files += 1
        for r in rows:
            # replay with the exact per-question config the run recorded
            replay = stop_online(r, cfg=r["online_stop_config"])
            recorded = r.get("chunks_read", len(r["steps"]))
            assert replay == recorded, (
                f"{path.name} {r['id']}: replay stopped at {replay}, runtime "
                f"recorded {recorded} (reason {r.get('stop_reason')!r}). The "
                f"offline replay no longer reproduces the shipped rule.")
            checked += 1

    if not checked:
        print("online replay: SKIPPED (no runtime-stopped trajectories on this machine)")
        return
    print(f"online replay OK: {checked} trajectories across {files} files reproduce "
          f"the recorded runtime stop step exactly")


if __name__ == "__main__":
    main()
