"""P1: direct single-call baseline, raw and null-corrected, with overflow shrink.
  python run_direct.py --data data/longbench_v2.jsonl --out results/direct_lbv2.jsonl
"""
from __future__ import annotations
import argparse, math, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from common import (LETTERS, append_jsonl, chat, load_config, make_client,
                    prior_corrected, posterior_from_logprobs, read_jsonl,
                    resume_ids, usage)
from run_fold import PROBE_MCQ, PROBE_OPEN, qblock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cap_chars", type=int, default=85_000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    model = cfg["server"]["model"]
    rows = read_jsonl(a.data)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = resume_ids(a.out)
    rows = [r for r in rows if r["id"] not in done]
    client = make_client(cfg)
    lock = threading.Lock()

    def worker(row):
        qb = qblock(row)
        shape = row["task_shape"]
        probe_t = PROBE_MCQ if shape == "mcq" else PROBE_OPEN
        cap, cum, t0 = a.cap_chars, 0, time.time()
        while True:
            try:
                r = chat(client, model, "",
                         probe_t.format(qblock=qb, notes=row["context"][:cap]),
                         max_tokens=2 if shape == "mcq" else 12,
                         logprobs=True, retries=1,
                         # audit fix: constrain MCQ probes, else missing letters are
                         # floored/invented and the posterior is fabricated
                         choices=LETTERS if shape == "mcq" else None)
                break
            except RuntimeError as e:
                if "maximum context length" in str(e) and cap > 10_000:
                    cap = int(cap * 0.75)
                else:
                    raise
        cum += usage(r)
        rec = {"id": row["id"], "answer": row["answer"],
               "task_shape": shape, "cap_chars_used": cap,
               "tokens": cum, "wall_s": round(time.time() - t0, 1)}
        rec.update({k: row[k] for k in ("bucket", "answer_type", "domain") if k in row})
        if shape == "mcq":
            p = posterior_from_logprobs(r)
            nr = chat(client, model, "",
                      probe_t.format(qblock=qb, notes="(no notes yet)"),
                      max_tokens=2, logprobs=True, choices=LETTERS)
            rec["tokens"] += usage(nr)
            pc = prior_corrected(p, posterior_from_logprobs(nr))
            rec["pred_raw"] = max(p, key=p.get)
            rec["pred_corrected"] = max(pc, key=pc.get)
            rec["conf_corrected"] = max(pc.values())
        else:
            rec["pred_raw"] = rec["pred_corrected"] = \
                (r.choices[0].message.content or "").strip()
        with lock:
            append_jsonl(a.out, rec)
        return row["id"]

    with ThreadPoolExecutor(max_workers=cfg["fold"]["workers"]) as ex:
        futs = {ex.submit(worker, r): r["id"] for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                print(f"[{i}/{len(rows)}] {fut.result()}")
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(rows)}] FAILED {futs[fut]}: {e}")


if __name__ == "__main__":
    main()
