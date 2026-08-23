"""P3: unmodified lambda-RLM baseline. All hardening from the preliminary phase:
process-per-question (immune to their cwd race), scratch dir off /tmp, hard
timeout, no-think serving assumed, strict and parsed-only scoring, run-twice
protocol via --run_tag, resume with failed-record retry.

  python run_lambda.py --data data/longbench_v2.jsonl --out results/lambda_lbv2_run1.jsonl
"""

from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import os
import queue
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from common import extract_letter, load_config, read_jsonl, resume_ids

PROMPT_MCQ = (
    "Context:\n{context}\n\nQuestion: {question}\nOptions:\n"
    "A) {A}\nB) {B}\nC) {C}\nD) {D}\n"
    "Respond with the single letter (A, B, C, or D) of the correct option."
    "\n\nAnswer:"
)
PROMPT_OPEN = (
    "Context:\n{context}\n\nQuestion: {question}\n"
    "Reply with ONLY the answer.\n\nAnswer:"
)


_FORK_LOCK = threading.Lock()


def child(row, cfg, q):
    scratch = cfg["server"]["scratch_dir"]
    os.environ["TMPDIR"] = scratch
    os.makedirs(scratch, exist_ok=True)
    tempfile.tempdir = scratch
    os.chdir(scratch)
    import sys

    sys.path.insert(0, cfg["lambda_rlm"]["repo_path"])
    from rlm.lambda_rlm import LambdaRLM

    if row["task_shape"] == "mcq":
        prompt = PROMPT_MCQ.format(
            context=row["context"], question=row["question"], **row["choices"]
        )
    else:
        prompt = PROMPT_OPEN.format(context=row["context"], question=row["question"])
    lrlm = LambdaRLM(
        backend="openai",
        backend_kwargs={
            "model_name": cfg["server"]["model"],
            "base_url": cfg["server"]["base_url"],
            "api_key": "EMPTY",
            "temperature": 0.0,
            "max_tokens": cfg["lambda_rlm"]["max_tokens"],
        },
        context_window_chars=cfg["lambda_rlm"]["context_window_chars"],
        verbose=False,
    )
    t0 = time.time()
    resp = lrlm.completion(prompt)
    it = ot = calls = 0
    try:
        for s in resp.usage_summary.model_usage_summaries.values():
            it += s.total_input_tokens
            ot += s.total_output_tokens
            calls += s.total_calls
    except Exception:  # noqa: BLE001
        pass
    # Open-task predictions were sliced at 300 chars. That is a POST-HOC cut through
    # an already-complete answer, not a generation budget the model stops within, and
    # lambda-RLM answers verbosely: measured on the browsecomp_plus runs, 58% of its
    # responses exceed 300 chars and 7% contain the gold answer PAST that cut, so the
    # baseline was scored wrong on answers it actually produced. The fold arm has no
    # equivalent slice (run_fold stores step["draft"] whole), so the asymmetry favoured
    # us. Match the raw_response bound instead; the judge extracts semantically and
    # does not need a pre-trimmed string.
    pred = (
        extract_letter(resp.response, row.get("choices"))
        if row["task_shape"] == "mcq"
        else (resp.response or "").strip()[:1500]
    )
    q.put(
        {
            "id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "task_shape": row["task_shape"],
            "pred": pred,
            "raw_response": (resp.response or "")[:1500],
            "input_tokens": it,
            "output_tokens": ot,
            "llm_calls": calls,
            "wall_s": round(time.time() - t0, 1),
            **{
                k: row[k]
                for k in (
                    "bucket",
                    "answer_type",
                    "domain",
                    "build_id",
                    "construction",
                    "n_documents",
                )
                if k in row
            },
        }
    )


def run_one(row, cfg):
    """One question in its own process. Returns a record, never blocks forever.

    Ordering matters: drain the queue BEFORE join. A child that has put() items
    cannot exit until its feeder thread flushes to the pipe, so join-then-get is
    the deadlock the multiprocessing docs warn about — the parent waits for the
    child to exit while the child waits for the parent to read. Records are ~2KB
    today and stay under the 64KB pipe buffer, but that is luck, not a guarantee;
    raising the raw_response cap would turn every long answer into a spurious
    "hard timeout", i.e. a lambda success silently scored 0.

    Every join is bounded and terminate escalates to kill, so a child wedged in an
    uninterruptible syscall inside their REPL cannot stall the whole run.
    """
    timeout = cfg["lambda_rlm"]["timeout_s"]
    q = mp.Queue()
    p = mp.Process(target=child, args=(row, cfg, q))
    t0 = time.time()
    # Under --workers, fork() runs while sibling threads are live. A lock another
    # thread happened to hold is frozen forever in the child, and the classic
    # victim is the import lock: the child would hang importing lambda-RLM and be
    # scored as a hard timeout. Serialising the fork keeps the sibling threads
    # parked in q.get/join — code that imports nothing — while it happens.
    with _FORK_LOCK:
        p.start()
    try:
        rec = q.get(timeout=timeout)
    except queue.Empty:
        rec = None
    p.join(max(5.0, timeout - (time.time() - t0)))
    timed_out = p.is_alive()
    if timed_out:
        p.terminate()
        p.join(10)
        if p.is_alive():  # terminate did not land; SIGKILL it
            p.kill()
            p.join(10)
    if rec is None:
        rec = {
            "id": row["id"],
            "question": row.get("question", ""),
            "answer": row["answer"],
            "failed": True,
            "error": "hard timeout" if timed_out else f"child died (exit {p.exitcode})",
            "pred": "",
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "wall_s": round(time.time() - t0, 1),
            "task_shape": row["task_shape"],
            **{
                k: row[k]
                for k in (
                    "bucket",
                    "answer_type",
                    "domain",
                    "build_id",
                    "construction",
                    "n_documents",
                )
                if k in row
            },
        }
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=0)
    # One 1K-document question can take an hour, and each question is its own
    # process talking to a batching vLLM server, so running them one at a time
    # leaves the GPU mostly idle. Concurrency is across questions only: lambda-RLM
    # itself is untouched.
    ap.add_argument("--workers", type=int, default=1)
    # lambda-RLM's own benchmark harness runs its backend at max_tokens=4096. The
    # config default is lower, which silently truncates any benchmark whose gold is
    # a long list (S-NIAH English golds run to ~270 whitespace tokens). Override
    # here rather than editing the config, so one config serves every benchmark.
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="0 = use config lambda_rlm.max_tokens")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.max_tokens:
        cfg["lambda_rlm"]["max_tokens"] = a.max_tokens
    print(f"lambda answer budget: {cfg['lambda_rlm']['max_tokens']} tokens")
    rows = read_jsonl(a.data)
    if a.limit:
        rows = rows[: a.limit]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = resume_ids(a.out)
    rows = [r for r in rows if r["id"] not in done]
    print(
        f"{len(done)} done, {len(rows)} to run, "
        f"timeout {cfg['lambda_rlm']['timeout_s']}s each"
    )
    lock = threading.Lock()
    done_count = 0

    def work(row):
        nonlocal done_count
        rec = run_one(row, cfg)
        status = f"FAILED ({rec['error']})" if rec.get("failed") else "ok"
        with lock:  # one append + one print per record, whatever the worker count
            done_count += 1
            print(f"[{done_count}/{len(rows)}] {row['id']} {status} "
                  f"({rec.get('wall_s', 0)}s)", flush=True)
            with Path(a.out).open("a") as f:
                f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        for future in as_completed([pool.submit(work, row) for row in rows]):
            future.result()


if __name__ == "__main__":
    main()
