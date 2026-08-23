"""P4: measured Sigma Fold with the Light window-free accumulator.

MCQ uses adjacent JSD over prior-corrected posteriors. Open-answer tasks use
``1 - token_F1(previous_answer, current_answer)``. After chunk two, stability
is accumulated as ``max(0, stability + 1 - divergence / 0.005)``. Execution
stops when confidence is at least 0.90 and stability is at least 2.

There is no stability window, minimum context fraction, or additional
confidence-question model call.

  python run_fold.py --data data/longbench_v2.jsonl --out results/fold_lbv2.jsonl
"""
from __future__ import annotations
import argparse, math, re, time
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from common import (append_jsonl, chat, f1_tokens, load_config, make_client,
                    jsd, posterior_from_logprobs, prior_corrected, ProbeInvalid,
                    read_jsonl, resume_ids, usage)

_WLOCK = threading.Lock()   # append_jsonl is not atomic across threads

# Stopping config. Defaults = paper Sec 2.4/2.5 (windowed rule). Overridden by the
# `online_stop:` block of --config in main(). rule: "windowed" (paper) | "light"
# (teammate's window-free accumulator) | "none" (never stop = full-trajectory recording,
# required for offline policy tables and the B1 runtime-vs-offline diagnostic).
STOP = {"rule": "windowed", "theta": 0.90, "eps": 0.005, "window": 3,
        "min_chunks": 2, "kappa": 2.0, "use_prior_correction": True,
        "record_verbalized": False, "record_gate": False}

# The "asked" baseline signal for Table 1: GRU-Mem's exit-gate prompt in its untrained
# form (their w/o-RL ablation licenses this). Core line quoted from their Fig. 3.
# TODO-verify: diff the full wording against GRU-Mem (arXiv 2602.10560) Fig. 3 verbatim.
# Numeric self-reported confidence: the audited core's comparator signal. analyze.py
# thresholds it (stop_verbalized) and the measured-vs-asked AUROC claim needs it.
VERB = ("QUESTION:\n{qblock}\n\nNOTES SO FAR:\n{notes}\n\nHow confident are you "
        "(0-100) that the notes are sufficient to answer correctly? "
        "Reply with ONLY a number.\nConfidence:")

VERBALIZED_PROMPT = (
    "QUESTION:\n{qblock}\n\nNOTES SO FAR:\n{notes}\n\n"
    "Decide whether the notes contain enough information to answer the question. "
    "ONLY when enough information is collected, return <next>end</next>. "
    "Otherwise return <next>continue</next>.\nDecision:")

FOLD_SYS_MCQ = ("You maintain running NOTES that gather every piece of information "
                "relevant to answering a multiple-choice question about a long "
                "document, read chunk by chunk. Update the notes with relevant facts "
                "from the new chunk, keep prior facts, stay under {cap} characters, "
                "output ONLY the updated notes.")

FOLD_SYS_OPEN = (
    "You maintain compact running NOTES needed to answer an open-ended "
    "question about a long context read chunk by chunk. Update and rewrite "
    "the notes using relevant information from the new chunk while preserving "
    "useful evidence from earlier chunks. Adapt the working state to the "
    "question: preserve exact names, facts, numbers, relationships, unresolved "
    "candidates, and contradictions; maintain counts or calculations for "
    "aggregation and evidence chains for multi-step questions. Remove only "
    "irrelevant or superseded material. Do not narrate the reading process, "
    "make unsupported guesses, or treat missing evidence as a negative answer. "
    "Place the most important current state near the end, stay under {cap} "
    "characters, and output ONLY the updated notes."
)

FOLD_USER = (
    "QUESTION:\n{qblock}\n\n"
    "CURRENT NOTES:\n{notes}\n\n"
    "NEW CHUNK ({i}/{n}):\n{chunk}\n\n"
    "UPDATED NOTES:"
)


PROBE_MCQ = ("QUESTION:\n{qblock}\n\nNOTES SO FAR:\n{notes}\n\nBased only on the "
             "notes, answer with a single letter (A, B, C, or D).\nAnswer:")

PROBE_OPEN = (
    "QUESTION:\n{qblock}\n\n"
    "NOTES SO FAR:\n{notes}\n\n"
    "Based only on the notes, give your best current answer. "
    "Reply with ONLY the answer.\n"
    "Answer:"
)

def normalize_draft(txt):
    """Canonical form of an open-ended draft, used for stability comparisons.

    Strips answer labels before comparing: larger models alternate between "Answer: X"
    and "X", which string-equality stability reads as the answer changing when it never
    moved (the open rule then never fires). Shared with harvest_null_drafts.py so a
    question-only draft is comparable to a step draft -- if the two normalizations ever
    diverge, the prior-correction ablation silently measures formatting, not priors.
    """
    t, prev = (txt or "").strip(), None
    while t != prev:
        prev = t
        t = re.sub(r"^\s*(the\s+)?(final\s+)?answer\s*(is)?\s*[:\-]?\s*", "", t, flags=re.I)
        t = re.sub(r"^[\s'\"`*(\[]+|[\s'\"`*.)\]]+$", "", t)
    return " ".join(t.lower().split())


def qblock(row):
    if row["task_shape"] == "mcq":
        c = row["choices"]
        return (f"{row['question']}\nA) {c['A']}\nB) {c['B']}\n"
                f"C) {c['C']}\nD) {c['D']}")
    return row["question"]


def online_stop_decision(steps, task_shape, baseline_post=None, stop_cfg=None):
    """Update and evaluate the Light accumulator for the latest step.

    ``baseline_post`` and ``stop_cfg`` remain accepted for compatibility with
    older callers. The posterior has already been prior-corrected in each MCQ
    step, and the Light constants above are the only active thresholds.
    """
    del baseline_post, stop_cfg
    current = steps[-1]
    pkey = "corrected_posterior" if (STOP["use_prior_correction"]
                                     and "corrected_posterior" in current) else "posterior"
    # per-step divergence (recorded under every rule, incl. "none", for offline analysis)
    if len(steps) == 1:
        divergence = None
    elif task_shape == "mcq":
        divergence = jsd(steps[-2][pkey], current[pkey])
    else:
        divergence = 1.0 - f1_tokens(steps[-2]["draft"], current["draft"])
    confidence = float(current["confidence"])

    if STOP["rule"] == "none":                       # full-trajectory recording mode
        current.update({"divergence": divergence, "should_stop": False})
        return False, "", {"rule": "none"}

    if STOP["rule"] == "light":                      # teammate's window-free accumulator
        stability = 0.0 if len(steps) == 1 else max(
            0.0, steps[-2]["stability_accumulator"] + 1.0 - divergence / STOP["eps"])
        should_stop = (len(steps) >= 2 and confidence >= STOP["theta"]
                       and stability >= STOP["kappa"])
        current.update({"divergence": divergence, "stability_accumulator": stability,
                        "should_stop": should_stop})
        return should_stop, ("light_accumulator" if should_stop else ""), {
            "rule": "light", "divergence": divergence, "confidence": confidence,
            "stability_accumulator": stability, **{k: STOP[k] for k in
                                                   ("theta", "eps", "kappa")}}

    # PAPER RULE (Sec 2.4 MCQ / Sec 2.5 open), the default:
    w = int(STOP["window"])
    if task_shape == "mcq":
        # confidence >= theta AND mean JSD over the last w consecutive pairs <= eps
        enough = len(steps) >= max(int(STOP["min_chunks"]), w + 1)
        divs = [s["divergence"] for s in steps[-w:] if s.get("divergence") is not None]
        divs = divs + [divergence] if divergence is not None else divs
        mean_jsd = (sum(divs[-w:]) / len(divs[-w:])) if divs else None
        should_stop = bool(enough and confidence >= STOP["theta"]
                           and mean_jsd is not None and mean_jsd <= STOP["eps"])
        evid = {"rule": "windowed_paper", "confidence": confidence,
                "mean_jsd": mean_jsd, "window": w,
                "theta": STOP["theta"], "eps": STOP["eps"]}
    else:
        # open-ended: normalized draft unchanged over w consecutive steps (Sec 2.5).
        # No confidence gate: the paper reports draft-confidence saturates/anti-predicts.
        enough = len(steps) >= max(int(STOP["min_chunks"]), w)
        recent = [s["draft_norm"] for s in steps[-w:]]
        stable = enough and len(recent) == w and len(set(recent)) == 1 and recent[0]
        should_stop, evid = bool(stable), {"rule": "windowed_paper_open",
                                           "window": w, "stable_draft": bool(stable)}
    current.update({"divergence": divergence, "should_stop": should_stop})
    return should_stop, ("windowed" if should_stop else ""), evid


def run_question(client, cfg, row):
    question_t0 = time.time()
    f = cfg["fold"]
    model = cfg["server"]["model"]
    qb = qblock(row)
    shape = row["task_shape"]
    chunks = [row["context"][i:i + f["chunk_chars"]]
              for i in range(0, len(row["context"]), f["chunk_chars"])]
    if not chunks:
        raise ValueError(f"{row['id']}: empty context")
    sys_t = (FOLD_SYS_MCQ if shape == "mcq" else FOLD_SYS_OPEN).format(cap=f["notes_chars"])
    probe_t = PROBE_MCQ if shape == "mcq" else PROBE_OPEN

    cum = probe_tok = verb_tok = gate_tok = baseline_tok = 0
    baseline_post = None
    if shape == "mcq" and STOP["use_prior_correction"]:   # B5: fork merged into this flag
        nr = chat(client, model, "", probe_t.format(qblock=qb, notes="(no notes yet)"),
                  max_tokens=2, logprobs=True, choices=["A", "B", "C", "D"])
        cum += usage(nr); baseline_tok += usage(nr)
        baseline_post = posterior_from_logprobs(nr)

    notes, steps, stop_trace = "(empty)", [], []
    stop_reason, stop_evidence = "full_context", {}
    for t, chunk in enumerate(chunks, 1):
        step_t0 = time.time()
        fr = chat(client, model, sys_t,
                  FOLD_USER.format(qblock=qb, notes=notes, chunk=chunk,
                                   i=t, n=len(chunks)),
                  max_tokens=f["notes_tokens"])
        cum += usage(fr)
        new = (fr.choices[0].message.content or "").strip()
        if new:
            notes = (new if len(new) <= f["notes_chars"]
                     else new[-f["notes_chars"]:])
        step = {"t": t, "notes": notes, "notes_chars": len(notes),
                "raw_notes_chars": len(new),
                "notes_overflow": len(new) > f["notes_chars"]}
        if shape == "mcq":
            pr = chat(client, model, "", probe_t.format(qblock=qb, notes=notes),
                      max_tokens=2, logprobs=True, choices=["A", "B", "C", "D"])
            cum += usage(pr); probe_tok += usage(pr)
            step["posterior"] = posterior_from_logprobs(pr)
            if STOP["use_prior_correction"]:
                corrected = prior_corrected(step["posterior"], baseline_post)
                step["corrected_posterior"] = corrected
            else:
                corrected = step["posterior"]
            choice = max(corrected, key=corrected.get)
            step["answer"] = choice
            step["answer_norm"] = choice
            step["confidence"] = max(corrected.values())
        else:
            pr = chat(client, model, "", probe_t.format(qblock=qb, notes=notes),
                      max_tokens=32, logprobs=True)
            cum += usage(pr); probe_tok += usage(pr)
            txt = (pr.choices[0].message.content or "").strip()
            lps = []
            try:
                lps = [float(x.logprob) for x in pr.choices[0].logprobs.content]
            except Exception:  # noqa: BLE001
                pass
            step["draft"] = txt
            step["draft_norm"] = normalize_draft(txt)
            step["draft_conf"] = math.exp(sum(lps) / len(lps)) if lps else 0.0
            step["draft_logprobs"] = [round(x, 4) for x in lps]
            step["answer"] = txt
            step["answer_norm"] = step["draft_norm"]
            step["confidence"] = step["draft_conf"]
        if STOP["record_verbalized"]:      # numeric asked-confidence (analyze.py comparator)
            vr = chat(client, model, "", VERB.format(qblock=qb, notes=notes), max_tokens=8)
            cum += usage(vr); verb_tok += usage(vr)
            m = re.search(r"\d{1,3}", vr.choices[0].message.content or "")
            step["verbalized"] = float(min(100, max(0, int(m.group())))) if m else 50.0
        if STOP["record_gate"]:            # GRU-Mem exit gate = the asked row of Table 1
            gr = chat(client, model, "", VERBALIZED_PROMPT.format(qblock=qb, notes=notes),
                      max_tokens=8)
            cum += usage(gr); gate_tok += usage(gr)
            gtxt = (gr.choices[0].message.content or "").lower()
            step["verbalized_stop"] = ("end" in gtxt and "continue" not in gtxt)
        step["cum_tokens"] = cum
        # Split counters so each replayed policy is priced for only the calls it issues.
        # Lumping charged measured stopping for the verbalized comparator and vice versa.
        step["cum_probe_tokens"] = probe_tok
        step["cum_verb_tokens"] = verb_tok
        step["cum_gate_tokens"] = gate_tok
        step["cum_baseline_tokens"] = baseline_tok
        step["cum_wall_s"] = round(time.time() - question_t0, 3)
        steps.append(step)

        should_stop, reason, evidence = online_stop_decision(
            steps, shape, baseline_post
        )
        step["step_latency_s"] = round(time.time() - step_t0, 6)
        step["cum_latency_s"] = round(time.time() - question_t0, 6)
        stop_trace.append({
            "t": t,
            "should_stop": should_stop,
            "reason": reason,
            "evidence": evidence,
        })
        if should_stop:
            stop_reason, stop_evidence = reason, evidence
            break

    # Pass through EVERY source field except the raw context. A hardcoded key list
    # silently dropped build_id (analyze.py's cross-build guard) and evidence_char_starts
    # (the oracle stopping evaluation), which is only discoverable after a full rerun.
    rec = {k: v for k, v in row.items() if k != "context"}
    source_chars_read = min(len(row["context"]), len(steps) * f["chunk_chars"])
    rec.update({"n_chunks": len(chunks), "chunks_read": len(steps),
                "method": "light", "chunk_chars": f["chunk_chars"],
                "source_chars_read": source_chars_read,
                "stopped_early": len(steps) < len(chunks),
                "stop_reason": stop_reason, "stop_evidence": stop_evidence,
                "stop_trace": stop_trace,
                # Only stamp online_stop_config when a runtime rule could TRUNCATE the
                # trajectory. Under rule "none" nothing is truncated, so the file stays a
                # legitimate full-trajectory input for analyze.py policies (audit #22 guard).
                **({"recording_mode": "full_trajectory"} if STOP["rule"] == "none"
                   else {"online_stop_config": dict(STOP)}),
                "stop_rule_used": STOP["rule"],
                "probe_template_version": "v2",
                # Which weights produced this trajectory. Without it, two runs are
                # indistinguishable after the fact and a mislabeled model is unfalsifiable.
                "model": model,
                "base_url": cfg["server"].get("base_url"),
                "model_calls_per_open_chunk": 2,
                "notes_retention": "rolling_tail", "steps": steps,
                "baseline_posterior": baseline_post, "final_notes": notes,
                "wall_s": round(time.time() - question_t0, 3)})
    if "needle_position_chars" in row:
        rec["needle_seen"] = int(row["needle_position_chars"]) < source_chars_read
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                    help="override fold.workers; 1 = strictly sequential")
    ap.add_argument("--rule", choices=["none", "windowed", "light"], default=None,
                    help="override online_stop.rule (none = full-trajectory recording)")
    ap.add_argument("--record-verbalized", dest="record_verbalized",
                    action="store_true", default=None,
                    help="log numeric asked-confidence each step (analyze.py comparator)")
    ap.add_argument("--record-gate", dest="record_gate", action="store_true", default=None,
                    help="also log the GRU-Mem exit-gate decision (Table 1 asked row)")
    ap.add_argument("--no-prior-correction", dest="no_pc", action="store_true",
                    help="ablation: raw MCQ posteriors, skips the question-only probe")
    a = ap.parse_args()
    cfg = load_config(a.config)
    STOP.update({k: v for k, v in (cfg.get("online_stop") or {}).items() if k in STOP})
    if a.rule:                       # CLI beats config, so no file edits between runs
        STOP["rule"] = a.rule
    if a.record_verbalized:
        STOP["record_verbalized"] = True
    if a.record_gate:
        STOP["record_gate"] = True
    if a.no_pc:
        STOP["use_prior_correction"] = False
    rows = read_jsonl(a.data)
    if a.limit:
        rows = rows[: a.limit]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = resume_ids(a.out)
    rows = [r for r in rows if r["id"] not in done]
    print(f"online_stop={STOP}")
    print(f"{len(done)} done, {len(rows)} to run")
    # Questions are independent, so they run concurrently against one vLLM server.
    # workers=1 reproduces the strictly sequential Light behaviour.
    W = max(1, int(a.workers or cfg["fold"].get("workers", 1)))
    print(f"workers={W}")
    client = make_client(cfg)
    t0 = time.time()
    n_done = 0

    def work(row):
        try:
            return row, run_question(client, cfg, row), None
        except ProbeInvalid:
            raise                      # audit fix #2: never score an instrument fault
        except Exception as error:     # noqa: BLE001 - durable failed record, arms stay symmetric
            return row, {"id": row["id"], "failed": True, "error": str(error)[:300],
                         "steps": []}, error

    with ThreadPoolExecutor(max_workers=W) as ex:
        futs = [ex.submit(work, r) for r in rows]
        for fut in as_completed(futs):
            row, rec, err = fut.result()          # ProbeInvalid propagates and aborts
            with _WLOCK:                          # save before printing: printed == durable
                append_jsonl(a.out, rec)
            n_done += 1
            if err is not None:
                print(f"[{n_done}/{len(rows)}] {row['id']} FAILED: {str(err)[:120]}", flush=True)
                continue
            final = rec["steps"][-1]
            print(
                f"[{n_done}/{len(rows)}] {row['id']} "
                f"read={rec['chunks_read']}/{rec['n_chunks']} "
                f"answer={final['answer']!r} "
                f"confidence={final['confidence']:.4f} "
                f"stability={final.get('stability_accumulator', -1):.3f} "
                f"reason={rec['stop_reason']} "
                f"tokens={final['cum_tokens']:,} "
                f"latency={rec['wall_s']:.1f}s "
                f"total={time.time()-t0:,.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
