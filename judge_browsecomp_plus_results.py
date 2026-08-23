from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median
from typing import TypedDict

from openai import OpenAI

from browsecomp_plus_judge import (
    OFFICIAL_JUDGE_MODEL,
    PROTOCOL_ID,
    BrowseCompPlusJudge,
    JudgeItem,
    JudgeSettings,
)


class StepRow(TypedDict, total=False):
    draft: str
    cum_tokens: int


class ResultRow(TypedDict, total=False):
    id: str
    question: str
    answer: str
    answer_type: str
    failed: bool
    pred: str
    steps: list[StepRow]
    # cost, recorded in a different shape by each arm
    input_tokens: int
    output_tokens: int
    llm_calls: int
    wall_s: float
    chunks_read: int
    n_chunks: int
    stopped_early: bool


@dataclass(frozen=True, slots=True)
class ResultItem:
    id: str
    question: str
    correct_answer: str
    response: str
    source_kind: str
    failed: bool


@dataclass(frozen=True, slots=True)
class JudgedItem:
    id: str
    response: str
    correct_answer: str
    correct: bool
    failed: bool
    parse_error: bool
    cached: bool
    judge_response: str


def _parse_result_row(row: ResultRow) -> ResultItem:
    failed = bool(row.get("failed"))
    steps = row.get("steps")
    if steps is not None:
        response = steps[-1]["draft"] if steps and not failed else ""
        source_kind = "fold"
        failed = failed or not steps
    else:
        response = row.get("pred", "") if not failed else ""
        source_kind = "lambda"
    return ResultItem(
        id=str(row["id"]),
        question=str(row.get("question", "")),
        correct_answer=str(row["answer"]),
        response=response,
        source_kind=source_kind,
        failed=failed,
    )


def load_result_rows(path: Path) -> list[ResultRow]:
    rows: dict[str, ResultRow] = {}
    with path.open() as source:
        for line in source:
            if not line.strip():
                continue
            row: ResultRow = json.loads(line)
            row_id = str(row["id"])
            previous = rows.get(row_id)
            if previous is None or bool(previous.get("failed")):
                rows[row_id] = row
    return list(rows.values())


def load_result_items(path: Path) -> list[ResultItem]:
    return [_parse_result_row(row) for row in load_result_rows(path)]


def _row_tokens(row: ResultRow) -> int | None:
    """Total tokens for one question. Fold accumulates prompt+completion into the
    last step; Lambda reports the two halves separately. Both are the same
    quantity once summed — that is what makes the arms comparable."""
    steps = row.get("steps")
    if steps:
        return int(steps[-1].get("cum_tokens", 0))
    if "input_tokens" in row:
        return int(row.get("input_tokens", 0)) + int(row.get("output_tokens", 0))
    return None


def cost_summary(rows: list[ResultRow]) -> dict[str, float | int]:
    """Cost over questions that actually produced an answer. Failed questions are
    excluded here and only here: they are scored incorrect, but a hard timeout's
    token count is not a measurement of what the arm costs to run."""
    answered = [row for row in rows if not row.get("failed")]
    tokens = [count for count in map(_row_tokens, answered) if count is not None]
    if not tokens:
        return {}
    summary: dict[str, float | int] = {
        "cost_n": len(tokens),
        "mean_tokens": round(fmean(tokens), 1),
        "median_tokens": median(tokens),
    }
    walls = [float(row["wall_s"]) for row in answered if "wall_s" in row]
    if walls:
        summary["mean_wall_s"] = round(fmean(walls), 1)
    reads = [row for row in answered if "chunks_read" in row]
    if reads:  # Fold: the early-stopping story the token count is evidence for
        summary["mean_chunks_read"] = round(
            fmean([int(row["chunks_read"]) for row in reads]), 2)
        summary["mean_chunks_total"] = round(
            fmean([int(row["n_chunks"]) for row in reads]), 2)
        summary["stopped_early_rate"] = round(
            fmean([float(bool(row.get("stopped_early"))) for row in reads]), 4)
    calls = [int(row["llm_calls"]) for row in answered if "llm_calls" in row]
    if calls:  # Lambda
        summary["mean_llm_calls"] = round(fmean(calls), 2)
    return summary


def format_cost(summary: dict[str, float | int]) -> str:
    if not summary:
        return "no cost data recorded"
    parts = [f"{summary['mean_tokens']:,.0f} mean tokens "
             f"(median {summary['median_tokens']:,.0f})"]
    if "mean_chunks_read" in summary:
        parts.append(f"{summary['mean_chunks_read']:.1f}/"
                     f"{summary['mean_chunks_total']:.1f} mean chunks")
        parts.append(f"stopped early {summary['stopped_early_rate']:.1%}")
    if "mean_llm_calls" in summary:
        parts.append(f"{summary['mean_llm_calls']:.1f} mean LLM calls")
    if "mean_wall_s" in summary:
        parts.append(f"{summary['mean_wall_s']:,.0f}s mean wall")
    return " | ".join(parts)


def judge_file(
    source_path: Path,
    output_dir: Path,
    judge: BrowseCompPlusJudge,
) -> Path:
    rows = load_result_rows(source_path)
    items = [_parse_result_row(row) for row in rows]
    cost = cost_summary(rows)
    output_path = output_dir / f"{source_path.stem}_bcp_official_judged.jsonl"
    judged: list[JudgedItem] = []
    for index, item in enumerate(items, 1):
        if not item.question and not item.failed:
            raise SystemExit(
                f"{source_path}: {item.id} has no question; use analyze.py paired "
                "with its Fold file to judge Lambda outputs"
            )
        outcome = judge.judge(JudgeItem(
            question=item.question,
            response=item.response,
            correct_answer=item.correct_answer,
        ))
        record = JudgedItem(
            id=item.id,
            response=item.response,
            correct_answer=item.correct_answer,
            correct=outcome.correct and not item.failed,
            failed=item.failed,
            parse_error=outcome.parsed.parse_error,
            cached=outcome.cached,
            judge_response=outcome.raw_response,
        )
        judged.append(record)
        print(f"[{index}/{len(items)}] {item.id}: "
              f"{'correct' if record.correct else 'incorrect'}")

    # The judge flushes its cache periodically; without this the trailing verdicts
    # since the last flush are never written and get re-paid for on the next run.
    judge.flush()

    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as output:
        for item in judged:
            output.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    accuracy = sum(item.correct for item in judged) / len(judged) if judged else 0.0
    # A parse error means the GRADER malfunctioned, not that the arm answered
    # wrongly — but `correct` is False either way, so it lands in the numerator's
    # complement and the denominator alike, and `accuracy` above is charged for it.
    # The count was already reported; it was just never taken out of the headline.
    gradeable = [item for item in judged if not item.parse_error]
    accuracy_gradeable = (sum(item.correct for item in gradeable) / len(gradeable)
                          if gradeable else 0.0)
    n_parse_err = sum(item.parse_error for item in judged)
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps({
        "protocol_id": PROTOCOL_ID,
        "judge_model": OFFICIAL_JUDGE_MODEL,
        "input": source_path.name,
        "n": len(judged),
        "correct": sum(item.correct for item in judged),
        "accuracy": accuracy,
        # Same number when the grader never malfunctioned. When it did, this is the
        # one to report: the other charges the arm for the grader's failures.
        "accuracy_gradeable": accuracy_gradeable,
        "n_gradeable": len(gradeable),
        "failures": sum(item.failed for item in judged),
        "parse_errors": n_parse_err,
        **cost,
    }, indent=2))
    if n_parse_err:
        print(f"  WARNING: {n_parse_err}/{len(judged)} grader verdicts were "
              f"unreadable and are counted as INCORRECT in `accuracy`. Use "
              f"accuracy_gradeable ({accuracy_gradeable:.1%} over {len(gradeable)}) "
              f"— a grader malfunction is not a wrong answer.")
    print(f"{source_path.name}: {sum(item.correct for item in judged)}/{len(judged)} "
          f"({accuracy:.1%}) via {PROTOCOL_ID}")
    print(f"  cost over {cost.get('cost_n', 0)} answered: {format_cost(cost)}")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--base-url", default=os.environ.get(
        "SIGMA_BASE_URL", "http://localhost:8123/v1"
    ))
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--cache", type=Path, default=Path(
        "results/.judge_cache_bcp_official_qwen3_32b.json"
    ))
    parser.add_argument("--output-dir", type=Path, default=Path("results/judged"))
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    judge = BrowseCompPlusJudge(client, JudgeSettings(), args.cache)
    print(f"judge: {OFFICIAL_JUDGE_MODEL} via {args.base_url} "
          f"({judge.cache_size} cached; {PROTOCOL_ID})")
    for source_path in args.inputs:
        judge_file(source_path, args.output_dir, judge)


if __name__ == "__main__":
    main()
