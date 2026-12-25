"""Repeatable DeepEval run against live responses from this FastAPI service."""

import argparse
import asyncio
import hashlib
import json
import logging
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import GPTModel
from deepeval.test_case import LLMTestCase

from app.config import settings

logger = logging.getLogger(__name__)
METRIC_NAMES = ("faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall")


def load_dataset(path: Path) -> list[dict[str, str]]:
    cases = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    required = {"id", "input", "expected_output", "expected_context", "category"}
    if not cases or any(not required <= case.keys() for case in cases):
        raise ValueError(
            "Dataset must contain cases with id, input, expected_output, expected_context, category"
        )
    return cases


def make_metrics(threshold: float, judge: GPTModel | None = None):
    if judge is None:
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required for DeepEval judge calls")
        judge = GPTModel(
            model=settings.openrouter_chat_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
    return {
        "faithfulness": FaithfulnessMetric(threshold=threshold, model=judge),
        "answer_relevancy": AnswerRelevancyMetric(threshold=threshold, model=judge),
        "contextual_precision": ContextualPrecisionMetric(threshold=threshold, model=judge),
        "contextual_recall": ContextualRecallMetric(threshold=threshold, model=judge),
    }


async def run_evaluation(base_url: str, dataset_path: Path, threshold: float) -> dict:
    cases = load_dataset(dataset_path)
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if not settings.openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is required for DeepEval judge calls")
    judge = GPTModel(
        model=settings.openrouter_chat_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
    records = []
    for item in cases:
        async with httpx.AsyncClient(base_url=base_url, timeout=180) as client:
            response = await client.post("/query", json={"question": item["input"]})
        response.raise_for_status()
        result = response.json()
        test_case = LLMTestCase(
            input=item["input"],
            actual_output=result["answer"],
            expected_output=item["expected_output"],
            retrieval_context=[ctx["content"] for ctx in result["contexts"]],
            context=[item["expected_context"]],
        )
        metric_results = {}
        for name, metric in make_metrics(threshold, judge).items():
            try:
                metric.measure(test_case)
                metric_results[name] = {
                    "score": float(metric.score),
                    "passed": bool(metric.success),
                    "reason": metric.reason or "",
                }
            except Exception as exc:
                metric_results[name] = {
                    "score": 0.0,
                    "passed": False,
                    "reason": f"Metric evaluation error: {type(exc).__name__}: {exc}",
                }
        records.append(
            {
                "case_id": item["id"],
                "category": item["category"],
                "input": item["input"],
                "expected_output": item["expected_output"],
                "actual_output": result["answer"],
                "retrieval_context": [ctx["content"] for ctx in result["contexts"]],
                "metrics": metric_results,
                "latency_ms": {
                    "retrieval": result["retrieval_latency_ms"],
                    "generation": result["generation_latency_ms"],
                    "total": result["total_latency_ms"],
                },
                "usage": result["usage"],
            }
        )
        logger.info("evaluated case %s", item["id"])
    means = {
        name: statistics.mean(record["metrics"][name]["score"] for record in records)
        for name in METRIC_NAMES
    }
    passed = all(metric["passed"] for record in records for metric in record["metrics"].values())
    latencies = {
        key: {
            "mean": statistics.mean(r["latency_ms"][key] for r in records),
            "p95": sorted(r["latency_ms"][key] for r in records)[
                max(0, int(0.95 * len(records)) - 1)
            ],
        }
        for key in ("retrieval", "generation", "total")
    }
    usage_totals = {
        key: sum(r["usage"].get(key, 0) for r in records)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "embedding_tokens")
    }
    cost_values = [r["usage"].get("estimated_cost_usd") for r in records]
    total_cost = None if any(value is None for value in cost_values) else sum(cost_values)
    return {
        "run_id": str(uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": {"path": str(dataset_path), "sha256": digest, "case_count": len(cases)},
        "model_configuration": {
            "provider": "openrouter",
            "base_url": settings.openrouter_base_url,
            "chat_model": settings.openrouter_chat_model,
            "embedding_model": settings.openrouter_embedding_model,
            "evaluation_judge_model": settings.openrouter_chat_model,
            "retrieval_mode": settings.retrieval_mode,
        },
        "threshold": threshold,
        "metric_means": means,
        "passed": passed,
        "latency_ms": latencies,
        "token_usage": usage_totals,
        "estimated_cost_usd": total_cost,
        "cases": records,
        "regression_comparison": None,
    }


def compare_baseline(report: dict, baseline_path: Path, tolerance: float) -> dict:
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline not found: {baseline_path}. Run with --baseline first.")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    deltas = {
        name: report["metric_means"][name] - baseline["metric_means"][name] for name in METRIC_NAMES
    }
    failures = [
        f"{name} regressed by {-delta:.3f} (allowed {tolerance:.3f})"
        for name, delta in deltas.items()
        if delta < -tolerance
    ]
    report["regression_comparison"] = {
        "baseline_run_id": baseline["run_id"],
        "tolerance": tolerance,
        "metric_deltas": deltas,
        "failures": failures,
        "passed": not failures,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--dataset", type=Path, default=Path(settings.eval_dataset_path))
    parser.add_argument("--threshold", type=float, default=settings.deepeval_threshold)
    parser.add_argument(
        "--baseline", action="store_true", help="write this run as the comparison baseline"
    )
    parser.add_argument(
        "--baseline-file", type=Path, default=Path(settings.eval_report_dir) / "baseline.json"
    )
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    start = time.perf_counter()
    try:
        report = asyncio.run(run_evaluation(args.url, args.dataset, args.threshold))
        if not args.baseline:
            report = compare_baseline(report, args.baseline_file, args.tolerance)
        report["runner_duration_seconds"] = time.perf_counter() - start
        output = (
            args.output or Path(settings.eval_report_dir) / f"evaluation-{report['run_id']}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.baseline:
            args.baseline_file.parent.mkdir(parents=True, exist_ok=True)
            args.baseline_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "report": str(output),
                    "passed": report["passed"],
                    "metric_means": report["metric_means"],
                    "regression_comparison": report["regression_comparison"],
                },
                indent=2,
            )
        )
        if not report["passed"]:
            for record in report["cases"]:
                for metric, result in record["metrics"].items():
                    if not result["passed"]:
                        print(
                            f"FAIL {record['case_id']} {metric}: {result['reason']}",
                            file=sys.stderr,
                        )
        if report["regression_comparison"] and not report["regression_comparison"]["passed"]:
            for failure in report["regression_comparison"]["failures"]:
                print(f"REGRESSION: {failure}", file=sys.stderr)
        return (
            0
            if report["passed"]
            and (not report["regression_comparison"] or report["regression_comparison"]["passed"])
            else 1
        )
    except Exception as exc:
        logger.exception("evaluation run failed")
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
