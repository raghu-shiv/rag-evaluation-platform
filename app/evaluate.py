"""Repeatable DeepEval run against live responses from this FastAPI service."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict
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
from pydantic import ValidationError

from app.config import settings
from app.schemas import QueryResponse

logger = logging.getLogger(__name__)
METRIC_NAMES = ("faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall")


class MetricResult(TypedDict):
    status: Literal["completed", "error"]
    score: float | None
    passed: bool
    reason: str
    error_type: NotRequired[str]


class EvaluationRequestError(RuntimeError):
    """A query request failed for a specific dataset case."""


def load_dataset(path: Path) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
        required = {"id", "input", "expected_output", "expected_context", "category"}
        if not isinstance(item, dict) or not required <= item.keys():
            missing = sorted(required - item.keys()) if isinstance(item, dict) else sorted(required)
            raise ValueError(f"Dataset case at line {line_number} is missing fields: {missing}")
        if not all(isinstance(item[key], str) and item[key].strip() for key in required):
            raise ValueError(f"Dataset case at line {line_number} has empty or non-string fields")
        cases.append(item)
    if not cases:
        raise ValueError(f"Dataset is empty: {path}")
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


def evaluate_metrics(
    test_case: LLMTestCase, threshold: float, judge: GPTModel
) -> dict[str, MetricResult]:
    results: dict[str, MetricResult] = {}
    for name, metric in make_metrics(threshold, judge).items():
        try:
            metric.measure(test_case)
            results[name] = {
                "status": "completed",
                "score": float(metric.score),
                "passed": bool(metric.success),
                "reason": metric.reason or "",
            }
        except Exception as exc:
            logger.error("metric execution error metric=%s error_type=%s", name, type(exc).__name__)
            results[name] = {
                "status": "error",
                "score": None,
                "passed": False,
                "reason": str(exc) or repr(exc),
                "error_type": type(exc).__name__,
            }
    return results


def _metric_summary(
    cases: list[dict[str, Any]],
) -> tuple[dict[str, float | None], dict[str, dict[str, int]], bool]:
    means: dict[str, float | None] = {}
    statuses: dict[str, dict[str, int]] = {}
    thresholds_passed = True
    for name in METRIC_NAMES:
        results = [case["metrics"][name] for case in cases]
        completed_scores = [r["score"] for r in results if r["status"] == "completed"]
        errors = sum(r["status"] == "error" for r in results)
        failures = sum(r["status"] == "completed" and not r["passed"] for r in results)
        means[name] = statistics.mean(completed_scores) if completed_scores else None
        statuses[name] = {
            "completed": len(completed_scores),
            "errors": errors,
            "threshold_failures": failures,
        }
        if errors or failures:
            thresholds_passed = False
    return means, statuses, thresholds_passed


def _set_overall_status(report: dict[str, Any], regression_passed: bool | None) -> None:
    report["regression_passed"] = regression_passed
    report["passed"] = report["metric_thresholds_passed"] and (
        regression_passed is None or regression_passed
    )


async def run_evaluation(base_url: str, dataset_path: Path, threshold: float) -> dict[str, Any]:
    cases = load_dataset(dataset_path)
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if not settings.openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is required for DeepEval judge calls")
    judge = GPTModel(
        model=settings.openrouter_chat_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
    records: list[dict[str, Any]] = []
    async with httpx.AsyncClient(base_url=base_url, timeout=180) as client:
        for item in cases:
            case_id = item["id"]
            try:
                response = await client.post(
                    "/query",
                    json={"question": item["input"]},
                )
                response.raise_for_status()

                query_result = QueryResponse.model_validate(response.json())

            except httpx.HTTPStatusError as exc:
                detail = exc.response.text[:500]

                raise EvaluationRequestError(
                    f"Query failed for case '{case_id}': "
                    f"HTTP {exc.response.status_code}: {detail}"
                ) from exc

            except httpx.HTTPError as exc:
                raise EvaluationRequestError(
                    f"Query failed for case '{case_id}': "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            except (json.JSONDecodeError, ValidationError) as exc:
                raise EvaluationRequestError(
                    f"Invalid query response for case '{case_id}': "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            test_case = LLMTestCase(
                input=item["input"],
                actual_output=query_result.answer,
                expected_output=item["expected_output"],
                retrieval_context=[ctx.content for ctx in query_result.contexts],
                context=[item["expected_context"]],
            )
            metric_results = evaluate_metrics(test_case, threshold, judge)
            records.append(
    {
        "case_id": case_id,
        "category": item["category"],
        "input": item["input"],
        "expected_output": item["expected_output"],
        "actual_output": query_result.answer,
        "retrieval_context": [
            ctx.content for ctx in query_result.contexts
        ],
        "metrics": metric_results,
        "latency_ms": {
            "retrieval": query_result.retrieval_latency_ms,
            "generation": query_result.generation_latency_ms,
            "total": query_result.total_latency_ms,
        },
        "usage": query_result.usage.model_dump(),
    }
)
            logger.info("evaluated case %s", case_id)

    means, metric_statuses, metric_thresholds_passed = _metric_summary(records)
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
    report: dict[str, Any] = {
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
        "retrieval_mode": settings.retrieval_mode,
        "metric_thresholds": {name: threshold for name in METRIC_NAMES},
        "metric_means": means,
        "metric_execution_statuses": metric_statuses,
        "metric_thresholds_passed": metric_thresholds_passed,
        "regression_passed": None,
        "baseline_run_id": None,
        "metric_deltas": None,
        "regression_failures": [],
        "passed": metric_thresholds_passed,
        "latency_ms": latencies,
        "token_usage": usage_totals,
        "estimated_cost_usd": total_cost,
        "cases": records,
        "regression_comparison": None,
    }
    return report


def validate_baseline(
    current_report: dict[str, Any],
    baseline: dict[str, Any],
) -> None:
    """Validate that a baseline is suitable for regression comparison."""

    if not isinstance(baseline, dict):
        raise ValueError("Baseline report must be a JSON object.")

    if baseline.get("passed") is not True:
        raise ValueError(
            "Baseline evaluation did not pass. "
            "Create a new passing baseline before comparing regressions."
        )

    if baseline.get("metric_thresholds_passed") is not True:
        raise ValueError(
            "Baseline metric thresholds did not pass. "
            "A failed baseline cannot be used for regression comparison."
        )

    baseline_id = baseline.get("run_id")

    if not isinstance(baseline_id, str) or not baseline_id.strip():
        raise ValueError("Baseline report is missing a valid run_id.")

    current_dataset_hash = current_report.get("dataset", {}).get("sha256")
    baseline_dataset_hash = baseline.get("dataset", {}).get("sha256")

    if not current_dataset_hash or not baseline_dataset_hash:
        raise ValueError(
            "Dataset SHA-256 is missing from the current or baseline report."
        )

    if current_dataset_hash != baseline_dataset_hash:
        raise ValueError(
            "Dataset mismatch: current evaluation and baseline "
            "must use the same evaluation dataset."
        )

    # Retrieval mode is intentionally excluded because regression
    # experiments may deliberately change retrieval behavior.
    model_keys = (
        "provider",
        "base_url",
        "chat_model",
        "embedding_model",
        "evaluation_judge_model",
    )

    current_config = current_report.get("model_configuration")
    baseline_config = baseline.get("model_configuration")

    if not isinstance(current_config, dict) or not isinstance(
        baseline_config, dict
    ):
        raise ValueError(
            "Model configuration is missing from the current or baseline report."
        )

    for key in model_keys:
        current_value = current_config.get(key)
        baseline_value = baseline_config.get(key)

        if not current_value or not baseline_value:
            raise ValueError(
                f"Model configuration field '{key}' is missing "
                "from the current or baseline report."
            )

        if current_value != baseline_value:
            raise ValueError(
                f"Model configuration mismatch for '{key}': "
                f"current={current_value!r}, baseline={baseline_value!r}."
            )

    baseline_means = baseline.get("metric_means")

    if not isinstance(baseline_means, dict):
        raise ValueError("Baseline metric_means must be an object.")

    for name in METRIC_NAMES:
        score = baseline_means.get(name)

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError(
                f"Baseline metric '{name}' has an invalid or missing score."
            )


def compare_baseline(
    report: dict[str, Any], baseline_path: Path, tolerance: float
) -> dict[str, Any]:
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline not found: {baseline_path}. Run with --baseline first.")
    try:
        baseline = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Baseline file contains invalid JSON: {baseline_path}"
        ) from exc

    validate_baseline(report, baseline)

    deltas: dict[str, float | None] = {}
    failures: list[str] = []
    for name in METRIC_NAMES:
        current = report["metric_means"].get(name)
        previous = baseline["metric_means"].get(name)
        if current is None or previous is None:
            deltas[name] = None
            failures.append(
                f"{name} regression comparison unavailable because a metric mean is missing"
            )
        else:
            deltas[name] = current - previous
            if deltas[name] < -tolerance:
                failures.append(
                    f"{name} regressed by {-deltas[name]:.3f} (allowed {tolerance:.3f})"
                )
    comparison = {
        "baseline_run_id": baseline["run_id"],
        "tolerance": tolerance,
        "metric_deltas": deltas,
        "failures": failures,
        "passed": not failures,
    }
    report["regression_comparison"] = comparison
    report["baseline_run_id"] = baseline["run_id"]
    report["metric_deltas"] = deltas
    report["regression_failures"] = failures
    _set_overall_status(report, comparison["passed"])
    return report


def _print_metric_failures(report: dict[str, Any]) -> None:
    for case in report["cases"]:
        for name, result in case["metrics"].items():
            if result["status"] == "error":
                print(
                    f"METRIC ERROR {case['case_id']} {name} "
                    f"({result['error_type']}): {result['reason']}",
                    file=sys.stderr,
                )
            elif not result["passed"]:
                print(
                    f"THRESHOLD FAIL {case['case_id']} {name} "
                    f"(score={result['score']}): {result['reason']}",
                    file=sys.stderr,
                )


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
            compare_baseline(report, args.baseline_file, args.tolerance)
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
                    "metric_thresholds_passed": report["metric_thresholds_passed"],
                    "regression_passed": report["regression_passed"],
                    "passed": report["passed"],
                    "metric_means": report["metric_means"],
                    "regression_comparison": report["regression_comparison"],
                },
                indent=2,
            )
        )
        _print_metric_failures(report)
        if report["regression_failures"]:
            for failure in report["regression_failures"]:
                print(f"REGRESSION: {failure}", file=sys.stderr)
        return 0 if report["passed"] else 1
    except Exception as exc:
        logger.exception("evaluation run failed")
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
