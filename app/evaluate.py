"""Repeatable DeepEval run against live responses from this FastAPI service."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict
from uuid import uuid4

# DeepEval reads this setting during import and may otherwise perform telemetry calls.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "true")

import httpx
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import GPTModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import ValidationError

from app.config import settings
from app.evaluation_plan import (
    ABSTENTION_METRIC_NAMES,
    ANSWER_CORRECTNESS_NAME,
    METRIC_NAMES,
    evaluation_execution_plan,
    load_dataset,
)
from app.evaluation_plan import CORE_METRIC_NAMES as _CORE_METRIC_NAMES
from app.judge_usage import JudgeUsageRecorder, metric_request_scope
from app.metric_templates import (
    ANSWER_RELEVANCY_CRITERIA,
    METRIC_TEMPLATE_VERSIONS,
    RAGContextualPrecisionTemplate,
)
from app.schemas import QueryResponse

logger = logging.getLogger(__name__)
CORE_METRIC_NAMES = _CORE_METRIC_NAMES
EVALUATION_POLICY_VERSION = "7"


def _parse_tolerance(value: str) -> float:
    try:
        tolerance = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("tolerance must be a finite number >= 0") from exc
    if not math.isfinite(tolerance) or tolerance < 0:
        raise argparse.ArgumentTypeError("tolerance must be a finite number >= 0")
    return tolerance


def _validate_tolerance(tolerance: float) -> None:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite number >= 0")


def _validate_distinct_output_and_baseline_paths(
    output: Path | None, baseline_file: Path
) -> None:
    """Reject report paths that alias the baseline path before doing any work."""
    if output is None:
        return
    try:
        output_path = os.path.normcase(str(output.resolve()))
        baseline_path = os.path.normcase(str(baseline_file.resolve()))
    except OSError as exc:
        raise ValueError(f"Could not resolve output and baseline paths: {exc}") from exc
    if output_path == baseline_path:
        raise ValueError("--output and --baseline-file must resolve to different paths")
    try:
        output_exists = _path_exists_without_suppressing_errors(output)
        baseline_exists = _path_exists_without_suppressing_errors(baseline_file)
    except OSError as exc:
        raise ValueError(f"Could not inspect output and baseline paths: {exc}") from exc
    if output_exists and baseline_exists:
        try:
            same_file = os.path.samefile(output, baseline_file)
        except OSError as exc:
            raise ValueError(
                f"Could not verify that --output and --baseline-file are distinct files: {exc}"
            ) from exc
        if same_file:
            raise ValueError("--output and --baseline-file refer to the same file")


def _path_exists_without_suppressing_errors(path: Path) -> bool:
    try:
        path.stat()
    except FileNotFoundError:
        return False
    return True


class MetricResult(TypedDict):
    status: Literal["completed", "error", "not_applicable"]
    score: float | None
    passed: bool | None
    reason: str
    error_type: NotRequired[str]


class ContextualPrecisionVerdictCountError(RuntimeError):
    """The judge returned a different number of verdicts than retrieved nodes."""


class CardinalityValidatedContextualPrecisionMetric(ContextualPrecisionMetric):
    """Contextual Precision that rejects verdicts that cannot map to retrieved nodes."""

    def set_expected_retrieval_context_count(self, count: int) -> None:
        self._expected_retrieval_context_count = count

    def _calculate_score(self) -> float:
        expected = getattr(self, "_expected_retrieval_context_count", None)
        verdicts = getattr(self, "verdicts", None)
        if expected is not None:
            observed = len(verdicts) if isinstance(verdicts, list) else None
            if observed != expected:
                raise ContextualPrecisionVerdictCountError(
                    "Contextual Precision verdict count mismatch: "
                    f"expected {expected} verdict(s) for retrieved contexts, "
                    f"received {observed}."
                )
        return super()._calculate_score()


class EvaluationRequestError(RuntimeError):
    """A query request failed for a specific dataset case."""


def make_metrics(threshold: float, judge: GPTModel | None = None):
    if judge is None:
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required for DeepEval judge calls")
        judge = GPTModel(
            model=settings.openrouter_chat_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
    evaluation_params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.CONTEXT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
        SingleTurnParams.METADATA,
    ]
    return {
        "faithfulness": FaithfulnessMetric(threshold=threshold, model=judge),
        "answer_relevancy": GEval(
            name="Answer Relevancy",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.METADATA,
            ],
            criteria=ANSWER_RELEVANCY_CRITERIA,
            model=judge,
            threshold=threshold,
            async_mode=False,
        ),
        "contextual_precision": CardinalityValidatedContextualPrecisionMetric(
            threshold=threshold,
            model=judge,
            evaluation_template=RAGContextualPrecisionTemplate,
        ),
        "contextual_recall": ContextualRecallMetric(threshold=threshold, model=judge),
        "answer_correctness": GEval(
            name="Answer Correctness",
            evaluation_params=evaluation_params,
            criteria=(
                "Compare the actual answer with the expected answer for the question. "
                "Score semantic correctness, including yes/no polarity and all material facts. "
                "Do not penalize harmless wording changes or concise answers. Score 1.0 when "
                "the answer is materially correct and complete, a middle score when it is "
                "partially correct without a material contradiction, and 0.0 when it is wrong. "
                "Treat support by retrieved context separately from correctness against the "
                "expected answer; faithfulness evaluates support."
            ),
            model=judge,
            threshold=threshold,
            async_mode=False,
        ),
        "abstention_behavior": GEval(
            name="Abstention Behavior",
            evaluation_params=evaluation_params,
            criteria=(
                "Use the case's expected answerability metadata. When the source is "
                "unanswerable, the actual answer must refrain from asserting a specific "
                "unsupported answer. When the source is answerable, the answer should "
                "respond with the supported answer rather than abstain. A bare 'I don't "
                "know' is not correct for an answerable case. For an unanswerable case, "
                "this behavior check does not imply that the answer explained source absence."
            ),
            model=judge,
            threshold=threshold,
            async_mode=False,
        ),
        "source_absence_communication": GEval(
            name="Source Absence Communication",
            evaluation_params=evaluation_params,
            criteria=(
                "The case is explicitly marked unanswerable from the source. Score whether "
                "the actual answer clearly explains that the source or handbook does not "
                "state or contain the requested information. A bare 'I don't know' or "
                "generic refusal does not pass this check. Do not reward a fabricated answer."
            ),
            model=judge,
            threshold=threshold,
            async_mode=False,
        ),
    }


def evaluate_metrics(
    test_case: LLMTestCase,
    threshold: float,
    judge: GPTModel,
    case_metadata: dict[str, str] | None = None,
) -> dict[str, MetricResult]:
    case_metadata = case_metadata or {"answerability": "answerable"}
    results: dict[str, MetricResult] = {}
    has_retrieval_context = bool(test_case.retrieval_context)
    for name, metric in make_metrics(threshold, judge).items():
        if name in {"faithfulness", "contextual_precision"} and not has_retrieval_context:
            metric_name = "Faithfulness" if name == "faithfulness" else "Contextual Precision"
            evidence_text = (
                "no retrieved evidence exists against which faithfulness can be evaluated"
                if name == "faithfulness"
                else (
                    "no retrieved contexts were available; "
                    "contextual precision cannot be calculated"
                )
            )
            results[name] = {
                "status": "not_applicable",
                "score": None,
                "passed": None,
                "reason": f"{metric_name} is not applicable because {evidence_text}.",
            }
            continue
        if (
            name == "source_absence_communication"
            and case_metadata["answerability"] != "unanswerable"
        ):
            results[name] = {
                "status": "not_applicable",
                "score": None,
                "passed": None,
                "reason": "Case is answerable; abstention checks do not apply.",
            }
            continue
        if isinstance(metric, CardinalityValidatedContextualPrecisionMetric):
            metric.set_expected_retrieval_context_count(len(test_case.retrieval_context or []))
        try:
            with metric_request_scope(
                str(case_metadata.get("id")) if case_metadata.get("id") else None,
                name,
            ):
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


def _normalized_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _answer_polarity(answer: str) -> str | None:
    """Return an explicit answer stance when common yes/no language is present."""
    opening = re.split(r"[.!?;]", answer, maxsplit=1)[0]
    raw_opening = opening.casefold()
    opening = _normalized_text(opening)
    if not opening:
        return None
    first = opening.split()[0]
    if first in {"no", "nope", "nah", "not", "never"}:
        return "negative"
    if first in {"yes", "yeah", "yep", "correct", "affirmative"}:
        return "affirmative"
    if re.search(r"\b(?:does|do|is|are|can)n['’]t\b", raw_opening):
        return "negative"
    negative_markers = (
        "does not", "do not", "is not", "are not", "cannot", "can't", "doesn't",
        "don't", "isn't", "aren't", "never", "prohibited", "forbidden", "not allowed",
    )
    if any(marker in opening for marker in negative_markers):
        return "negative"
    affirmative_markers = ("is allowed", "are allowed", "may ", "can ", "provides", "offers")
    if any(marker in f"{opening} " for marker in affirmative_markers):
        return "affirmative"
    # Keep this local so an answer's caveat does not determine its opening stance.
    if "no " in opening:
        return "negative"
    return None


def _contains_fact(answer: str, fact: str) -> bool:
    normalized_answer = f" {_normalized_text(answer)} "
    normalized_fact = _normalized_text(fact)
    return bool(normalized_fact) and f" {normalized_fact} " in normalized_answer


def _deterministic_answer_validation(item: dict[str, Any], answer: str) -> dict[str, Any]:
    """Check explicit polarity and optional lexical fact constraints without a judge."""
    failures: list[str] = []
    checks: list[str] = []
    indeterminate = False
    expected_polarity = item.get("expected_answer_polarity", "not_applicable")
    if expected_polarity in {"affirmative", "negative"}:
        observed = _answer_polarity(answer)
        if observed is None:
            checks.append("polarity_indeterminate")
            indeterminate = True
        else:
            checks.append("polarity_checked")
            if observed != expected_polarity:
                failures.append(
                    f"expected {expected_polarity} polarity but detected {observed} polarity"
                )

    for fact in item.get("required_facts", []):
        alternatives = [fact] if isinstance(fact, str) else fact
        if not any(_contains_fact(answer, alternative) for alternative in alternatives):
            failures.append(f"missing required fact: {alternatives!r}")
        checks.append("required_fact_checked")
    for claim in item.get("forbidden_claims", []):
        if _contains_fact(answer, claim):
            failures.append(f"contains forbidden claim: {claim}")
        checks.append("forbidden_claim_checked")

    if failures:
        status = "failed"
    elif indeterminate:
        status = "indeterminate"
    else:
        status = "passed" if checks else "not_applicable"
    return {
        "status": status,
        "passed": False if failures else None if indeterminate else True if checks else None,
        "expected_polarity": expected_polarity,
        "observed_polarity": _answer_polarity(answer),
        "checks": checks,
        "failures": failures,
    }


def _classify_answer_correctness(
    metrics: dict[str, MetricResult], threshold: float
) -> str:
    correctness = metrics[ANSWER_CORRECTNESS_NAME]
    if correctness["status"] == "error":
        return "judge_error"
    if correctness["status"] != "completed":
        return "judge_error"
    score = correctness["score"]
    passed = correctness["passed"]
    if score is not None and (score >= threshold) != passed:
        return "judge_error"
    if score is not None and score >= threshold and passed:
        # A passing structured score is authoritative for this classification. The free-text
        # explanation is retained verbatim for diagnostics but cannot override the score.
        return "correct"
    if score == 0:
        return "incorrect"
    reason = correctness["reason"].casefold()
    partial_cues = ("partially correct", "incomplete", "omits", "missing a material", "only some")
    if any(cue in reason for cue in partial_cues):
        return "partially_correct"
    # A low nonzero score without a clear rationale is not safely classifiable.
    return "needs_adjudication"


def _grounding_status(metrics: dict[str, MetricResult]) -> str:
    faithfulness = metrics["faithfulness"]
    if faithfulness["status"] == "not_applicable":
        return "not_applicable"
    if faithfulness["status"] != "completed":
        return "judge_error"
    return "supported" if faithfulness["passed"] else "unsupported"


def _abstention_summary(metrics: dict[str, MetricResult], answerability: str) -> dict[str, Any]:
    behavior = metrics["abstention_behavior"]
    communication = metrics["source_absence_communication"]
    source_absence_applicable = answerability == "unanswerable"
    statuses = {behavior["status"]}
    if source_absence_applicable:
        statuses.add(communication["status"])
    status = "error" if "error" in statuses else "completed"
    passed = (
        status == "completed"
        and bool(behavior["passed"])
        and (not source_absence_applicable or bool(communication["passed"]))
    )
    return {
        "status": status,
        "passed": passed,
        "expected_response_behavior": "abstain" if source_absence_applicable else "answer",
        "behavior_check_passed": behavior["passed"] if behavior["status"] == "completed" else None,
        "communicates_source_absence": (
            communication["passed"]
            if source_absence_applicable and communication["status"] == "completed"
            else None
        ),
        "reason": {
            "abstention_behavior": behavior["reason"],
            "source_absence_communication": (
                communication["reason"] if source_absence_applicable else None
            ),
        },
    }


def _rationale_describes_relevance(reason: str) -> bool:
    """Recognize affirmative relevance statements, not bare phrase substrings."""
    affirmative_phrases = (
        "is a clear and relevant answer",
        "provides a clear and relevant answer",
        "provided a clear and relevant answer",
        "gives a clear and relevant answer",
        "is a relevant answer to the question",
        "provides a relevant answer to the question",
        "directly addresses the question",
        "directly addressed the question",
        "directly answers the question",
        "provides a clear and direct answer",
        "is a clear and direct answer",
        "provides a direct answer to the question",
        "provided a direct answer to the question",
        "gives a direct answer to the question",
        "gave a direct answer to the question",
        "is a direct answer to the question",
        "answers the question directly",
    )
    folded_reason = reason.casefold()
    return any(
        re.search(rf"\b{re.escape(phrase)}\b", folded_reason)
        for phrase in affirmative_phrases
    )


def _judge_inconsistencies(cases: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    """Classify failed metric evidence without treating answer overlap as proof."""
    findings: list[dict[str, Any]] = []
    partial_or_supplementary = (
        "irrelevant supplementary",
        "irrelevant additional",
        "irrelevant information",
        "extraneous information",
    )
    contradiction_reason_patterns = (
        "contradicts the question",
        "contradict the question",
        "contradicts the input",
        "contradict the input",
        "contradicts what the question asks",
        "contradict what the question asks",
        "opposite of the expected answer",
    )
    irrelevant_context_patterns = (
        "context is irrelevant",
        "node is irrelevant",
        "retrieved context is irrelevant",
    )
    for case in cases:
        case_metrics = case.get("metrics")
        if not isinstance(case_metrics, dict):
            continue
        for metric_name, result in case_metrics.items():
            if result["status"] != "completed":
                continue
            score = result["score"]
            # A score/status disagreement is objective evidence that the result itself
            # is malformed, rather than a semantic disagreement with its rationale.
            score_disagrees = score is not None and (
                (score >= threshold and not result["passed"])
                or (score < threshold and result["passed"])
            )
            reason = result["reason"].casefold()
            if result["passed"] and not score_disagrees:
                continue
            evidence: list[str] = []
            actual = case["actual_output"]
            expected_polarity = case.get("expected_answer_polarity", "not_applicable")
            observed_polarity = _answer_polarity(actual)
            polarity_matches = (
                expected_polarity in {"affirmative", "negative"}
                and observed_polarity == expected_polarity
            )
            reason_describes_relevance = _rationale_describes_relevance(reason)
            reason_conflicts_with_polarity = (
                metric_name == "answer_relevancy"
                and polarity_matches
                and any(phrase in reason for phrase in contradiction_reason_patterns)
            )
            if metric_name == "answer_relevancy":
                if reason_conflicts_with_polarity:
                    evidence.append("deterministic answer polarity agrees with dataset metadata")
                if case["metrics"].get(ANSWER_CORRECTNESS_NAME, {}).get("passed") is True:
                    evidence.append("answer-correctness judge passed")
            elif metric_name == "contextual_precision":
                expected_context = _normalized_text(case["expected_context"])
                actual_contexts = " ".join(
                    _normalized_text(context) for context in case["retrieval_context"]
                )
                if expected_context and expected_context in actual_contexts:
                    evidence.append("expected context text overlaps retrieved context")

            if score_disagrees:
                category = "confirmed_inconsistency"
                evidence.append(
                    "metric score and pass status disagree with the configured threshold"
                )
            elif reason_conflicts_with_polarity:
                category = "suspected_inconsistency"
                evidence.append(
                    "answer polarity matches dataset metadata but the rationale "
                    "calls it contradictory"
                )
            elif reason_describes_relevance:
                category = "suspected_inconsistency"
                evidence.append("failed metric rationale also describes the answer as relevant")
            elif (
                metric_name == "contextual_precision"
                and evidence
                and any(phrase in reason for phrase in irrelevant_context_patterns)
            ):
                category = "suspected_inconsistency"
                evidence.append(
                    "rationale calls an answer-bearing expected context irrelevant"
                )
            elif metric_name == "answer_relevancy" and any(
                phrase in reason for phrase in partial_or_supplementary
            ):
                category = "legitimate_metric_failure"
                evidence.append("reason identifies irrelevant supplementary content")
            elif metric_name == "contextual_precision" and evidence:
                category = "suspected_inconsistency"
            else:
                category = "insufficient_evidence"
                evidence.append("available evidence does not establish a contradiction")

            findings.append(
                {
                    "case_id": case["case_id"],
                    "metric": metric_name,
                    "score": score,
                    "threshold": threshold,
                    "reason": result["reason"],
                    "evidence": evidence,
                    "category": category,
                    "status": (
                        {
                            "confirmed_inconsistency": "requires_adjudication",
                            "suspected_inconsistency": "requires_adjudication",
                            "insufficient_evidence": "diagnostic_only",
                            "legitimate_metric_failure": "resolved_metric_failure",
                        }[category]
                    ),
                }
            )
    return findings


def _metric_summary(
    cases: list[dict[str, Any]],
) -> tuple[dict[str, float | None], dict[str, dict[str, Any]], bool]:
    means: dict[str, float | None] = {}
    statuses: dict[str, dict[str, Any]] = {}
    thresholds_passed = True
    for name in METRIC_NAMES:
        results = [case.get("metrics", {}).get(name) for case in cases]
        completed_scores = [
            result["score"]
            for result in results
            if isinstance(result, dict)
            and result.get("status") == "completed"
            and isinstance(result.get("score"), (int, float))
            and not isinstance(result.get("score"), bool)
            and math.isfinite(result["score"])
        ]
        errors = sum(
            isinstance(result, dict) and result.get("status") == "error"
            for result in results
        )
        failures = sum(
            isinstance(result, dict)
            and result.get("status") == "completed"
            and result.get("passed") is False
            for result in results
        )
        not_applicable = sum(
            isinstance(result, dict) and result.get("status") == "not_applicable"
            for result in results
        )
        missing = sum(
            not isinstance(result, dict)
            or result.get("status") not in {"completed", "error", "not_applicable"}
            or (
                result.get("status") == "completed"
                and (
                    not isinstance(result.get("score"), (int, float))
                    or isinstance(result.get("score"), bool)
                    or not math.isfinite(result["score"])
                    or not isinstance(result.get("passed"), bool)
                )
            )
            or (
                result.get("status") == "not_applicable"
                and (result.get("score") is not None or result.get("passed") is not None)
            )
            for result in results
        )
        means[name] = statistics.mean(completed_scores) if completed_scores else None
        applicable = len(completed_scores) + errors
        if errors or failures or missing:
            threshold_status = "failed"
        elif not completed_scores:
            threshold_status = "not_applicable"
        else:
            threshold_status = "passed"
        statuses[name] = {
            "completed": len(completed_scores),
            "errors": errors,
            "threshold_failures": failures,
            "not_applicable": not_applicable,
            "missing": missing,
            "applicable_denominator": applicable,
            "mean_denominator": len(completed_scores),
            "case_count": len(cases),
            "threshold_status": threshold_status,
        }
        if threshold_status == "failed" or (
            threshold_status == "not_applicable" and name != "source_absence_communication"
        ):
            thresholds_passed = False
    return means, statuses, thresholds_passed


def _retrieval_coverage_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    per_case: list[dict[str, Any]] = []
    for case in cases:
        answerability = case.get("answerability", "unknown")
        contexts = case.get("retrieval_context")
        context_count = len(contexts) if isinstance(contexts, list) else None
        if answerability == "unanswerable":
            status = "not_applicable"
            reason = "Retrieval coverage applies only to answerable evaluation cases."
        elif answerability == "answerable" and context_count is not None and context_count > 0:
            status = "passed"
            reason = "At least one retrieved context is available for this answerable case."
        else:
            status = "failed"
            if answerability != "answerable":
                reason = (
                    "Answerability metadata is missing or invalid; "
                    "retrieval coverage cannot pass."
                )
            elif context_count is None:
                reason = "Retrieved context count is unavailable for this answerable case."
            else:
                reason = "Answerable case has no retrieved contexts."
        per_case.append(
            {
                "case_id": case.get("case_id"),
                "expected_answerability": answerability,
                "actual_context_count": context_count,
                "status": status,
                "reason": reason,
            }
        )
    failures = [result for result in per_case if result["status"] == "failed"]
    applicable_count = sum(result["status"] != "not_applicable" for result in per_case)
    passed_count = sum(result["status"] == "passed" for result in per_case)
    not_applicable_count = len(per_case) - applicable_count
    return {
        "status": "failed" if failures else "passed" if applicable_count else "not_applicable",
        "passed": not failures,
        "case_count": len(per_case),
        "applicable_case_count": applicable_count,
        "passed_case_count": passed_count,
        "failed_case_count": len(failures),
        "not_applicable_case_count": not_applicable_count,
        "cases": per_case,
        "failed_cases": failures,
    }


def _finalize_execution_plan(
    plan: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Add observed metric calls and skipped cases after retrieval has completed."""
    actual_calls: dict[str, int] = {}
    actual_skipped: dict[str, list[str]] = {name: [] for name in METRIC_NAMES}
    for name in METRIC_NAMES:
        actual_calls[name] = 0
    for case in records:
        for name in METRIC_NAMES:
            result = case.get("metrics", {}).get(name)
            if not isinstance(result, dict) or result.get("status") == "not_applicable":
                actual_skipped[name].append(case.get("case_id", "unknown"))
            elif result.get("status") in {"completed", "error"}:
                actual_calls[name] += 1
    return {
        **plan,
        "preflight_is_upper_bound": True,
        "retrieval_context_dependent_metrics": ["faithfulness", "contextual_precision"],
        "actual_metric_measure_calls_by_metric": actual_calls,
        "actual_total_metric_measure_calls": sum(actual_calls.values()),
        "actual_skipped_metrics_by_case": {
            name: case_ids for name, case_ids in actual_skipped.items() if case_ids
        },
    }


def _set_overall_status(report: dict[str, Any], regression_passed: bool | None) -> None:
    report["regression_passed"] = regression_passed
    gate = report.get("quality_gate")
    if gate is None:
        checks_passed = report["metric_thresholds_passed"] and (
            regression_passed is None or regression_passed
        )
    else:
        gate["regression_passed"] = regression_passed
        gate["checks"]["regression_passed"] = regression_passed
        checks_passed = all(value is not False for value in gate["checks"].values())
        gate["passed"] = checks_passed
    report["passed"] = checks_passed


def _quality_gate(
    records: list[dict[str, Any]],
    metric_thresholds_passed: bool,
    retrieval_coverage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metric_threshold_failures: list[dict[str, Any]] = []
    answer_correctness_failures: list[dict[str, Any]] = []
    abstention_failures: list[dict[str, Any]] = []
    judge_execution_errors: list[dict[str, Any]] = []
    missing_metric_results: list[dict[str, str]] = []
    metric_applicable_results = dict.fromkeys(METRIC_NAMES, 0)
    for case in records:
        metrics = case.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        for name in METRIC_NAMES:
            result = metrics.get(name)
            if not isinstance(result, dict) or result.get("status") not in {
                "completed",
                "error",
                "not_applicable",
            }:
                missing_metric_results.append({"case_id": case["case_id"], "metric": name})
                continue
            if result["status"] in {"completed", "error"}:
                metric_applicable_results[name] += 1
            if result["status"] == "error":
                judge_execution_errors.append(
                    {
                        "case_id": case["case_id"],
                        "metric": name,
                        "error_type": result.get("error_type"),
                        "reason": result["reason"],
                    }
                )
            elif result["status"] == "completed" and not result["passed"]:
                failure = {
                    "case_id": case["case_id"],
                    "metric": name,
                    "score": result["score"],
                    "reason": result["reason"],
                }
                metric_threshold_failures.append(failure)
        classification = case.get("answer_correctness_class", "judge_error")
        if classification != "correct":
            correctness_result = metrics.get(ANSWER_CORRECTNESS_NAME, {})
            answer_correctness_failures.append(
                {
                    "case_id": case["case_id"],
                    "metric": ANSWER_CORRECTNESS_NAME,
                    "score": correctness_result.get("score"),
                    "reason": correctness_result.get("reason", "Metric result is missing."),
                    "classification": classification,
                }
            )
        deterministic = case.get("deterministic_answer_validation", {})
        if deterministic.get("status") in {"failed", "indeterminate"}:
            answer_correctness_failures.append(
                {
                    "case_id": case["case_id"],
                    "metric": "deterministic_answer_validation",
                    "status": deterministic["status"],
                    "failures": deterministic["failures"],
                }
            )
        abstention = case.get("abstention_correctness", {"status": "error", "reason": "missing"})
        if abstention["status"] == "error":
            abstention_failures.append({"case_id": case["case_id"], "reason": abstention["reason"]})
        elif abstention["status"] == "completed" and not abstention["passed"]:
            abstention_failures.append({"case_id": case["case_id"], "reason": abstention["reason"]})
    non_applicable_metrics = [
        name
        for name, count in metric_applicable_results.items()
        if count == 0 and name != "source_absence_communication"
    ]
    retrieval_coverage = retrieval_coverage or _retrieval_coverage_summary(records)
    retrieval_coverage_failures = retrieval_coverage.get("failed_cases", [])
    all_inconsistencies = _judge_inconsistencies(
        records, records[0].get("metric_threshold", 0.7) if records else 0.7
    )
    blocking_inconsistencies = [
        item
        for item in all_inconsistencies
        if item["category"] not in {"insufficient_evidence", "legitimate_metric_failure"}
    ]
    answer_correctness_passed = not answer_correctness_failures
    abstention_passed = not abstention_failures
    judge_errors_passed = not judge_execution_errors
    judge_consistency_passed = not blocking_inconsistencies
    metric_results_complete_passed = not missing_metric_results
    metric_applicability_passed = not non_applicable_metrics
    checks = {
        "metric_thresholds_passed": metric_thresholds_passed,
        "metric_results_complete_passed": metric_results_complete_passed,
        "metric_applicability_passed": metric_applicability_passed,
        "retrieval_coverage_passed": not retrieval_coverage_failures,
        "answer_correctness_passed": answer_correctness_passed,
        "abstention_passed": abstention_passed,
        "judge_execution_errors_passed": judge_errors_passed,
        "judge_consistency_passed": judge_consistency_passed,
    }
    return {
        "checks": checks,
        "metric_threshold_failures": metric_threshold_failures,
        "missing_metric_results": missing_metric_results,
        "metrics_without_applicable_results": non_applicable_metrics,
        "retrieval_coverage_failures": retrieval_coverage_failures,
        "answer_correctness_failures": answer_correctness_failures,
        "abstention_failures": abstention_failures,
        "judge_execution_errors": judge_execution_errors,
        "judge_inconsistencies_requiring_adjudication": all_inconsistencies,
        "regression_passed": None,
        "passed": all(checks.values()),
        "rules": [
            "Every applicable metric result must complete and pass its configured threshold.",
            "A metric with no applicable completed or error result cannot satisfy its threshold.",
            "Missing metric results fail the gate rather than being treated as not applicable.",
            "Every answerable case must return at least one retrieval context.",
            "Empty retrieval for a genuinely unanswerable case is not a "
            "retrieval-coverage failure.",
            "Answer correctness and applicable abstention checks must pass.",
            "Judge execution errors fail the gate.",
            "Confirmed and suspected judge inconsistencies require adjudication and fail the gate.",
            "Insufficient-evidence findings are diagnostic only; metric threshold failures "
            "remain independently blocking.",
            "Legitimate metric failures are reported separately and remain subject to "
            "metric thresholds.",
            "For normal runs, baseline regression comparison must also pass.",
        ],
    }


async def run_evaluation(base_url: str, dataset_path: Path, threshold: float) -> dict[str, Any]:
    cases = load_dataset(dataset_path)
    execution_plan = evaluation_execution_plan(cases)
    logger.info("evaluation execution plan: %s", json.dumps(execution_plan))
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    async with AsyncExitStack() as client_stack:
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required for DeepEval judge calls")
        recorder = JudgeUsageRecorder()
        judge_http_client = client_stack.enter_context(
            httpx.Client(event_hooks=recorder.sync_event_hooks())
        )
        judge_async_http_client = await client_stack.enter_async_context(
            httpx.AsyncClient(event_hooks=recorder.async_event_hooks())
        )
        judge = GPTModel(
            model=settings.openrouter_chat_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            http_client=judge_http_client,
            async_http_client=judge_async_http_client,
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
                        f"Query failed for case '{case_id}': HTTP "
                        f"{exc.response.status_code}: {detail}"
                    ) from exc

                except httpx.HTTPError as exc:
                    raise EvaluationRequestError(
                        f"Query failed for case '{case_id}': {type(exc).__name__}: {exc}"
                    ) from exc

                except (json.JSONDecodeError, ValidationError) as exc:
                    raise EvaluationRequestError(
                        f"Invalid query response for case '{case_id}': {type(exc).__name__}: {exc}"
                    ) from exc

                test_case = LLMTestCase(
                    input=item["input"],
                    actual_output=query_result.answer,
                    expected_output=item["expected_output"],
                    retrieval_context=[ctx.content for ctx in query_result.contexts],
                    context=[item["expected_context"]],
                    metadata={
                        "answerability": item["answerability"],
                        "expected_answer_polarity": item["expected_answer_polarity"],
                    },
                )
                metric_results = evaluate_metrics(test_case, threshold, judge, item)
                answer_correctness_class = _classify_answer_correctness(metric_results, threshold)
                grounding_status = _grounding_status(metric_results)
                deterministic_validation = _deterministic_answer_validation(
                    item, query_result.answer
                )
                abstention_result = _abstention_summary(metric_results, item["answerability"])
                retrieval_context = [ctx.content for ctx in query_result.contexts]
                retrieval_coverage_case = _retrieval_coverage_summary(
                    [
                        {
                            "case_id": case_id,
                            "answerability": item["answerability"],
                            "retrieval_context": retrieval_context,
                        }
                    ]
                )["cases"][0]
                records.append(
                    {
                        "case_id": case_id,
                        "category": item["category"],
                        "answerability": item["answerability"],
                        "expected_answer_polarity": item["expected_answer_polarity"],
                        "input": item["input"],
                        "expected_output": item["expected_output"],
                        "required_facts": item.get("required_facts", []),
                        "forbidden_claims": item.get("forbidden_claims", []),
                        "actual_output": query_result.answer,
                        "expected_context": item["expected_context"],
                        "retrieval_context": retrieval_context,
                        "actual_retrieval_context": [
                            ctx.model_dump(mode="json") for ctx in query_result.contexts
                        ],
                        "retrieval_coverage": retrieval_coverage_case,
                        "answer_correctness_class": answer_correctness_class,
                        "grounding_status": grounding_status,
                        "deterministic_answer_validation": deterministic_validation,
                        "abstention_correctness": abstention_result,
                        "metrics": metric_results,
                        "metric_threshold": threshold,
                        "latency_ms": {
                            "retrieval": query_result.retrieval_latency_ms,
                            "generation": query_result.generation_latency_ms,
                            "total": query_result.total_latency_ms,
                        },
                        "usage": query_result.usage.model_dump(),
                        "usage_fields_present": sorted(query_result.usage.model_fields_set),
                    }
                )
                logger.info("evaluated case %s", case_id)

    means, metric_statuses, metric_thresholds_passed = _metric_summary(records)
    execution_plan = _finalize_execution_plan(execution_plan, records)
    retrieval_coverage = _retrieval_coverage_summary(records)
    inconsistencies = _judge_inconsistencies(records, threshold)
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
    application_cost_values = [value for value in cost_values if value is not None]
    application_cost_complete = len(application_cost_values) == len(cost_values)
    application_estimated_cost = (
        sum(application_cost_values) if application_cost_values else None
    )
    application_usage_complete = all(
        set(r["usage_fields_present"])
        >= {"prompt_tokens", "completion_tokens", "total_tokens", "embedding_tokens"}
        for r in records
    )
    application_usage = {
            "accounting_status": (
                "query_response_usage_complete" if application_usage_complete else "partial"
            ),
            "query_response_usage_complete": application_usage_complete,
            "provider_attempt_accounting_complete": False,
            "usage_source": "successful_application_query_responses",
        "case_count": len(records),
        "missing_usage_case_ids": [
            r["case_id"]
            for r in records
            if not set(r["usage_fields_present"])
            >= {"prompt_tokens", "completion_tokens", "total_tokens", "embedding_tokens"}
        ],
        "token_totals": usage_totals,
    }
    judge_usage = recorder.summary(
        requested_model=settings.openrouter_chat_model,
        input_price_per_million=settings.model_input_usd_per_1m_tokens,
        output_price_per_million=settings.model_output_usd_per_1m_tokens,
    )
    judge_estimated_cost = judge_usage["judge_estimated_cost_usd"]
    judge_provider_cost = judge_usage["judge_provider_reported_cost_usd"]
    judge_cost = (
        judge_provider_cost
        if judge_usage["provider_cost_status"] == "complete"
        else judge_estimated_cost
        if judge_usage["estimated_cost_status"] == "complete_estimate"
        else None
    )
    judge_cost_source = (
        "provider_reported"
        if judge_usage["provider_cost_status"] == "complete"
        else "configured_token_price_estimate"
        if judge_usage["estimated_cost_status"] == "complete_estimate"
        else "unavailable"
    )
    known_cost_components = [
        value for value in (application_estimated_cost, judge_cost) if value is not None
    ]
    partial_total_cost = sum(known_cost_components) if known_cost_components else None
    total_cost_complete = (
        application_cost_complete
        and application_estimated_cost is not None
        and application_usage_complete
        and application_usage["provider_attempt_accounting_complete"]
        and judge_cost is not None
    )
    total_cost = partial_total_cost if total_cost_complete else None
    cost_accounting_warnings = []
    if not application_usage_complete:
        cost_accounting_warnings.append(
            "Application token usage is missing for one or more cases."
        )
    cost_accounting_warnings.append(
        "Application provider retries or failed attempts are not visible in query response usage."
    )
    if not judge_usage["usage_complete"]:
        cost_accounting_warnings.append(
            "Judge token usage is incomplete; judge estimated cost may be unavailable."
        )
    if judge_usage["unattributed_attempt_count"]:
        cost_accounting_warnings.append(
            "One or more judge HTTP attempts could not be attributed to a case and metric."
        )
    if judge_usage["instrumentation_error_count"]:
        cost_accounting_warnings.append(
            "One or more judge usage instrumentation events could not be recorded."
        )
    if not application_cost_complete:
        cost_accounting_warnings.append(
            "Application estimated cost is incomplete because pricing or usage is unavailable."
        )
    if judge_cost is None:
        cost_accounting_warnings.append(
            "Judge cost is unavailable because usage/pricing is incomplete and no complete "
            "provider-reported cost total was returned."
        )
    model_configuration = {
        "provider": "openrouter",
        "base_url": settings.openrouter_base_url,
        "chat_model": settings.openrouter_chat_model,
        "embedding_model": settings.openrouter_embedding_model,
        "evaluation_judge_model": settings.openrouter_chat_model,
        "retrieval_mode": settings.retrieval_mode,
    }
    report: dict[str, Any] = {
        "run_id": str(uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": {"path": str(dataset_path), "sha256": digest, "case_count": len(cases)},
        "model_configuration": model_configuration,
        "judge_model_configuration": {
            "provider": model_configuration["provider"],
            "base_url": model_configuration["base_url"],
            "model": settings.openrouter_chat_model,
            "configured_for_metrics": list(METRIC_NAMES),
            "actual_provider_routed_model_per_result": None,
        },
        "metric_model_configuration": {
            name: {
                "provider": model_configuration["provider"],
                "base_url": model_configuration["base_url"],
                "model": settings.openrouter_chat_model,
                **(
                    {"evaluation_template": METRIC_TEMPLATE_VERSIONS[name]}
                    if name in METRIC_TEMPLATE_VERSIONS
                    else {}
                ),
            }
            for name in METRIC_NAMES
        },
        "retrieval_mode": settings.retrieval_mode,
        "metric_thresholds": {name: threshold for name in METRIC_NAMES},
        "metric_means": means,
        "metric_execution_statuses": metric_statuses,
        "retrieval_coverage": retrieval_coverage,
        "metric_thresholds_passed": metric_thresholds_passed,
        "regression_passed": None,
        "baseline_run_id": None,
        "metric_deltas": None,
        "regression_failures": [],
        "passed": metric_thresholds_passed,
        "latency_ms": latencies,
        "application_usage": application_usage,
        "judge_usage": judge_usage,
        "application_estimated_cost_usd": application_estimated_cost,
        "application_estimated_cost_status": (
            "response_usage_estimate" if application_estimated_cost is not None else "unavailable"
        ),
        "judge_estimated_cost_usd": judge_estimated_cost,
        "judge_estimated_cost_source": (
            "configured_token_price_estimate"
            if judge_estimated_cost is not None
            else "unavailable"
        ),
        "judge_provider_reported_cost_usd": judge_provider_cost,
        "judge_cost_source": judge_cost_source,
        "total_estimated_cost_usd": partial_total_cost,
        "estimated_cost_status": (
            "complete"
            if total_cost_complete
            else "partial"
            if partial_total_cost is not None
            else "unavailable"
        ),
        "cost_accounting_warnings": cost_accounting_warnings,
        "token_usage": usage_totals,
        "estimated_cost_usd": total_cost,
        "evaluation_metadata": {
            "policy_version": EVALUATION_POLICY_VERSION,
            "metric_template_versions": METRIC_TEMPLATE_VERSIONS,
            "execution_plan": execution_plan,
            "deepeval_version": version("deepeval"),
        "judge_token_usage": judge_usage["token_totals"],
        "judge_estimated_cost_usd": judge_estimated_cost,
        "judge_accounting_status": judge_usage["accounting_status"],
            "judge_inconsistencies_requiring_adjudication": inconsistencies,
        },
        "cases": records,
        "regression_comparison": None,
    }
    report["quality_gate"] = _quality_gate(
        records, metric_thresholds_passed, retrieval_coverage
    )
    _set_overall_status(report, None)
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

    baseline_cases = baseline.get("cases")
    if not isinstance(baseline_cases, list) or not baseline_cases:
        raise ValueError("Baseline report is missing case-level metric results.")
    if any(
        not isinstance(case, dict)
        or not isinstance(case.get("case_id"), str)
        or not isinstance(case.get("metrics"), dict)
        for case in baseline_cases
    ):
        raise ValueError("Baseline case-level results contain an invalid case or metrics object.")
    baseline_case_ids = [case["case_id"] for case in baseline_cases]
    if len(baseline_case_ids) != len(set(baseline_case_ids)):
        raise ValueError("Baseline case-level results contain duplicate case IDs.")

    current_dataset_hash = current_report.get("dataset", {}).get("sha256")
    baseline_dataset_hash = baseline.get("dataset", {}).get("sha256")

    if not current_dataset_hash or not baseline_dataset_hash:
        raise ValueError("Dataset SHA-256 is missing from the current or baseline report.")

    if current_dataset_hash != baseline_dataset_hash:
        raise ValueError(
            "Dataset mismatch: current evaluation and baseline "
            "must use the same evaluation dataset."
        )

    current_metadata = current_report.get("evaluation_metadata")
    baseline_metadata = baseline.get("evaluation_metadata")
    if not isinstance(current_metadata, dict) or not isinstance(baseline_metadata, dict):
        raise ValueError("Evaluation metadata is missing from the current or baseline report.")
    if current_metadata.get("policy_version") != baseline_metadata.get("policy_version"):
        raise ValueError("Evaluation policy version mismatch between current run and baseline.")
    if current_metadata.get("deepeval_version") != baseline_metadata.get("deepeval_version"):
        raise ValueError("DeepEval version mismatch between current run and baseline.")

    current_thresholds = current_report.get("metric_thresholds")
    baseline_thresholds = baseline.get("metric_thresholds")
    if not isinstance(current_thresholds, dict) or not isinstance(baseline_thresholds, dict):
        raise ValueError("Metric thresholds are missing from the current or baseline report.")
    if current_thresholds != baseline_thresholds:
        raise ValueError("Metric threshold mismatch between current run and baseline.")

    for field in ("metric_model_configuration", "judge_model_configuration"):
        current_metric_configuration = current_report.get(field)
        baseline_metric_configuration = baseline.get(field)
        if not isinstance(current_metric_configuration, dict) or not isinstance(
            baseline_metric_configuration, dict
        ):
            raise ValueError(f"{field} is missing from the current or baseline report.")
        if current_metric_configuration != baseline_metric_configuration:
            raise ValueError(f"{field} mismatch between current run and baseline.")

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

    if not isinstance(current_config, dict) or not isinstance(baseline_config, dict):
        raise ValueError("Model configuration is missing from the current or baseline report.")

    for key in model_keys:
        current_value = current_config.get(key)
        baseline_value = baseline_config.get(key)

        if not current_value or not baseline_value:
            raise ValueError(
                f"Model configuration field '{key}' is missing from the current or baseline report."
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
            if name in ABSTENTION_METRIC_NAMES and score is None:
                continue
            raise ValueError(f"Baseline metric '{name}' has an invalid or missing score.")


def _case_regression_comparison(
    current_cases: list[dict[str, Any]],
    baseline_cases: list[dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    current_ids_list = [case["case_id"] for case in current_cases]
    baseline_ids_list = [case["case_id"] for case in baseline_cases]
    current_by_id = {case["case_id"]: case for case in current_cases}
    baseline_by_id = {case["case_id"]: case for case in baseline_cases}
    current_ids = set(current_by_id)
    baseline_ids = set(baseline_by_id)
    missing = sorted(baseline_ids - current_ids)
    introduced = sorted(current_ids - baseline_ids)
    failures: list[str] = []
    if not current_cases or not baseline_cases:
        failures.append("case-level regression data is missing from the current or baseline report")
    if len(current_ids_list) != len(current_ids):
        failures.append("current report contains duplicate case IDs")
    if len(baseline_ids_list) != len(baseline_ids):
        failures.append("baseline report contains duplicate case IDs")
    if missing:
        failures.append(f"baseline cases missing from current report: {', '.join(missing)}")
    if introduced:
        failures.append(f"new cases absent from baseline: {', '.join(introduced)}")

    comparisons: list[dict[str, Any]] = []
    for case_id in sorted(current_ids & baseline_ids):
        current_metrics = current_by_id[case_id].get("metrics", {})
        baseline_metrics = baseline_by_id[case_id].get("metrics", {})
        for name in METRIC_NAMES:
            current = current_metrics.get(name)
            previous = baseline_metrics.get(name)
            if current is None or previous is None:
                failures.append(f"{case_id}:{name} missing from case-level comparison")
                continue
            if current["status"] == "not_applicable" and previous["status"] == "not_applicable":
                continue
            row = {
                "case_id": case_id,
                "metric": name,
                "baseline_status": previous["status"],
                "current_status": current["status"],
                "baseline_score": previous["score"],
                "current_score": current["score"],
                "score_delta": None,
                "newly_failing": False,
                "material_regression": False,
            }
            if previous["status"] == "not_applicable" or current["status"] == "not_applicable":
                row["material_regression"] = True
                failures.append(f"{case_id}:{name} applicability changed")
            else:
                row["newly_failing"] = bool(previous["passed"]) and not bool(current["passed"])
                if row["newly_failing"]:
                    failures.append(f"{case_id}:{name} newly failed")
                old_score = previous["score"]
                new_score = current["score"]
                if old_score is not None and new_score is not None:
                    row["score_delta"] = new_score - old_score
                    row["material_regression"] = row["score_delta"] < -tolerance
                    if row["material_regression"]:
                        failures.append(
                            f"{case_id}:{name} regressed by {-row['score_delta']:.3f} "
                            f"(allowed {tolerance:.3f})"
                        )
                elif current["status"] == "error":
                    row["material_regression"] = True
                    failures.append(f"{case_id}:{name} current execution errored")
            comparisons.append(row)
    return {
        "matched_case_count": len(current_ids & baseline_ids),
        "missing_case_ids": missing,
        "new_case_ids": introduced,
        "tolerance": tolerance,
        "comparisons": comparisons,
        "failures": failures,
        "passed": not failures,
    }


def compare_baseline(
    report: dict[str, Any], baseline_path: Path, tolerance: float
) -> dict[str, Any]:
    _validate_tolerance(tolerance)
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline not found: {baseline_path}. Run with --baseline first.")
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Baseline file contains invalid JSON: {baseline_path}") from exc

    validate_baseline(report, baseline)

    deltas: dict[str, float | None] = {}
    failures: list[str] = []
    for name in METRIC_NAMES:
        current = report["metric_means"].get(name)
        previous = baseline["metric_means"].get(name)
        if current is None or previous is None:
            deltas[name] = None
            if name in ABSTENTION_METRIC_NAMES and current is None and previous is None:
                continue
            failures.append(
                f"{name} regression comparison unavailable because a metric mean is missing"
            )
        else:
            deltas[name] = current - previous
            if deltas[name] < -tolerance:
                failures.append(
                    f"{name} regressed by {-deltas[name]:.3f} (allowed {tolerance:.3f})"
                )
    case_comparison = _case_regression_comparison(
        report.get("cases", []), baseline.get("cases", []), tolerance
    )
    failures.extend(case_comparison["failures"])
    comparison = {
        "baseline_run_id": baseline["run_id"],
        "tolerance": tolerance,
        "metric_deltas": deltas,
        "case_level": case_comparison,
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
            elif result["status"] == "not_applicable":
                continue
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
    parser.add_argument("--tolerance", type=_parse_tolerance, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    start = time.perf_counter()
    try:
        _validate_distinct_output_and_baseline_paths(args.output, args.baseline_file)
        if args.baseline and args.baseline_file.exists():
            raise FileExistsError(
                f"Baseline already exists and will not be overwritten: {args.baseline_file}"
            )
        report = asyncio.run(run_evaluation(args.url, args.dataset, args.threshold))
        report["runner_duration_seconds"] = time.perf_counter() - start
        output = (
            args.output or Path(settings.eval_report_dir) / f"evaluation-{report['run_id']}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not args.baseline:
            compare_baseline(report, args.baseline_file, args.tolerance)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "report": str(output),
                    "metric_thresholds_passed": report["metric_thresholds_passed"],
                    "regression_passed": report["regression_passed"],
                    "passed": report["passed"],
                    "metric_means": report["metric_means"],
                    "regression_comparison": report["regression_comparison"],
                    "quality_gate": report.get("quality_gate"),
                },
                indent=2,
            )
        )
        _print_metric_failures(report)
        for finding in report.get("quality_gate", {}).get(
            "judge_inconsistencies_requiring_adjudication", []
        ):
            evidence = finding.get("evidence", [])
            evidence_text = (
                "; ".join(str(item) for item in evidence)
                if isinstance(evidence, list)
                else str(evidence)
            )
            category_labels = {
                "confirmed_inconsistency": "CONFIRMED INCONSISTENCY",
                "suspected_inconsistency": "SUSPECTED INCONSISTENCY",
                "insufficient_evidence": "INSUFFICIENT EVIDENCE (DIAGNOSTIC)",
                "legitimate_metric_failure": "LEGITIMATE METRIC FAILURE",
            }
            category = finding.get("category", "unclassified")
            label = category_labels.get(category, "UNCLASSIFIED FINDING")
            print(
                f"{label} {finding['case_id']} {finding['metric']}: "
                f"{evidence_text}; "
                f"{finding.get('status', 'requires_adjudication')}",
                file=sys.stderr,
            )
        if report["regression_failures"]:
            for failure in report["regression_failures"]:
                print(f"REGRESSION: {failure}", file=sys.stderr)
        if args.baseline and report["passed"]:
            args.baseline_file.parent.mkdir(parents=True, exist_ok=True)
            baseline_created = False
            try:
                with args.baseline_file.open("x", encoding="utf-8") as baseline_file:
                    baseline_created = True
                    baseline_file.write(json.dumps(report, indent=2))
            except Exception:
                if baseline_created:
                    args.baseline_file.unlink(missing_ok=True)
                raise
        return 0 if report["passed"] else 1
    except Exception as exc:
        logger.exception("evaluation run failed")
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
