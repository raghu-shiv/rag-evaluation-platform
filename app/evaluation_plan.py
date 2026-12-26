"""Provider-free dataset validation and evaluation execution planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CORE_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
)
ANSWER_CORRECTNESS_NAME = "answer_correctness"
ABSTENTION_METRIC_NAMES = ("abstention_behavior", "source_absence_communication")
METRIC_NAMES = (*CORE_METRIC_NAMES, ANSWER_CORRECTNESS_NAME, *ABSTENTION_METRIC_NAMES)
VALID_ANSWERABILITY = {"answerable", "unanswerable"}
VALID_POLARITIES = {"affirmative", "negative", "not_applicable"}


def load_dataset(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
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
        item.setdefault("answerability", "answerable")
        item.setdefault("expected_answer_polarity", "not_applicable")
        if (
            not isinstance(item["answerability"], str)
            or item["answerability"] not in VALID_ANSWERABILITY
        ):
            raise ValueError(
                f"Dataset case at line {line_number} has invalid answerability: "
                f"{item['answerability']!r}"
            )
        if (
            not isinstance(item["expected_answer_polarity"], str)
            or item["expected_answer_polarity"] not in VALID_POLARITIES
        ):
            raise ValueError(
                f"Dataset case at line {line_number} has invalid expected_answer_polarity: "
                f"{item['expected_answer_polarity']!r}"
            )
        if (
            item["answerability"] == "unanswerable"
            and item["expected_answer_polarity"] != "not_applicable"
        ):
            raise ValueError(
                f"Dataset case at line {line_number}: unanswerable cases "
                "cannot have an answer polarity"
            )
        for field in ("required_facts", "forbidden_claims"):
            values = item.get(field, [])
            if not isinstance(values, list) or any(
                not isinstance(value, str)
                and not (
                    field == "required_facts"
                    and isinstance(value, list)
                    and value
                    and all(isinstance(alias, str) and alias.strip() for alias in value)
                )
                for value in values
            ):
                raise ValueError(
                    f"Dataset case at line {line_number} has invalid {field}; "
                    "use non-empty strings (or string-alias lists for required_facts)"
                )
        cases.append(item)
    if not cases:
        raise ValueError(f"Dataset is empty: {path}")
    return cases


def evaluation_execution_plan(cases: list[dict[str, Any]]) -> dict[str, Any]:
    unanswerable_ids = [case["id"] for case in cases if case["answerability"] == "unanswerable"]
    skipped = {
        "source_absence_communication": [
            case["id"] for case in cases if case["answerability"] != "unanswerable"
        ]
    }
    applicable = {name: len(cases) - len(skipped.get(name, [])) for name in METRIC_NAMES}
    return {
        "case_count": len(cases),
        "answerable_case_count": len(cases) - len(unanswerable_ids),
        "unanswerable_case_count": len(unanswerable_ids),
        "applicable_metric_executions": applicable,
        "skipped_metrics_by_case": skipped,
        "total_expected_metric_measure_calls": sum(applicable.values()),
        "preflight_is_upper_bound": True,
        "retrieval_context_dependent_metrics": ["faithfulness", "contextual_precision"],
        "note": (
            "Preflight count is an upper bound assuming retrieved contexts are available; "
            "runtime counts may be lower when Faithfulness or Contextual Precision is not "
            "applicable. Metric measure calls are not a count of provider requests."
        ),
    }
