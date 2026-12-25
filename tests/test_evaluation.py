import json
from pathlib import Path

import pytest

from app.evaluate import compare_baseline, load_dataset, make_metrics


def test_dataset_has_25_plus_cases_and_required_categories():
    cases = load_dataset(Path("data/evaluation_cases.jsonl"))
    assert len(cases) >= 25
    assert {
        "document_understanding",
        "retrieval_accuracy",
        "answer_correctness",
        "context_grounding",
        "unanswerable_question",
    } <= {case["category"] for case in cases}


def test_all_required_deepeval_metrics_are_configured(monkeypatch):
    import app.evaluate as evaluation

    judge_args = {}

    monkeypatch.setattr(evaluation.settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(
        evaluation,
        "GPTModel",
        lambda **kwargs: judge_args.update(kwargs) or object(),
    )
    monkeypatch.setattr(evaluation, "FaithfulnessMetric", lambda **kwargs: object())
    monkeypatch.setattr(evaluation, "AnswerRelevancyMetric", lambda **kwargs: object())
    monkeypatch.setattr(evaluation, "ContextualPrecisionMetric", lambda **kwargs: object())
    monkeypatch.setattr(evaluation, "ContextualRecallMetric", lambda **kwargs: object())
    assert set(make_metrics(0.7)) == {
        "faithfulness",
        "answer_relevancy",
        "contextual_precision",
        "contextual_recall",
    }
    assert judge_args == {
        "model": evaluation.settings.openrouter_chat_model,
        "api_key": "test-key",
        "base_url": evaluation.settings.openrouter_base_url,
    }


def test_regression_comparison_explains_metric_drop(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "run_id": "baseline",
                "metric_means": {
                    "faithfulness": 0.9,
                    "answer_relevancy": 0.9,
                    "contextual_precision": 0.9,
                    "contextual_recall": 0.9,
                },
            }
        )
    )
    report = {
        "metric_means": {
            "faithfulness": 0.9,
            "answer_relevancy": 0.9,
            "contextual_precision": 0.6,
            "contextual_recall": 0.5,
        }
    }
    result = compare_baseline(report, baseline_path, tolerance=0.05)
    assert result["regression_comparison"]["passed"] is False
    assert any(
        "contextual_recall regressed" in failure
        for failure in result["regression_comparison"]["failures"]
    )


def test_missing_baseline_is_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run with --baseline first"):
        compare_baseline({}, tmp_path / "missing.json", 0.05)
