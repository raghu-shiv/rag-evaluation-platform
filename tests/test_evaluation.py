import json
import sys
from pathlib import Path

import httpx
import pytest
from deepeval.test_case import LLMTestCase, SingleTurnParams

import app.evaluate as evaluation

_RealSyncClient = httpx.Client


def _test_model_configuration():
    return {
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chat_model": "test-chat-model",
        "embedding_model": "test-embedding-model",
        "evaluation_judge_model": "test-chat-model",
        "retrieval_mode": "normal",
    }


def _test_metric_model_configuration():
    return {
        name: {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "model": "test-chat-model",
            **(
                {"evaluation_template": evaluation.METRIC_TEMPLATE_VERSIONS[name]}
                if name in evaluation.METRIC_TEMPLATE_VERSIONS
                else {}
            ),
        }
        for name in evaluation.METRIC_NAMES
    }


def _test_judge_configuration():
    return {
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "test-chat-model",
        "configured_for_metrics": list(evaluation.METRIC_NAMES),
        "actual_provider_routed_model_per_result": None,
    }


def _baseline(
    path: Path,
    means: dict[str, float] | None = None,
    *,
    passed: bool = True,
    dataset_hash: str = "test-dataset-hash",
    model_configuration: dict | None = None,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "run_id": "baseline-run",
                "passed": passed,
                "metric_thresholds_passed": passed,
                "metric_means": means or {name: 0.8 for name in evaluation.METRIC_NAMES},
                "dataset": {
                    "sha256": dataset_hash,
                },
                "model_configuration": (model_configuration or _test_model_configuration()),
                "evaluation_metadata": {
                    "policy_version": evaluation.EVALUATION_POLICY_VERSION,
                    "deepeval_version": "test-deepeval-version",
                },
                "metric_thresholds": {name: 0.7 for name in evaluation.METRIC_NAMES},
                "metric_model_configuration": _test_metric_model_configuration(),
                "judge_model_configuration": _test_judge_configuration(),
                "cases": _case_records(means or {name: 0.8 for name in evaluation.METRIC_NAMES}),
            }
        ),
        encoding="utf-8",
    )
    return path


def _report(
    *,
    metric_thresholds_passed: bool,
    means: dict[str, float] | None = None,
):
    return {
        "metric_thresholds_passed": metric_thresholds_passed,
        "metric_means": means or {name: 0.8 for name in evaluation.METRIC_NAMES},
        "dataset": {
            "sha256": "test-dataset-hash",
        },
        "model_configuration": _test_model_configuration(),
        "evaluation_metadata": {
            "policy_version": evaluation.EVALUATION_POLICY_VERSION,
            "deepeval_version": "test-deepeval-version",
        },
        "metric_thresholds": {name: 0.7 for name in evaluation.METRIC_NAMES},
        "metric_model_configuration": _test_metric_model_configuration(),
        "judge_model_configuration": _test_judge_configuration(),
        "cases": _case_records(means or {name: 0.8 for name in evaluation.METRIC_NAMES}),
        "regression_comparison": None,
        "regression_passed": None,
        "regression_failures": [],
        "baseline_run_id": None,
        "metric_deltas": None,
        "passed": metric_thresholds_passed,
    }


def _case_records(means: dict[str, float | None]):
    metrics = {
        name: {
            "status": "not_applicable" if value is None else "completed",
            "score": value,
            "passed": None if value is None else value >= 0.7,
            "reason": "synthetic test result",
        }
        for name, value in means.items()
    }
    return [{"case_id": "case-1", "metrics": metrics}]


def test_dataset_loads_versioned_cases_and_categories():
    cases = evaluation.load_dataset(Path("data/evaluation_cases.jsonl"))
    assert len(cases) >= 25
    assert (
        next(case for case in cases if case["id"] == "barrel-volume")["answerability"]
        == "unanswerable"
    )
    assert next(case for case in cases if case["id"] == "seeds")["answerability"] == "answerable"
    assert (
        next(case for case in cases if case["id"] == "childcare")["answerability"] == "answerable"
    )
    assert next(case for case in cases if case["id"] == "dogs")["required_facts"]
    assert {
        "document_understanding",
        "retrieval_accuracy",
        "answer_correctness",
        "context_grounding",
        "unanswerable_question",
    } <= {case["category"] for case in cases}


def test_dataset_scope_and_required_facts_match_revised_questions():
    cases = evaluation.load_dataset(Path("data/evaluation_cases.jsonl"))
    by_id = {case["id"]: case for case in cases}
    assert len(by_id) == len(cases)

    expected_inputs = {
        "plot-hours": "During which hours may plot members visit, and are those hours daily?",
        "shed-hours": "What are the tool shed's opening hours, and what happens overnight?",
        "applications": (
            "When do applications open, and what determines when they stop being accepted?"
        ),
        "synthetic-chemical": "Are synthetic pesticides and herbicides allowed?",
        "compost-dates": "When is finished compost distributed, and how is it allocated?",
        "parking": "Is there on-site parking, and where can visitors park bicycles?",
    }
    for case_id, question in expected_inputs.items():
        case = by_id[case_id]
        assert case["input"] == question
        assert case["answerability"] == "answerable"
        for fact in case["required_facts"]:
            alternatives = [fact] if isinstance(fact, str) else fact
            assert any(
                evaluation._contains_fact(case["expected_output"], item) for item in alternatives
            )
            assert any(
                evaluation._contains_fact(case["expected_context"], item) for item in alternatives
            )

    missed_fee = by_id["missed-fee"]
    assert missed_fee["input"] == "What is the fee for each missing volunteer hour?"
    assert "year end" not in missed_fee["expected_output"].casefold()
    assert "year end" in missed_fee["expected_context"].casefold()
    assert missed_fee["answerability"] == "answerable"
    assert missed_fee["expected_answer_polarity"] == "not_applicable"

    assert by_id["barrel-volume"]["answerability"] == "unanswerable"
    assert by_id["synthetic-chemical"]["expected_answer_polarity"] == "negative"
    assert by_id["parking"]["expected_answer_polarity"] == "negative"
    assert by_id["synthetic-chemical"]["forbidden_claims"]
    assert by_id["parking"]["forbidden_claims"]


def test_execution_plan_counts_applicable_metrics_for_current_dataset():
    plan = evaluation.evaluation_execution_plan(
        evaluation.load_dataset(Path("data/evaluation_cases.jsonl"))
    )
    assert plan["case_count"] == 30
    assert plan["answerable_case_count"] == 29
    assert plan["unanswerable_case_count"] == 1
    assert plan["total_expected_metric_measure_calls"] == 181
    assert plan["applicable_metric_executions"]["source_absence_communication"] == 1
    assert len(plan["skipped_metrics_by_case"]["source_absence_communication"]) == 29
    assert "not a count of provider requests" in plan["note"]


def test_offline_judge_calibration_fixture_covers_required_outcomes():
    fixture = Path(__file__).parent / "fixtures" / "judge_calibration_cases.jsonl"
    cases = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]
    assert {
        "correct_negative",
        "correct_affirmative",
        "correct_abstention",
        "incorrect_abstention",
        "incorrect",
        "partially_correct",
        "unsupported",
        "correct",
    } <= {case["expected_outcome"] for case in cases}
    assert all(
        case["input"] and case["expected_output"] and case["actual_output"] for case in cases
    )


def test_offline_policy_scenarios_do_not_claim_live_judge_calibration():
    fixture = Path(__file__).parent / "fixtures" / "judge_calibration_cases.jsonl"
    cases = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]
    for case in cases:
        outcome = case["expected_outcome"]
        if outcome == "supplementary-answer":
            score = 0.9
            correctness_passed = True
            correctness_reason = (
                "The answer is correct; it includes irrelevant supplementary information."
            )
        elif outcome == "partially_correct":
            score = 0.9
            correctness_passed = True
            correctness_reason = "The answer is partially correct but omits a material detail."
        elif outcome in {"incorrect", "incorrect_abstention"}:
            score = 0.0
            correctness_passed = False
            correctness_reason = "The answer is factually incorrect."
        else:
            score = 0.9
            correctness_passed = True
            correctness_reason = "The answer is materially correct and complete."
        metric_results = {
            "answer_correctness": {
                "status": "completed",
                "score": score,
                "passed": correctness_passed,
                "reason": correctness_reason,
            },
            "faithfulness": {
                "status": "completed",
                "score": 0.1 if outcome == "unsupported" else 0.9,
                "passed": outcome != "unsupported",
                "reason": "separate grounding dimension",
            },
        }
        classified = evaluation._classify_answer_correctness(metric_results, 0.7)
        expected_class = (
                "incorrect"
            if outcome in {"incorrect", "incorrect_abstention"}
            else "correct"
        )
        assert classified == expected_class
        if outcome == "incorrect_abstention":
            abstention_metrics = {
                "abstention_behavior": {
                    "status": "completed",
                    "score": 0.0,
                    "passed": False,
                    "reason": "The answerable case was incorrectly abstained on.",
                },
                "source_absence_communication": {
                    "status": "not_applicable",
                    "score": None,
                    "passed": None,
                    "reason": "Source absence is not expected for answerable cases.",
                },
            }
            assert (
                evaluation._abstention_summary(abstention_metrics, case["answerability"])["passed"]
                is False
            )
        if case["id"] == "supplementary-answer":
            evidence_case = {
                "case_id": case["id"],
                "expected_output": case["expected_output"],
                "actual_output": case["actual_output"],
                "expected_answer_polarity": case["expected_polarity"],
                "expected_context": case["expected_output"],
                "retrieval_context": [case["expected_output"]],
                "metrics": {
                    **metric_results,
                    "answer_relevancy": {
                        "status": "completed",
                        "score": 0.66,
                        "passed": False,
                        "reason": (
                            "The answer contains correct information and irrelevant "
                            "supplementary information."
                        ),
                    },
                },
            }
            findings = evaluation._judge_inconsistencies([evidence_case], threshold=0.7)
            assert findings and findings[0]["category"] == "legitimate_metric_failure"
            assert findings[0]["status"] == "resolved_metric_failure"


def test_dataset_validation_reports_invalid_json_and_missing_fields(tmp_path):
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"id":\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        evaluation.load_dataset(malformed)

    incomplete = tmp_path / "incomplete.jsonl"
    incomplete.write_text(json.dumps({"id": "only-id"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        evaluation.load_dataset(incomplete)

    invalid_metadata = tmp_path / "invalid-metadata.jsonl"
    invalid_metadata.write_text(
        json.dumps(
            {
                "id": "bad-answerability",
                "input": "question",
                "expected_output": "answer",
                "expected_context": "context",
                "category": "unit",
                "answerability": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid answerability"):
        evaluation.load_dataset(invalid_metadata)


def test_all_four_deepeval_metrics_use_openrouter_configuration(monkeypatch):
    judge_args = {}
    metric_calls = []

    monkeypatch.setattr(evaluation.settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(
        evaluation,
        "GPTModel",
        lambda **kwargs: judge_args.update(kwargs) or object(),
    )
    for metric_name in (
        "FaithfulnessMetric",
        "CardinalityValidatedContextualPrecisionMetric",
        "ContextualRecallMetric",
        "GEval",
    ):
        monkeypatch.setattr(
            evaluation,
            metric_name,
            lambda _metric_name=metric_name, **kwargs: (
                metric_calls.append((_metric_name, kwargs)) or object()
            ),
        )

    metrics = evaluation.make_metrics(0.7)
    assert set(metrics) == set(evaluation.METRIC_NAMES)
    assert judge_args == {
        "model": evaluation.settings.openrouter_chat_model,
        "api_key": "test-key",
        "base_url": evaluation.settings.openrouter_base_url,
    }
    assert len(metric_calls) == len(evaluation.METRIC_NAMES)
    assert all(call[1]["threshold"] == 0.7 for call in metric_calls)
    contextual_precision_options = next(
        options
        for name, options in metric_calls
        if name == "CardinalityValidatedContextualPrecisionMetric"
    )
    assert (
        contextual_precision_options["evaluation_template"]
        is evaluation.RAGContextualPrecisionTemplate
    )
    relevancy_options = next(
        options
        for name, options in metric_calls
        if name == "GEval" and options.get("name") == "Answer Relevancy"
    )
    assert SingleTurnParams.METADATA in relevancy_options["evaluation_params"]
    assert 'metadata.answerability == "unanswerable"' in relevancy_options["criteria"]
    assert "source-specific explanation" in relevancy_options["criteria"]
    assert '"I don\'t know"' in relevancy_options["criteria"]
    geval_options = next(
        options
        for name, options in metric_calls
        if name == "GEval" and options.get("name") == "Answer Correctness"
    )
    assert "yes/no polarity" in geval_options["criteria"]
    assert geval_options["async_mode"] is False


def test_answer_relevancy_policy_distinguishes_answerable_and_unanswerable_cases():
    criteria = evaluation.ANSWER_RELEVANCY_CRITERIA
    assert 'metadata.answerability == "answerable"' in criteria
    assert "direct negative answer" in criteria
    assert "Irrelevant supplementary material can reduce relevance" in criteria
    assert 'metadata.answerability == "unanswerable"' in criteria
    assert "source-specific explanation" in criteria
    assert '"I don\'t know"' in criteria
    assert "factual correctness or support" in criteria


def test_contextual_precision_template_accepts_answer_bearing_nodes():
    prompt = evaluation.RAGContextualPrecisionTemplate.generate_verdicts(
        "Does the garden provide seeds?",
        "No, the garden does not provide seeds.",
        ["The handbook says the garden does not provide childcare, seeds, or lockers."],
    )
    assert "node is relevant when it contains material evidence" in prompt
    assert "exact answer-bearing sentence is relevant" in prompt
    assert "Negative facts, prohibitions" in prompt
    assert "one node was retrieved" in prompt


class _Metric:
    def __init__(self, score=0.9, passed=True, reason="ok", error=None):
        self.score = score
        self.success = passed
        self.reason = reason
        self.error = error

    def measure(self, test_case):
        if self.error:
            raise self.error


def test_successful_metric_results_have_completed_status(monkeypatch):
    monkeypatch.setattr(
        evaluation,
        "make_metrics",
        lambda threshold, judge: {name: _Metric() for name in evaluation.METRIC_NAMES},
    )
    test_case = LLMTestCase(
        input="q", actual_output="a", expected_output="a", retrieval_context=["ctx"]
    )
    results = evaluation.evaluate_metrics(test_case, 0.7, judge=object())
    assert all(
        results[name]["status"] == "completed"
        for name in (*evaluation.CORE_METRIC_NAMES, evaluation.ANSWER_CORRECTNESS_NAME)
    )
    assert all(
        results[name]["score"] == 0.9 and results[name]["passed"]
        for name in (*evaluation.CORE_METRIC_NAMES, evaluation.ANSWER_CORRECTNESS_NAME)
    )
    assert results["abstention_behavior"]["status"] == "completed"
    assert results["source_absence_communication"]["status"] == "not_applicable"
    assert results["faithfulness"]["status"] == "completed"
    assert results["contextual_precision"]["status"] == "completed"
    assert all("error_type" not in result for result in results.values())


def test_answer_relevancy_receives_case_answerability_metadata(monkeypatch):
    seen = {}

    class CapturingMetric(_Metric):
        def measure(self, test_case):
            seen["metadata"] = test_case.metadata

    monkeypatch.setattr(
        evaluation,
        "make_metrics",
        lambda threshold, judge: {"answer_relevancy": CapturingMetric()},
    )
    test_case = LLMTestCase(
        input="What is the barrel volume?",
        actual_output="The handbook does not specify the barrel volume.",
        expected_output="The handbook does not specify the barrel volume.",
        metadata={"answerability": "unanswerable"},
    )

    result = evaluation.evaluate_metrics(
        test_case, 0.7, judge=object(), case_metadata={"answerability": "unanswerable"}
    )

    assert result["answer_relevancy"]["status"] == "completed"
    assert seen["metadata"] == {"answerability": "unanswerable"}


def test_unanswerable_case_runs_source_absence_metric(monkeypatch):
    measured = []

    class ObservedMetric(_Metric):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def measure(self, test_case):
            measured.append(self.name)

    metric_map = {name: ObservedMetric(name) for name in evaluation.METRIC_NAMES}
    monkeypatch.setattr(evaluation, "make_metrics", lambda threshold, judge: metric_map)
    test_case = LLMTestCase(
        input="volume?",
        actual_output="The handbook does not say.",
        expected_output="The handbook does not specify it.",
        metadata={"answerability": "unanswerable"},
    )
    results = evaluation.evaluate_metrics(
        test_case,
        0.7,
        judge=object(),
        case_metadata={"answerability": "unanswerable"},
    )
    assert "abstention_behavior" in measured
    assert "source_absence_communication" in measured
    assert results["source_absence_communication"]["status"] == "completed"
    assert results["faithfulness"]["status"] == "not_applicable"
    assert results["contextual_precision"]["status"] == "not_applicable"


@pytest.mark.parametrize(
    ("answerability", "source_absence_status"),
    [("answerable", "not_applicable"), ("unanswerable", "completed")],
)
def test_empty_retrieval_skips_only_evidence_dependent_metrics(
    monkeypatch, answerability, source_absence_status
):
    measured = []

    class ObservedMetric(_Metric):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def measure(self, test_case):
            measured.append(self.name)

    metric_map = {name: ObservedMetric(name) for name in evaluation.METRIC_NAMES}
    monkeypatch.setattr(evaluation, "make_metrics", lambda threshold, judge: metric_map)
    test_case = LLMTestCase(
        input="question",
        actual_output="answer",
        expected_output="expected answer",
        retrieval_context=[],
    )
    results = evaluation.evaluate_metrics(
        test_case,
        0.7,
        judge=object(),
        case_metadata={"answerability": answerability},
    )

    assert "faithfulness" not in measured
    assert "contextual_precision" not in measured
    assert results["faithfulness"]["status"] == "not_applicable"
    assert "no retrieved evidence exists" in results["faithfulness"]["reason"]
    assert results["faithfulness"]["score"] is None
    assert results["faithfulness"]["passed"] is None
    assert results["contextual_precision"]["status"] == "not_applicable"
    assert "no retrieved contexts were available" in results["contextual_precision"]["reason"]
    assert results["contextual_precision"]["score"] is None
    assert results["contextual_precision"]["passed"] is None
    assert results["abstention_behavior"]["status"] == "completed"
    assert results["source_absence_communication"]["status"] == source_absence_status
    if answerability == "unanswerable":
        assert "abstention_behavior" in measured
        assert "source_absence_communication" in measured


def test_contextual_precision_verdict_count_mismatch_is_metric_error(monkeypatch):
    class MismatchedContextualPrecision(
        evaluation.CardinalityValidatedContextualPrecisionMetric
    ):
        def measure(self, test_case):
            self.verdicts = [object(), object()]
            self.score = self._calculate_score()

    metric = object.__new__(MismatchedContextualPrecision)
    metric_map = {name: _Metric() for name in evaluation.METRIC_NAMES}
    metric_map["contextual_precision"] = metric
    monkeypatch.setattr(evaluation, "make_metrics", lambda threshold, judge: metric_map)
    test_case = LLMTestCase(
        input="question",
        actual_output="answer",
        expected_output="expected answer",
        retrieval_context=["one retrieved node"],
    )

    results = evaluation.evaluate_metrics(test_case, 0.7, judge=object())

    assert results["contextual_precision"]["status"] == "error"
    assert results["contextual_precision"]["error_type"] == "ContextualPrecisionVerdictCountError"
    assert results["contextual_precision"]["score"] is None
    assert results["contextual_precision"]["passed"] is False
    assert "expected 1 verdict(s)" in results["contextual_precision"]["reason"]
    assert "received 2" in results["contextual_precision"]["reason"]


def test_metric_exception_is_error_null_score_and_other_metrics_continue(monkeypatch):
    calls = []
    metric_map = {
        name: _Metric(error=TimeoutError("judge timed out"))
        if name == "faithfulness"
        else _Metric()
        for name in evaluation.METRIC_NAMES
    }
    monkeypatch.setattr(evaluation, "make_metrics", lambda threshold, judge: metric_map)
    monkeypatch.setattr(_Metric, "measure", lambda self, case: self.error and _raise(self.error))
    test_case = LLMTestCase(
        input="q", actual_output="a", expected_output="a", retrieval_context=["ctx"]
    )
    results = evaluation.evaluate_metrics(test_case, 0.7, judge=object())
    calls.extend(results)
    assert len(calls) == len(evaluation.METRIC_NAMES)
    assert results["faithfulness"] == {
        "status": "error",
        "score": None,
        "passed": False,
        "reason": "judge timed out",
        "error_type": "TimeoutError",
    }
    assert results["answer_relevancy"]["status"] == "completed"


def _raise(error):
    raise error


def test_metric_summary_does_not_turn_execution_errors_into_zero_scores():
    cases = [
        {
            "metrics": {
                name: {
                    "status": (
                        "error"
                        if name == "faithfulness"
                        else "not_applicable"
                        if name == "source_absence_communication"
                        else "completed"
                    ),
                    "score": (
                        None
                        if name == "faithfulness" or name == "source_absence_communication"
                        else 0.8
                    ),
                    "passed": (
                        None if name == "source_absence_communication" else name != "faithfulness"
                    ),
                }
                for name in evaluation.METRIC_NAMES
            }
        }
    ]
    means, statuses, passed = evaluation._metric_summary(cases)
    assert means["faithfulness"] is None
    assert means["answer_relevancy"] == 0.8
    assert statuses["faithfulness"] == {
        "completed": 0,
        "errors": 1,
        "threshold_failures": 0,
        "not_applicable": 0,
        "missing": 0,
        "applicable_denominator": 1,
        "mean_denominator": 0,
        "case_count": 1,
        "threshold_status": "failed",
    }
    assert statuses["source_absence_communication"]["not_applicable"] == 1
    assert statuses["answer_relevancy"]["mean_denominator"] == 1
    assert passed is False


def test_not_applicable_metrics_are_excluded_and_cannot_satisfy_thresholds():
    cases = [
        {
            "metrics": {
                name: {
                    "status": "not_applicable",
                    "score": None,
                    "passed": None,
                    "reason": "no retrieved evidence",
                }
                for name in evaluation.METRIC_NAMES
            }
        }
    ]
    means, statuses, passed = evaluation._metric_summary(cases)
    assert means["faithfulness"] is None
    assert statuses["faithfulness"]["mean_denominator"] == 0
    assert statuses["faithfulness"]["not_applicable"] == 1
    assert statuses["faithfulness"]["threshold_status"] == "not_applicable"
    assert statuses["source_absence_communication"]["threshold_status"] == "not_applicable"
    assert passed is False


def test_missing_metric_results_fail_aggregation_and_quality_gate():
    cases = [{"metrics": {}}]
    means, statuses, passed = evaluation._metric_summary(cases)
    assert means["faithfulness"] is None
    assert statuses["faithfulness"]["missing"] == 1
    assert statuses["faithfulness"]["threshold_status"] == "failed"
    assert passed is False
    record = {
        "case_id": "missing-metrics",
        "answerability": "answerable",
        "retrieval_context": [],
        "metrics": {},
    }
    gate = evaluation._quality_gate([record], metric_thresholds_passed=False)
    assert len(gate["missing_metric_results"]) == len(evaluation.METRIC_NAMES)
    assert gate["checks"]["metric_results_complete_passed"] is False
    assert gate["passed"] is False


@pytest.mark.parametrize(
    ("score", "passed", "reason", "expected"),
    [
        (0.9, True, "Complete and materially correct.", "correct"),
        (0.9, True, "Partially correct but missing one material detail.", "correct"),
        (0.0, False, "Factually wrong answer.", "incorrect"),
        (0.4, False, "Unclear low score explanation.", "needs_adjudication"),
    ],
)
def test_answer_correctness_is_independent_from_faithfulness(score, passed, reason, expected):
    metrics = {
        "answer_correctness": {
            "status": "completed",
            "score": score,
            "passed": passed,
            "reason": reason,
        },
        "faithfulness": {
            "status": "completed",
            "score": 0.2,
            "passed": False,
            "reason": "faithfulness calibration result",
        },
    }
    assert evaluation._classify_answer_correctness(metrics, 0.7) == expected
    assert evaluation._grounding_status(metrics) == "unsupported"


def test_deterministic_answer_validation_checks_polarity_and_explicit_facts():
    item = {
        "expected_answer_polarity": "negative",
        "required_facts": [["dogs are not allowed", "dogs are prohibited"]],
        "forbidden_claims": ["dogs are allowed"],
    }
    good = evaluation._deterministic_answer_validation(
        item, "No, dogs are not allowed in the growing area."
    )
    assert good["status"] == "passed"
    wrong = evaluation._deterministic_answer_validation(
        item, "Yes, dogs are allowed in the growing area."
    )
    assert wrong["status"] == "failed"
    assert any("polarity" in failure for failure in wrong["failures"])
    assert any("forbidden claim" in failure for failure in wrong["failures"])
    affirmative = evaluation._deterministic_answer_validation(
        {"expected_answer_polarity": "affirmative"}, "Yes, members may visit daily."
    )
    assert affirmative["status"] == "passed"


def test_passing_correctness_score_is_not_downgraded_by_rationale():
    metrics = {
        "answer_correctness": {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "Partially correct; it omits the second required date.",
        },
        "faithfulness": {"status": "completed", "score": 1.0, "passed": True, "reason": "ok"},
    }
    assert evaluation._classify_answer_correctness(metrics, 0.7) == "correct"


def test_passing_correctness_score_with_negative_rationale_does_not_block_gate():
    metrics = {
        "answer_correctness": {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "The answer is factually wrong despite the score.",
        },
        "faithfulness": {"status": "completed", "score": 1.0, "passed": True, "reason": "ok"},
    }
    assert evaluation._classify_answer_correctness(metrics, 0.7) == "correct"
    case = {
        "case_id": "contradictory-judge",
        "actual_output": "Yes.",
        "expected_output": "No.",
        "expected_answer_polarity": "negative",
        "expected_context": "No.",
        "retrieval_context": ["No."],
        "metrics": metrics,
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))
    findings = evaluation._judge_inconsistencies([case], 0.7)
    assert findings == []
    assert case["metrics"]["answer_correctness"]["score"] == 0.9
    assert case["metrics"]["answer_correctness"]["reason"] == (
        "The answer is factually wrong despite the score."
    )
    assert case["metrics"]["answer_correctness"]["passed"] is True
    assert case["metrics"] == metrics_before


def test_abstention_requires_both_nonfabrication_and_source_absence_communication():
    correct = {
        "abstention_behavior": {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "No unsupported answer was asserted.",
        },
        "source_absence_communication": {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "The answer explains the handbook does not state it.",
        },
    }
    assert evaluation._abstention_summary(correct, "unanswerable")["passed"] is True

    bare_unknown = {
        **correct,
        "source_absence_communication": {
            "status": "completed",
            "score": 0.0,
            "passed": False,
            "reason": "A bare I don't know does not identify source absence.",
        },
    }
    result = evaluation._abstention_summary(bare_unknown, "unanswerable")
    assert result["expected_response_behavior"] == "abstain"
    assert result["behavior_check_passed"] is True
    assert result["communicates_source_absence"] is False
    assert result["passed"] is False

    incorrect_abstention = {
        **correct,
        "abstention_behavior": {
            "status": "completed",
            "score": 0.0,
            "passed": False,
            "reason": "The response asserted an unsupported specific answer.",
        },
    }
    assert evaluation._abstention_summary(incorrect_abstention, "unanswerable")["passed"] is False

    answerable_but_abstained = {
        "abstention_behavior": {
            "status": "completed",
            "score": 0.0,
            "passed": False,
            "reason": "The case has a supported answer but the response abstained.",
        },
        "source_absence_communication": {
            "status": "not_applicable",
            "score": None,
            "passed": None,
            "reason": "Case is answerable.",
        },
    }
    result = evaluation._abstention_summary(answerable_but_abstained, "answerable")
    assert result["expected_response_behavior"] == "answer"
    assert result["passed"] is False


def test_failed_metric_with_positive_reason_is_reported_for_adjudication():
    case = {
        "case_id": "dogs",
        "expected_output": "No. Dogs are not allowed inside the fenced growing area.",
        "actual_output": "No, dogs are not allowed inside the fenced growing area.",
        "expected_answer_polarity": "negative",
        "expected_context": "Dogs are not allowed inside the fenced growing area.",
        "retrieval_context": ["Dogs are not allowed inside the fenced growing area."],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": "This is a clear and relevant answer to the question.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 1.0,
                "passed": True,
                "reason": "Correct.",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))
    findings = evaluation._judge_inconsistencies([case], threshold=0.7)
    assert len(findings) == 1
    assert findings[0]["status"] == "requires_adjudication"
    assert findings[0]["category"] == "suspected_inconsistency"
    assert not any("polarity" in evidence for evidence in findings[0]["evidence"])
    assert "clear and relevant" in findings[0]["reason"]
    assert case["metrics"] == metrics_before


@pytest.mark.parametrize(
    ("case_id", "reason"),
    [
        (
            "membership-fee",
            "The actual output fails to provide a direct answer to the question about cost.",
        ),
        (
            "work-party",
            "The response does not provide a direct answer to the question about timing.",
        ),
        ("negative-direct-answer", "The response does not provide a direct answer."),
        ("negative-direct-answer", "The response does not directly answer the question."),
        ("negative-direct-answer", "The response doesn't provide a direct answer."),
        ("negative-direct-answer", "The response fails to directly answer the question."),
    ],
)
def test_failed_direct_answer_rationale_is_not_misread_as_positive(case_id, reason):
    metric_result = {
        "status": "completed",
        "score": 0.2,
        "passed": False,
        "reason": reason,
    }
    case = {
        "case_id": case_id,
        "actual_output": "The supplied context does not provide enough information.",
        "expected_output": "A direct answer from the handbook.",
        "expected_answer_polarity": "not_applicable",
        "expected_context": "A source passage with the answer.",
        "retrieval_context": [],
        "metrics": {"answer_relevancy": metric_result},
    }

    assert evaluation._rationale_describes_relevance(reason) is False
    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]

    assert finding["category"] == "insufficient_evidence"
    assert finding["status"] == "diagnostic_only"
    assert finding["evidence"] == ["available evidence does not establish a contradiction"]
    assert finding["score"] == 0.2
    assert finding["reason"] == reason
    assert case["metrics"]["answer_relevancy"] == metric_result


@pytest.mark.parametrize(
    "reason",
    [
        "This is a clear and relevant answer to the question.",
        "The response directly addresses the question.",
        "The response directly answers the question.",
        "The response provides a direct answer to the question.",
        "This is a direct answer to the question.",
    ],
)
def test_affirmative_relevance_rationale_still_triggers_adjudication(reason):
    case = {
        "case_id": "positive-direct-answer",
        "actual_output": "The answer.",
        "expected_output": "The answer.",
        "expected_answer_polarity": "not_applicable",
        "expected_context": "The source.",
        "retrieval_context": ["The source."],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.2,
                "passed": False,
                "reason": reason,
            }
        },
    }

    assert evaluation._rationale_describes_relevance(reason) is True
    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["category"] == "suspected_inconsistency"
    assert finding["status"] == "requires_adjudication"


def test_negative_direct_answer_rationale_keeps_metric_failure_blocking():
    metric_results = {
        name: {
            "status": "completed",
            "score": 0.8,
            "passed": True,
            "reason": "passed",
        }
        for name in evaluation.METRIC_NAMES
    }
    metric_results["answer_relevancy"] = {
        "status": "completed",
        "score": 0.2,
        "passed": False,
        "reason": "The actual output fails to provide a direct answer to the question.",
    }
    case = {
        "case_id": "membership-fee",
        "answerability": "answerable",
        "expected_answer_polarity": "not_applicable",
        "expected_output": "Annual membership costs $120 per plot.",
        "actual_output": "The supplied context does not provide enough information.",
        "expected_context": "Annual membership costs $120 per plot.",
        "retrieval_context": ["Annual membership costs $120 per plot."],
        "answer_correctness_class": "correct",
        "deterministic_answer_validation": {"status": "not_applicable", "failures": []},
        "abstention_correctness": {"status": "completed", "passed": True, "reason": {}},
        "metric_threshold": 0.7,
        "metrics": metric_results,
    }

    gate = evaluation._quality_gate([case], metric_thresholds_passed=False)

    assert any(
        failure["case_id"] == "membership-fee"
        and failure["metric"] == "answer_relevancy"
        and failure["score"] == 0.2
        for failure in gate["metric_threshold_failures"]
    )
    assert gate["checks"]["metric_thresholds_passed"] is False
    assert gate["passed"] is False


def test_passing_correctness_with_not_incorrect_wording_is_not_flagged():
    correctness = {
        "status": "completed",
        "score": 0.8,
        "passed": True,
        "reason": (
            "The Actual Output accurately conveys the watering restrictions. It includes "
            "additional wording that, while not incorrect, is unnecessary. The context "
            "supports the information provided and confirms the correctness of the times."
        ),
    }
    metrics = {"answer_correctness": correctness}
    case = {
        "case_id": "example-case",
        "actual_output": "A supported answer with a harmless extra phrase.",
        "expected_output": "The supported answer.",
        "expected_context": "The source supports the answer.",
        "retrieval_context": ["The source supports the answer."],
        "expected_answer_polarity": "not_applicable",
        "metrics": metrics,
    }
    before = json.loads(json.dumps(metrics))

    assert evaluation._classify_answer_correctness(metrics, 0.7) == "correct"
    assert evaluation._judge_inconsistencies([case], 0.7) == []
    assert case["metrics"] == before


@pytest.mark.parametrize(
    "reason",
    [
        "There are no discrepancies or contradictions present.",
        "The answer contains no material contradictions or factual errors.",
        "The answer is accurate without introducing contradictions.",
        "The answer accurately lists all accepted items without introducing contradictions.",
        "The answer is incorrect.",
        "The output omits a required fact.",
        "The answer contains factual contradictions.",
    ],
)
def test_passing_correctness_rationale_is_diagnostic_not_a_blocking_override(reason):
    metrics = {
        name: {
            "status": "completed",
            "score": 1.0,
            "passed": True,
            "reason": reason if name == "answer_correctness" else "passed",
        }
        for name in evaluation.METRIC_NAMES
    }
    case = {
        "case_id": "structured-correctness",
        "answerability": "answerable",
        "actual_output": "The garden accepts the listed compost items.",
        "expected_output": "The listed compost items are accepted.",
        "expected_context": "The handbook lists the accepted compost items.",
        "retrieval_context": ["The handbook lists the accepted compost items."],
        "expected_answer_polarity": "not_applicable",
        "answer_correctness_class": "correct",
        "deterministic_answer_validation": {"status": "not_applicable", "failures": []},
        "abstention_correctness": {"status": "completed", "passed": True, "reason": {}},
        "metric_threshold": 0.7,
        "metrics": metrics,
    }
    before = json.loads(json.dumps(metrics))

    assert evaluation._classify_answer_correctness(metrics, 0.7) == "correct"
    assert evaluation._judge_inconsistencies([case], 0.7) == []
    gate = evaluation._quality_gate([case], metric_thresholds_passed=True)
    assert gate["checks"]["answer_correctness_passed"] is True
    assert gate["checks"]["judge_consistency_passed"] is True
    assert gate["passed"] is True
    assert case["metrics"] == before
    assert case["metrics"]["answer_correctness"]["reason"] == reason


def test_deterministic_correctness_failure_still_blocks_passing_metric():
    metrics = {
        name: {"status": "completed", "score": 1.0, "passed": True, "reason": "passed"}
        for name in evaluation.METRIC_NAMES
    }
    metrics["answer_correctness"]["reason"] = "The answer contains factual contradictions."
    case = {
        "case_id": "deterministic-negative-mismatch",
        "answerability": "answerable",
        "actual_output": "Yes, dogs are allowed.",
        "expected_output": "No, dogs are not allowed.",
        "expected_context": "Dogs are not allowed.",
        "retrieval_context": ["Dogs are not allowed."],
        "expected_answer_polarity": "negative",
        "answer_correctness_class": evaluation._classify_answer_correctness(metrics, 0.7),
        "deterministic_answer_validation": evaluation._deterministic_answer_validation(
            {"expected_answer_polarity": "negative", "forbidden_claims": ["dogs are allowed"]},
            "Yes, dogs are allowed.",
        ),
        "abstention_correctness": {"status": "completed", "passed": True, "reason": {}},
        "metric_threshold": 0.7,
        "metrics": metrics,
    }
    gate = evaluation._quality_gate([case], metric_thresholds_passed=True)
    assert case["deterministic_answer_validation"]["status"] == "failed"
    assert gate["checks"]["answer_correctness_passed"] is False
    assert gate["passed"] is False


def test_failed_metric_with_correct_relevant_rationale_remains_flagged():
    relevancy = {
        "status": "completed",
        "score": 0.2,
        "passed": False,
        "reason": "This is a clear and relevant answer, and it is correct.",
    }
    case = {
        "case_id": "relevance-contradiction",
        "actual_output": "A direct response.",
        "expected_output": "A direct response.",
        "expected_context": "Supporting evidence.",
        "retrieval_context": ["Supporting evidence."],
        "expected_answer_polarity": "not_applicable",
        "metrics": {"answer_relevancy": relevancy},
    }
    before = json.loads(json.dumps(case["metrics"]))

    finding = evaluation._judge_inconsistencies([case], 0.7)[0]
    assert finding["category"] == "suspected_inconsistency"
    assert finding["status"] == "requires_adjudication"
    assert case["metrics"] == before


def test_ambiguous_correctness_rationale_still_needs_adjudication():
    metrics = {
        "answer_correctness": {
            "status": "completed",
            "score": 0.4,
            "passed": False,
            "reason": "The response may not fully address all aspects of the request.",
        }
    }
    assert evaluation._classify_answer_correctness(metrics, 0.7) == "needs_adjudication"


def test_barrel_volume_is_source_unanswerable_and_justified_source_absence_is_relevant():
    case = next(
        item
        for item in evaluation.load_dataset(Path("data/evaluation_cases.jsonl"))
        if item["id"] == "barrel-volume"
    )
    assert case["answerability"] == "unanswerable"
    assert "does not list the volume" in case["expected_context"].casefold()
    assert "does not specify the rain barrel volume" in case["expected_output"].casefold()
    assert 'metadata.answerability == "unanswerable"' in evaluation.ANSWER_RELEVANCY_CRITERIA
    assert "source-specific explanation" in evaluation.ANSWER_RELEVANCY_CRITERIA
    assert case["expected_output"] in case["expected_context"] or (
        "does not specify" in case["expected_output"]
        and "does not list" in case["expected_context"]
    )


def test_matching_negative_polarity_alone_does_not_flag_answer_relevancy_conflict():
    case = {
        "case_id": "negative-with-generic-rationale",
        "actual_output": "No, dogs are not allowed in the growing area.",
        "expected_output": "Dogs are not allowed in the growing area.",
        "expected_answer_polarity": "negative",
        "expected_context": "Dogs are not allowed in the growing area.",
        "retrieval_context": ["Dogs are not allowed in the growing area."],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.5,
                "passed": False,
                "reason": "The answer could use more detail.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 1.0,
                "passed": True,
                "reason": "Correct.",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]

    assert finding["category"] == "insufficient_evidence"
    assert finding["status"] == "diagnostic_only"
    assert not any("polarity" in evidence for evidence in finding["evidence"])
    assert case["metrics"] == metrics_before


def test_answer_relevancy_inflected_contradiction_reason_is_flagged():
    case = {
        "case_id": "synthetic-chemical",
        "actual_output": "No, synthetic pesticides and herbicides are prohibited.",
        "expected_output": "No. Synthetic pesticides and herbicides are prohibited.",
        "expected_answer_polarity": "negative",
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": (
                    "The score is 0.00 because the output contains irrelevant statements "
                    "that contradict the question about the allowance of synthetic "
                    "pesticides and herbicides, making it completely unhelpful."
                ),
            }
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]

    assert finding["category"] == "suspected_inconsistency"
    assert finding["status"] == "requires_adjudication"
    assert "deterministic answer polarity agrees with dataset metadata" in finding["evidence"]
    assert case["metrics"] == metrics_before


@pytest.mark.parametrize(
    ("case_id", "actual", "expected", "reason", "expected_category"),
    [
        (
            "synthetic-chemical",
            "No, synthetic pesticides are prohibited.",
            "Synthetic pesticides are prohibited.",
            "The output directly contradicts the question about whether pesticides are allowed.",
            "suspected_inconsistency",
        ),
        (
            "dogs",
            "No, dogs are not allowed inside the fenced growing area.",
            "Dogs are not allowed inside the fenced growing area.",
            "This is a clear and relevant answer to the question asked.",
            "suspected_inconsistency",
        ),
        (
            "seeds",
            "No, the garden does not provide seeds.",
            "The garden does not provide seeds.",
            "The statement directly contradicts the question about whether seeds are provided.",
            "suspected_inconsistency",
        ),
        (
            "childcare",
            "No, the garden does not provide childcare.",
            "The garden does not provide childcare.",
            "The output directly states that childcare is not provided, which is irrelevant.",
            "insufficient_evidence",
        ),
    ],
)
def test_negative_answer_relevancy_findings_use_category_status_policy(
    case_id, actual, expected, reason, expected_category
):
    case = {
        "case_id": case_id,
        "actual_output": actual,
        "expected_output": expected,
        "expected_answer_polarity": "negative",
        "expected_context": expected,
        "retrieval_context": [expected],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": reason,
            },
            "answer_correctness": {
                "status": "completed",
                "score": 0.5 if case_id == "synthetic-chemical" else 1.0,
                "passed": case_id != "synthetic-chemical",
                "reason": "Correct answer to the requested negative question.",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["category"] == expected_category
    assert finding["status"] == (
        "diagnostic_only"
        if expected_category == "insufficient_evidence"
        else "requires_adjudication"
    )
    assert case["metrics"] == metrics_before


def test_negative_opening_does_not_hide_a_contradictory_claim():
    case = {
        "case_id": "negative-opening-contradictory-claim",
        "actual_output": "No, dogs are allowed inside the growing area.",
        "expected_output": "No, dogs are not allowed inside the growing area.",
        "expected_answer_polarity": "negative",
        "required_facts": [["dogs are not allowed"]],
        "forbidden_claims": ["dogs are allowed"],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.2,
                "passed": False,
                "reason": "The answer is too vague to assess.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": "Factually incorrect: it says dogs are allowed.",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))

    findings = evaluation._judge_inconsistencies([case], threshold=0.7)
    relevancy_finding = next(item for item in findings if item["metric"] == "answer_relevancy")
    deterministic = evaluation._deterministic_answer_validation(case, case["actual_output"])

    assert evaluation._answer_polarity(case["actual_output"]) == "negative"
    assert relevancy_finding["category"] == "insufficient_evidence"
    assert evaluation._classify_answer_correctness(case["metrics"], 0.7) == "incorrect"
    assert deterministic["status"] == "failed"
    assert any("forbidden claim" in failure for failure in deterministic["failures"])
    assert case["metrics"] == metrics_before


def test_parking_relevancy_self_contradiction_is_not_resolved_as_legitimate():
    case = {
        "case_id": "parking",
        "actual_output": "No, there is no on-site parking.",
        "expected_output": (
            "No. There is no on-site parking; bicycle racks are available at "
            "the Cedar Lane entrance."
        ),
        "expected_answer_polarity": "negative",
        "expected_context": "The garden has no on-site parking; bicycle racks are available.",
        "retrieval_context": [
            "The garden has no on-site parking; bicycle racks are available at "
            "the Cedar Lane entrance."
        ],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": (
                    "The response directly addresses the question but includes irrelevant "
                    "information about the lack of on-site parking."
                ),
            },
            "answer_correctness": {
                "status": "completed",
                "score": 0.6,
                "passed": False,
                "reason": "Correctly states there is no on-site parking.",
            },
        },
    }

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["category"] == "suspected_inconsistency"
    assert finding["status"] == "requires_adjudication"
    assert "directly addresses the question" in finding["reason"]


@pytest.mark.parametrize(
    ("case_id", "answer", "expected_context"),
    [
        (
            "seeds",
            "No, the garden does not provide seeds.",
            "The garden does not provide childcare, seeds, personal gloves, or "
            "individual storage lockers.",
        ),
        (
            "childcare",
            "No, the garden does not provide childcare.",
            "The garden does not provide childcare, seeds, personal gloves, or "
            "individual storage lockers.",
        ),
    ],
)
def test_contextual_precision_answer_bearing_context_conflict_is_adjudicated(
    case_id, answer, expected_context
):
    case = {
        "case_id": case_id,
        "actual_output": answer,
        "expected_output": answer,
        "expected_answer_polarity": "negative",
        "expected_context": expected_context,
        "retrieval_context": [expected_context],
        "metrics": {
            "contextual_precision": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": "The node is irrelevant although it directly answers the question.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 1.0,
                "passed": True,
                "reason": "Correct.",
            },
        },
    }

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["metric"] == "contextual_precision"
    assert finding["category"] == "suspected_inconsistency"
    assert finding["status"] == "requires_adjudication"
    assert case["metrics"]["contextual_precision"]["passed"] is False


def test_ambiguous_failed_metric_is_diagnostic_only():
    case = {
        "case_id": "ambiguous-case",
        "actual_output": "A short answer.",
        "expected_output": "A different expected answer.",
        "expected_answer_polarity": "not_applicable",
        "expected_context": "Supporting source passage.",
        "retrieval_context": ["Supporting source passage."],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.4,
                "passed": False,
                "reason": "The answer did not provide enough detail.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 0.5,
                "passed": False,
                "reason": "The answer may be incomplete.",
            },
        },
    }

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["category"] == "insufficient_evidence"
    assert finding["status"] == "diagnostic_only"


@pytest.mark.parametrize(
    ("case_id", "answer", "expected_context"),
    [
        (
            "seeds",
            "No, the garden does not provide seeds.",
            "The garden does not provide childcare, seeds, personal gloves, or "
            "individual storage lockers.",
        ),
        (
            "childcare",
            "No, the garden does not provide childcare.",
            "The garden does not provide childcare, seeds, personal gloves, or "
            "individual storage lockers.",
        ),
    ],
)
def test_context_precision_conflict_is_reported_when_expected_context_was_retrieved(
    case_id, answer, expected_context
):
    case = {
        "case_id": case_id,
        "expected_output": answer,
        "actual_output": answer,
        "expected_answer_polarity": "negative",
        "expected_context": expected_context,
        "retrieval_context": [expected_context],
        "metrics": {
            "contextual_precision": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": "The context is irrelevant although it directly answers the question.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 1.0,
                "passed": True,
                "reason": "Correct.",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))
    findings = evaluation._judge_inconsistencies([case], threshold=0.7)
    assert len(findings) == 1
    assert findings[0]["metric"] == "contextual_precision"
    assert findings[0]["category"] == "suspected_inconsistency"
    assert any("overlaps" in evidence for evidence in findings[0]["evidence"])
    assert case["metrics"] == metrics_before


def test_parking_answer_relevancy_self_contradiction_is_not_legitimate():
    case = {
        "case_id": "parking",
        "actual_output": "No, there is no on-site parking.",
        "expected_output": "No. There is no on-site parking; bicycle racks are available.",
        "expected_answer_polarity": "negative",
        "expected_context": "The garden has no on-site parking; bicycle racks are available.",
        "retrieval_context": [
            "The garden has no on-site parking; bicycle racks are available at "
            "the Cedar Lane entrance."
        ],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.0,
                "passed": False,
                "reason": (
                    "The response directly addresses the question but includes irrelevant "
                    "information about the lack of on-site parking."
                ),
            },
            "answer_correctness": {
                "status": "completed",
                "score": 0.6,
                "passed": False,
                "reason": "The response correctly states there is no on-site parking.",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["category"] == "suspected_inconsistency"
    assert finding["status"] == "requires_adjudication"
    assert case["metrics"]["answer_relevancy"]["score"] == 0.0
    assert case["metrics"]["answer_relevancy"]["passed"] is False
    assert case["metrics"] == metrics_before


def test_ambiguous_relevancy_finding_stays_diagnostic_only():
    case = {
        "case_id": "uncertain-answer",
        "actual_output": "A short answer.",
        "expected_output": "A different expected answer.",
        "expected_answer_polarity": "not_applicable",
        "expected_context": "A source passage.",
        "retrieval_context": ["A source passage."],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.4,
                "passed": False,
                "reason": "The answer did not provide enough detail.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 0.5,
                "passed": False,
                "reason": "The answer may be incomplete.",
            },
        },
    }

    finding = evaluation._judge_inconsistencies([case], threshold=0.7)[0]
    assert finding["category"] == "insufficient_evidence"
    assert finding["status"] == "diagnostic_only"


def test_quality_gate_separates_metric_failure_from_judge_inconsistency():
    metric_results = {
        name: {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "ok",
        }
        for name in evaluation.METRIC_NAMES
    }
    metric_results["answer_relevancy"] = {
        "status": "completed",
        "score": 0.0,
        "passed": False,
        "reason": "This is a clear and relevant answer.",
    }
    record = {
        "case_id": "dogs",
        "metric_threshold": 0.7,
        "answerability": "answerable",
        "expected_answer_polarity": "negative",
        "expected_output": "No, dogs are not allowed inside the fenced growing area.",
        "actual_output": "No, dogs are not allowed inside the fenced growing area.",
        "expected_context": "Dogs are not allowed inside the fenced growing area.",
        "retrieval_context": ["Dogs are not allowed inside the fenced growing area."],
        "metrics": metric_results,
        "answer_correctness_class": "correct",
        "abstention_correctness": {
            "status": "completed",
            "passed": True,
            "reason": "Expected answer was provided.",
        },
    }
    gate = evaluation._quality_gate([record], metric_thresholds_passed=False)
    assert gate["metric_threshold_failures"][0]["metric"] == "answer_relevancy"
    assert gate["answer_correctness_failures"] == []
    assert gate["abstention_failures"] == []
    assert gate["judge_execution_errors"] == []
    assert gate["judge_inconsistencies_requiring_adjudication"]
    assert gate["checks"]["judge_consistency_passed"] is False
    assert gate["passed"] is False


def test_insufficient_evidence_is_diagnostic_but_metric_failure_still_blocks_gate():
    metric_results = {
        name: {"status": "completed", "score": 0.9, "passed": True, "reason": "ok"}
        for name in evaluation.METRIC_NAMES
    }
    metric_results["answer_relevancy"] = {
        "status": "completed",
        "score": 0.2,
        "passed": False,
        "reason": "The answer may need additional detail.",
    }
    record = {
        "case_id": "uncertain-answer",
        "metric_threshold": 0.7,
        "answerability": "answerable",
        "expected_answer_polarity": "not_applicable",
        "expected_output": "A supported answer.",
        "actual_output": "A short answer.",
        "expected_context": "A source passage.",
        "retrieval_context": ["A source passage."],
        "metrics": metric_results,
        "answer_correctness_class": "correct",
        "abstention_correctness": {"status": "completed", "passed": True, "reason": "Answered."},
    }
    metric_results_before = json.loads(json.dumps(metric_results))

    gate = evaluation._quality_gate([record], metric_thresholds_passed=False)

    finding = gate["judge_inconsistencies_requiring_adjudication"][0]
    assert finding["category"] == "insufficient_evidence"
    assert finding["status"] == "diagnostic_only"
    assert finding["score"] == 0.2
    assert finding["reason"] == metric_results_before["answer_relevancy"]["reason"]
    assert gate["checks"]["judge_consistency_passed"] is True
    assert gate["checks"]["metric_thresholds_passed"] is False
    assert gate["metric_threshold_failures"][0]["metric"] == "answer_relevancy"
    assert gate["passed"] is False
    assert record["metrics"] == metric_results_before


@pytest.mark.parametrize("category", ["confirmed_inconsistency", "suspected_inconsistency"])
def test_confirmed_and_suspected_findings_remain_gate_blockers(monkeypatch, category):
    metric_results = {
        name: {"status": "completed", "score": 0.9, "passed": True, "reason": "ok"}
        for name in evaluation.METRIC_NAMES
    }
    record = {
        "case_id": "answer-case",
        "metric_threshold": 0.7,
        "answerability": "answerable",
        "expected_answer_polarity": "not_applicable",
        "expected_output": "The answer.",
        "actual_output": "The answer.",
        "expected_context": "The source.",
        "retrieval_context": ["The source."],
        "metrics": metric_results,
        "answer_correctness_class": "correct",
        "abstention_correctness": {"status": "completed", "passed": True, "reason": "Answered."},
    }
    finding = {
        "case_id": record["case_id"],
        "metric": "answer_relevancy",
        "score": 0.9,
        "threshold": 0.7,
        "reason": "Synthetic rationale conflict.",
        "evidence": ["synthetic test evidence"],
        "category": category,
        "status": "requires_adjudication",
    }
    monkeypatch.setattr(evaluation, "_judge_inconsistencies", lambda *_: [finding])

    gate = evaluation._quality_gate([record], metric_thresholds_passed=True)

    assert gate["judge_inconsistencies_requiring_adjudication"] == [finding]
    assert gate["checks"]["judge_consistency_passed"] is False
    assert gate["passed"] is False


def test_diagnostic_only_finding_does_not_block_otherwise_passing_gate(monkeypatch):
    metric_results = {
        name: {"status": "completed", "score": 0.9, "passed": True, "reason": "ok"}
        for name in evaluation.METRIC_NAMES
    }
    record = {
        "case_id": "answer-case",
        "metric_threshold": 0.7,
        "answerability": "answerable",
        "expected_answer_polarity": "not_applicable",
        "expected_output": "The answer.",
        "actual_output": "The answer.",
        "expected_context": "The source.",
        "retrieval_context": ["The source."],
        "metrics": metric_results,
        "answer_correctness_class": "correct",
        "abstention_correctness": {"status": "completed", "passed": True, "reason": "Answered."},
    }
    finding = {
        "case_id": record["case_id"],
        "metric": "answer_relevancy",
        "score": 0.9,
        "threshold": 0.7,
        "reason": "No contradiction can be established.",
        "evidence": ["diagnostic evidence"],
        "category": "insufficient_evidence",
        "status": "diagnostic_only",
    }
    monkeypatch.setattr(evaluation, "_judge_inconsistencies", lambda *_: [finding])

    gate = evaluation._quality_gate([record], metric_thresholds_passed=True)

    assert gate["judge_inconsistencies_requiring_adjudication"] == [finding]
    assert gate["checks"]["judge_consistency_passed"] is True
    assert gate["passed"] is True


def test_legitimate_relevancy_penalty_is_reported_but_not_called_inconsistent():
    case = {
        "case_id": "supplementary-answer",
        "actual_output": "The date is March. It also has irrelevant supplementary information.",
        "expected_output": "The date is March.",
        "expected_context": "The date is March.",
        "expected_answer_polarity": "not_applicable",
        "retrieval_context": ["The date is March."],
        "metrics": {
            "answer_relevancy": {
                "status": "completed",
                "score": 0.6,
                "passed": False,
                "reason": "Correct information plus irrelevant supplementary information.",
            },
            "answer_correctness": {
                "status": "completed",
                "score": 1,
                "passed": True,
                "reason": "ok",
            },
        },
    }
    metrics_before = json.loads(json.dumps(case["metrics"]))
    finding = evaluation._judge_inconsistencies([case], 0.7)[0]
    assert finding["category"] == "legitimate_metric_failure"
    assert finding["status"] == "resolved_metric_failure"
    assert case["metrics"] == metrics_before

    gate = evaluation._quality_gate([case], metric_thresholds_passed=False)
    assert gate["judge_inconsistencies_requiring_adjudication"][0]["category"] == (
        "legitimate_metric_failure"
    )
    assert gate["checks"]["judge_consistency_passed"] is True
    assert gate["checks"]["metric_thresholds_passed"] is False
    assert gate["passed"] is False


def test_quality_gate_separates_metric_execution_errors():
    metric_results = {
        name: {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "ok",
        }
        for name in evaluation.METRIC_NAMES
    }
    metric_results["faithfulness"] = {
        "status": "error",
        "score": None,
        "passed": False,
        "reason": "judge unavailable",
        "error_type": "TimeoutError",
    }
    record = {
        "case_id": "api-timeout",
        "metric_threshold": 0.7,
        "answerability": "answerable",
        "expected_answer_polarity": "not_applicable",
        "expected_output": "Expected answer",
        "actual_output": "Actual answer",
        "expected_context": "Expected context",
        "retrieval_context": ["Expected context"],
        "metrics": metric_results,
        "answer_correctness_class": "correct",
        "abstention_correctness": {
            "status": "completed",
            "passed": True,
            "reason": "Response answered.",
        },
    }
    gate = evaluation._quality_gate([record], metric_thresholds_passed=False)
    assert gate["judge_execution_errors"] == [
        {
            "case_id": "api-timeout",
            "metric": "faithfulness",
            "error_type": "TimeoutError",
            "reason": "judge unavailable",
        }
    ]
    assert gate["checks"]["judge_execution_errors_passed"] is False
    assert gate["passed"] is False


@pytest.mark.parametrize(
    ("answerability", "contexts", "expected_coverage_status"),
    [
        ("answerable", [], "failed"),
        ("unanswerable", [], "not_applicable"),
        ("answerable", ["supporting passage"], "passed"),
    ],
)
def test_retrieval_coverage_is_an_independent_quality_gate_check(
    answerability, contexts, expected_coverage_status
):
    metrics = {
        name: {
            "status": "completed",
            "score": 0.9,
            "passed": True,
            "reason": "ok",
        }
        for name in evaluation.METRIC_NAMES
    }
    if not contexts:
        for name in ("faithfulness", "contextual_precision"):
            metrics[name] = {
                "status": "not_applicable",
                "score": None,
                "passed": None,
                "reason": "no retrieved evidence",
            }
    if answerability == "answerable":
        metrics["source_absence_communication"] = {
            "status": "not_applicable",
            "score": None,
            "passed": None,
            "reason": "answerable case",
        }
    record = {
        "case_id": "coverage-case",
        "metric_threshold": 0.7,
        "answerability": answerability,
        "expected_answer_polarity": "not_applicable",
        "expected_output": "Expected answer",
        "actual_output": "Actual answer",
        "expected_context": "Supporting passage",
        "retrieval_context": contexts,
        "metrics": metrics,
        "answer_correctness_class": "correct",
        "deterministic_answer_validation": {"status": "passed", "failures": []},
        "abstention_correctness": {
            "status": "completed",
            "passed": True,
            "reason": "response behavior passed",
        },
    }
    coverage = evaluation._retrieval_coverage_summary([record])
    gate = evaluation._quality_gate(
        [record], metric_thresholds_passed=True, retrieval_coverage=coverage
    )

    assert coverage["cases"][0]["status"] == expected_coverage_status
    assert coverage["cases"][0]["expected_answerability"] == answerability
    assert coverage["cases"][0]["actual_context_count"] == len(contexts)
    if answerability == "answerable" and not contexts:
        assert coverage["failed_cases"] == [
            {
                "case_id": "coverage-case",
                "expected_answerability": "answerable",
                "actual_context_count": 0,
                "status": "failed",
                "reason": "Answerable case has no retrieved contexts.",
            }
        ]
        assert gate["checks"]["retrieval_coverage_passed"] is False
        assert gate["passed"] is False
    elif answerability == "unanswerable":
        assert coverage["failed_cases"] == []
        assert gate["checks"]["retrieval_coverage_passed"] is True
    else:
        assert gate["checks"]["retrieval_coverage_passed"] is True


@pytest.mark.parametrize(
    ("metric_pass", "baseline_means", "current_means", "expected_regression", "expected_pass"),
    [
        (True, 0.8, 0.8, True, True),
        (True, 0.9, 0.8, False, False),
        (False, 0.8, 0.8, True, False),
        (False, 0.9, 0.8, False, False),
    ],
)
def test_overall_status_combines_metric_and_regression_results(
    tmp_path, metric_pass, baseline_means, current_means, expected_regression, expected_pass
):
    baseline_file = _baseline(
        tmp_path / "baseline.json",
        {name: baseline_means for name in evaluation.METRIC_NAMES},
    )
    report = _report(
        metric_thresholds_passed=metric_pass,
        means={name: current_means for name in evaluation.METRIC_NAMES},
    )
    evaluation.compare_baseline(report, baseline_file, tolerance=0.05)
    assert report["metric_thresholds_passed"] is metric_pass
    assert report["regression_passed"] is expected_regression
    assert report["passed"] is expected_pass
    assert report["passed"] == (report["metric_thresholds_passed"] and report["regression_passed"])


def test_case_regression_cannot_be_hidden_by_equal_aggregate_mean(tmp_path):
    baseline = _baseline(tmp_path / "baseline.json")
    data = json.loads(baseline.read_text(encoding="utf-8"))
    case_a = _case_records({name: 0.85 for name in evaluation.METRIC_NAMES})[0]
    case_b = _case_records({name: 0.85 for name in evaluation.METRIC_NAMES})[0]
    case_a["case_id"] = "case-a"
    case_b["case_id"] = "case-b"
    data["cases"] = [case_a, case_b]
    baseline.write_text(json.dumps(data), encoding="utf-8")

    report = _report(metric_thresholds_passed=True)
    current_a = _case_records({name: 0.7 for name in evaluation.METRIC_NAMES})[0]
    current_b = _case_records({name: 1.0 for name in evaluation.METRIC_NAMES})[0]
    current_a["case_id"] = "case-a"
    current_b["case_id"] = "case-b"
    report["cases"] = [current_a, current_b]
    report["metric_means"] = {name: 0.85 for name in evaluation.METRIC_NAMES}
    evaluation.compare_baseline(report, baseline, tolerance=0.05)

    assert all(
        delta == pytest.approx(0.05) for delta in report["metric_deltas"].values()
    )
    case_findings = report["regression_comparison"]["case_level"]["failures"]
    assert any("case-a:faithfulness regressed" in failure for failure in case_findings)
    assert report["regression_passed"] is False


def test_case_regression_reports_missing_and_new_ids():
    current = _case_records({name: 0.9 for name in evaluation.METRIC_NAMES})
    current[0]["case_id"] = "case-1"
    new_case = _case_records({name: 0.9 for name in evaluation.METRIC_NAMES})[0]
    new_case["case_id"] = "case-new"
    current.append(new_case)
    comparison = evaluation._case_regression_comparison(
        current,
        [
            {
                "case_id": "case-1",
                "metrics": _case_records(
                    {name: 0.9 for name in evaluation.METRIC_NAMES}
                )[0]["metrics"],
            },
            {
                "case_id": "case-removed",
                "metrics": _case_records(
                    {name: 0.9 for name in evaluation.METRIC_NAMES}
                )[0]["metrics"],
            },
        ],
        tolerance=0.05,
    )
    assert comparison["missing_case_ids"] == ["case-removed"]
    assert comparison["new_case_ids"] == ["case-new"]
    assert comparison["passed"] is False


def test_case_regression_marks_newly_failing_metric():
    previous = _case_records({name: 0.9 for name in evaluation.METRIC_NAMES})
    current = _case_records({name: 0.9 for name in evaluation.METRIC_NAMES})
    current[0]["metrics"]["contextual_recall"] = {
        "status": "completed",
        "score": 0.6,
        "passed": False,
        "reason": "below threshold",
    }
    comparison = evaluation._case_regression_comparison(current, previous, tolerance=0.05)
    row = next(
        item
        for item in comparison["comparisons"]
        if item["metric"] == "contextual_recall"
    )
    assert row["newly_failing"] is True
    assert any("case-1:contextual_recall newly failed" in fail for fail in comparison["failures"])


def test_baseline_report_has_null_regression_and_metric_based_pass():
    passing = _report(metric_thresholds_passed=True)
    evaluation._set_overall_status(passing, None)
    assert passing["regression_comparison"] is None
    assert passing["regression_passed"] is None
    assert passing["passed"] is True

    failing = _report(metric_thresholds_passed=False)
    evaluation._set_overall_status(failing, None)
    assert failing["regression_passed"] is None
    assert failing["passed"] is False


def _write_tiny_dataset(path: Path, count: int = 2) -> Path:
    rows = [
        {
            "id": f"case-{index}",
            "input": f"question {index}",
            "expected_output": "answer",
            "expected_context": "context",
            "category": "unit",
        }
        for index in range(count)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


class _Response:
    def __init__(self, case_id: str, status_code: int = 200):
        self.case_id = case_id
        self.status_code = status_code
        self.text = "upstream unavailable" if status_code >= 400 else ""
        self.request = httpx.Request("POST", "http://test/query")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=self.request, response=self
            )

    def json(self):
        return {
            "answer": "answer",
            "contexts": [
                {
                    "document_id": "7ce0a7bd-930f-4cf3-a879-fc95c8989ec0",
                    "filename": "test.txt",
                    "content": "context",
                    "score": 0.9,
                }
            ],
            "retrieval_latency_ms": 1.0,
            "generation_latency_ms": 2.0,
            "total_latency_ms": 3.0,
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
                "embedding_tokens": 1,
                "estimated_cost_usd": None,
            },
            "model": "test-model",
        }


def _mock_runner_dependencies(monkeypatch):
    monkeypatch.setattr(evaluation.settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(evaluation, "GPTModel", lambda **kwargs: object())
    monkeypatch.setattr(
        evaluation.httpx,
        "Client",
        lambda **kwargs: _RealSyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(500, request=request)
            ),
            **kwargs,
        ),
    )
    monkeypatch.setattr(
        evaluation,
        "make_metrics",
        lambda threshold, judge: {name: _Metric() for name in evaluation.METRIC_NAMES},
    )


@pytest.mark.asyncio
async def test_evaluation_reuses_one_httpx_client_sequentially(tmp_path, monkeypatch):
    _mock_runner_dependencies(monkeypatch)
    dataset = _write_tiny_dataset(tmp_path / "cases.jsonl", 3)
    instances = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.case_ids = []
            self.closed = False
            instances.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            self.closed = True

        async def post(self, path, json):
            self.case_ids.append(json["question"])
            return _Response(json["question"])

    monkeypatch.setattr(evaluation.httpx, "AsyncClient", FakeClient)
    report = await evaluation.run_evaluation("http://service.test", dataset, 0.7)
    query_clients = [
        instance for instance in instances if instance.kwargs.get("base_url") == "http://service.test"
    ]
    assert len(query_clients) == 1
    assert query_clients[0].kwargs == {"base_url": "http://service.test", "timeout": 180}
    assert query_clients[0].case_ids == ["question 0", "question 1", "question 2"]
    assert all(instance.closed for instance in instances)
    assert report["dataset"]["case_count"] == 3
    assert report["cases"][0]["expected_context"] == "context"
    assert report["cases"][0]["actual_retrieval_context"][0]["content"] == "context"
    assert report["cases"][0]["answer_correctness_class"] == "correct"
    assert report["cases"][0]["abstention_correctness"]["status"] == "completed"
    assert report["judge_model_configuration"]["model"] == evaluation.settings.openrouter_chat_model
    assert (
        report["evaluation_metadata"]["metric_template_versions"]
        == evaluation.METRIC_TEMPLATE_VERSIONS
    )
    assert (
        report["metric_model_configuration"]["answer_relevancy"]["evaluation_template"]
        == evaluation.METRIC_TEMPLATE_VERSIONS["answer_relevancy"]
    )
    assert report["evaluation_metadata"]["judge_token_usage"] == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    assert report["evaluation_metadata"]["judge_estimated_cost_usd"] is None
    assert report["judge_usage"]["accounting_status"] == "unavailable"
    assert report["application_usage"]["query_response_usage_complete"] is True
    assert report["application_usage"]["provider_attempt_accounting_complete"] is False
    assert report["passed"] is True
    assert (
        report["evaluation_metadata"]["execution_plan"]["total_expected_metric_measure_calls"]
        == 18
    )
    json.dumps(report)


@pytest.mark.asyncio
async def test_normal_mode_empty_context_report_fails_answerable_retrieval_coverage(
    tmp_path, monkeypatch
):
    _mock_runner_dependencies(monkeypatch)
    dataset = _write_tiny_dataset(tmp_path / "empty-context-cases.jsonl", 1)

    class EmptyContextResponse(_Response):
        def json(self):
            payload = super().json()
            payload["contexts"] = []
            return payload

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return None

        async def post(self, path, json):
            return EmptyContextResponse(json["question"])

    monkeypatch.setattr(evaluation.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    report = await evaluation.run_evaluation("http://service.test", dataset, 0.7)

    case = report["cases"][0]
    assert case["retrieval_context"] == []
    assert case["retrieval_coverage"]["status"] == "failed"
    assert case["metrics"]["faithfulness"]["status"] == "not_applicable"
    assert case["metrics"]["contextual_precision"]["status"] == "not_applicable"
    assert report["metric_means"]["faithfulness"] is None
    assert report["metric_means"]["contextual_precision"] is None
    assert report["metric_execution_statuses"]["faithfulness"]["mean_denominator"] == 0
    assert report["retrieval_coverage"]["failed_cases"][0]["case_id"] == "case-0"
    assert report["quality_gate"]["checks"]["retrieval_coverage_passed"] is False
    assert report["passed"] is False
    plan = report["evaluation_metadata"]["execution_plan"]
    assert plan["total_expected_metric_measure_calls"] == 6
    assert plan["actual_total_metric_measure_calls"] == 4
    serialized_report = json.loads(json.dumps(report))
    assert (
        serialized_report["cases"][0]["metrics"]["contextual_precision"]["status"]
        == "not_applicable"
    )
    assert serialized_report["retrieval_coverage"]["failed_cases"][0]["actual_context_count"] == 0


@pytest.mark.asyncio
async def test_http_error_mentions_case_id_and_response_details(tmp_path, monkeypatch):
    _mock_runner_dependencies(monkeypatch)
    dataset = _write_tiny_dataset(tmp_path / "cases.jsonl", 1)

    class FailingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            self.closed = True

        async def post(self, path, json):
            return _Response(json["question"], status_code=503)

    monkeypatch.setattr(evaluation.httpx, "AsyncClient", lambda **kwargs: FailingClient())
    with pytest.raises(
        evaluation.EvaluationRequestError,
        match="case-0.*HTTP 503: upstream unavailable",
    ):
        await evaluation.run_evaluation("http://service.test", dataset, 0.7)


def test_baseline_cli_writes_report_and_exit_code_matches_passed(tmp_path, monkeypatch):
    async def fake_run(*args):
        return _report(metric_thresholds_passed=True)

    baseline = tmp_path / "baseline.json"
    output = tmp_path / "run.json"
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--baseline", "--baseline-file", str(baseline), "--output", str(output)],
    )
    assert evaluation.main() == 0
    saved = json.loads(baseline.read_text(encoding="utf-8"))
    assert saved["regression_comparison"] is None
    assert saved["regression_passed"] is None
    assert saved["metric_thresholds_passed"] is True
    assert saved["passed"] is True
    assert output.exists()


@pytest.mark.parametrize("metric_pass,expected_exit", [(True, 0), (False, 1)])
def test_cli_exit_code_matches_baseline_report_status(
    tmp_path, monkeypatch, metric_pass, expected_exit
):
    async def fake_run(*args):
        return _report(metric_thresholds_passed=metric_pass)

    baseline = tmp_path / "baseline.json"
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--baseline",
            "--baseline-file",
            str(baseline),
            "--output",
            str(tmp_path / "out.json"),
        ],
    )
    assert evaluation.main() == expected_exit
    assert baseline.exists() is metric_pass


@pytest.mark.parametrize(
    ("category", "status", "label"),
    [
        ("confirmed_inconsistency", "requires_adjudication", "CONFIRMED INCONSISTENCY"),
        ("suspected_inconsistency", "requires_adjudication", "SUSPECTED INCONSISTENCY"),
        ("insufficient_evidence", "diagnostic_only", "INSUFFICIENT EVIDENCE (DIAGNOSTIC)"),
        ("legitimate_metric_failure", "resolved_metric_failure", "LEGITIMATE METRIC FAILURE"),
    ],
)
def test_cli_prints_category_specific_finding_and_quality_failure_exits_one(
    tmp_path, monkeypatch, capsys, category, status, label
):
    async def fake_run(*args):
        report = _report(metric_thresholds_passed=False)
        report["quality_gate"] = {
            "judge_inconsistencies_requiring_adjudication": [
                {
                    "case_id": "dogs",
                    "metric": "answer_relevancy",
                    "category": category,
                    "status": status,
                    "evidence": ["polarity matched", "judge rationale says relevant"],
                }
            ]
        }
        return report

    baseline = tmp_path / "baseline.json"
    output = tmp_path / "report.json"
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--baseline",
            "--baseline-file",
            str(baseline),
            "--output",
            str(output),
        ],
    )

    assert evaluation.main() == 1
    error_output = capsys.readouterr().err
    assert label in error_output
    assert "polarity matched; judge rationale says relevant" in error_output
    assert output.exists()
    assert not baseline.exists()


def test_cli_refuses_to_overwrite_existing_baseline_before_evaluation(tmp_path, monkeypatch):
    calls = []

    async def fake_run(*args):
        calls.append(args)
        return _report(metric_thresholds_passed=True)

    baseline = tmp_path / "baseline.json"
    original = '{"existing": true}'
    baseline.write_text(original, encoding="utf-8")
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--baseline", "--baseline-file", str(baseline)],
    )

    assert evaluation.main() == 2
    assert calls == []
    assert baseline.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("baseline_mode", [False, True])
def test_cli_rejects_identical_output_and_baseline_paths_before_evaluation(
    tmp_path, monkeypatch, baseline_mode
):
    calls = []

    async def fake_run(*args):
        calls.append(args)
        return _report(metric_thresholds_passed=True)

    shared_path = tmp_path / "baseline.json"
    original = '{"existing": true}'
    shared_path.write_text(original, encoding="utf-8")
    argv = ["evaluate", "--baseline-file", str(shared_path), "--output", str(shared_path)]
    if baseline_mode:
        argv.append("--baseline")
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(sys, "argv", argv)

    assert evaluation.main() == 2
    assert calls == []
    assert shared_path.read_text(encoding="utf-8") == original


def test_output_baseline_collision_resolves_relative_and_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="must resolve to different paths"):
        evaluation._validate_distinct_output_and_baseline_paths(
            Path("reports/../reports/run.json"),
            (tmp_path / "reports" / "run.json").absolute(),
        )


@pytest.mark.skipif(
    evaluation.os.name != "nt", reason="Windows path comparison is case-insensitive"
)
def test_output_baseline_collision_ignores_windows_case(tmp_path):
    with pytest.raises(ValueError, match="must resolve to different paths"):
        evaluation._validate_distinct_output_and_baseline_paths(
            tmp_path / "Reports" / "run.json", tmp_path / "reports" / "RUN.JSON"
        )


def test_distinct_output_and_baseline_paths_are_valid(tmp_path):
    output = tmp_path / "run.json"
    baseline = tmp_path / "baseline.json"
    output.write_text("report", encoding="utf-8")
    baseline.write_text("baseline", encoding="utf-8")
    evaluation._validate_distinct_output_and_baseline_paths(output, baseline)


def test_output_baseline_hard_link_alias_is_rejected_before_evaluation_or_write(
    tmp_path, monkeypatch
):
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "run.json"
    original = '{"protected": true}'
    baseline.write_text(original, encoding="utf-8")
    try:
        evaluation.os.link(baseline, output)
    except OSError as exc:
        pytest.skip(f"hard links are not supported in this environment: {exc}")

    calls = []

    async def fake_run(*args):
        calls.append(args)
        return _report(metric_thresholds_passed=True)

    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--baseline-file", str(baseline), "--output", str(output)],
    )

    assert evaluation.main() == 2
    assert calls == []
    assert baseline.read_text(encoding="utf-8") == original
    assert output.read_text(encoding="utf-8") == original


def test_mocked_samefile_alias_is_rejected_before_evaluation_or_write(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "run.json"
    baseline_content = '{"baseline": true}'
    output_content = '{"report": true}'
    baseline.write_text(baseline_content, encoding="utf-8")
    output.write_text(output_content, encoding="utf-8")
    samefile_calls = []
    evaluation_calls = []

    def samefile_mock(first, second):
        samefile_calls.append((first, second))
        return True

    async def fake_run(*args):
        evaluation_calls.append(args)
        return _report(metric_thresholds_passed=True)

    monkeypatch.setattr(evaluation.os.path, "samefile", samefile_mock)
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--baseline-file", str(baseline), "--output", str(output)],
    )

    assert evaluation.main() == 2
    assert samefile_calls == [(output, baseline)]
    assert evaluation_calls == []
    assert baseline.read_text(encoding="utf-8") == baseline_content
    assert output.read_text(encoding="utf-8") == output_content


def test_output_baseline_symlink_alias_is_rejected(tmp_path):
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "run.json"
    baseline.write_text("baseline", encoding="utf-8")
    try:
        output.symlink_to(baseline)
    except OSError as exc:
        pytest.skip(f"symlink creation is not supported in this environment: {exc}")

    with pytest.raises(ValueError, match="must resolve to different paths"):
        evaluation._validate_distinct_output_and_baseline_paths(output, baseline)


def test_output_baseline_identity_check_errors_are_rejected(tmp_path, monkeypatch):
    output = tmp_path / "run.json"
    baseline = tmp_path / "baseline.json"
    output.write_text("report", encoding="utf-8")
    baseline.write_text("baseline", encoding="utf-8")

    def fail_samefile(*args):
        raise OSError("filesystem identity unavailable")

    monkeypatch.setattr(evaluation.os.path, "samefile", fail_samefile)
    with pytest.raises(ValueError, match="Could not verify.*distinct files"):
        evaluation._validate_distinct_output_and_baseline_paths(output, baseline)


@pytest.mark.parametrize("baseline_kind", ["missing", "malformed", "incompatible"])
def test_normal_cli_preserves_completed_report_when_baseline_comparison_fails(
    tmp_path, monkeypatch, baseline_kind
):
    async def fake_run(*args):
        report = _report(metric_thresholds_passed=True)
        report["run_id"] = "completed-run"
        return report

    baseline = tmp_path / "baseline.json"
    original_baseline = None
    if baseline_kind == "malformed":
        original_baseline = "{malformed"
        baseline.write_text(original_baseline, encoding="utf-8")
    elif baseline_kind == "incompatible":
        _baseline(baseline)
        parsed = json.loads(baseline.read_text(encoding="utf-8"))
        parsed["evaluation_metadata"]["policy_version"] = "incompatible"
        original_baseline = json.dumps(parsed, indent=2)
        baseline.write_text(original_baseline, encoding="utf-8")

    output = tmp_path / "run.json"
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--baseline-file", str(baseline), "--output", str(output)],
    )

    assert evaluation.main() == 2
    saved_report = json.loads(output.read_text(encoding="utf-8"))
    assert saved_report["run_id"] == "completed-run"
    assert saved_report["regression_comparison"] is None
    if baseline_kind == "missing":
        assert not baseline.exists()
    else:
        assert baseline.read_text(encoding="utf-8") == original_baseline


@pytest.mark.parametrize(("current_mean", "expected_exit"), [(0.8, 0), (0.7, 1)])
def test_normal_cli_exit_code_matches_combined_report_status(
    tmp_path, monkeypatch, current_mean, expected_exit
):
    async def fake_run(*args):
        return _report(
            metric_thresholds_passed=True,
            means={name: current_mean for name in evaluation.METRIC_NAMES},
        )

    baseline = _baseline(
        tmp_path / "baseline.json",
        {name: 0.8 for name in evaluation.METRIC_NAMES},
    )
    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--baseline-file",
            str(baseline),
            "--output",
            str(tmp_path / "out.json"),
        ],
    )
    assert evaluation.main() == expected_exit


def test_rejects_failed_baseline(tmp_path):
    baseline_file = _baseline(
        tmp_path / "baseline.json",
        passed=False,
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="did not pass"):
        evaluation.validate_baseline(report, baseline)


def test_policy_v7_rejects_v6_baseline_without_modifying_it(tmp_path):
    baseline_file = _baseline(tmp_path / "baseline-v6.json")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline["evaluation_metadata"]["policy_version"] = "6"
    baseline_file.write_text(json.dumps(baseline), encoding="utf-8")
    original = baseline_file.read_bytes()
    report = _report(metric_thresholds_passed=True)

    assert evaluation.EVALUATION_POLICY_VERSION == "7"
    with pytest.raises(ValueError, match="Evaluation policy version mismatch"):
        evaluation.validate_baseline(report, baseline)
    assert baseline_file.read_bytes() == original


def test_rejects_dataset_mismatch(tmp_path):
    baseline_file = _baseline(
        tmp_path / "baseline.json",
        dataset_hash="old-dataset-hash",
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="Dataset mismatch"):
        evaluation.validate_baseline(report, baseline)


def test_rejects_baseline_created_under_previous_empty_context_policy(tmp_path):
    baseline_file = _baseline(tmp_path / "previous-policy-baseline.json")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline["evaluation_metadata"]["policy_version"] = "4"
    report = _report(metric_thresholds_passed=True)

    with pytest.raises(ValueError, match="Evaluation policy version mismatch"):
        evaluation.validate_baseline(report, baseline)


def test_rejects_baseline_v5_after_answerability_aware_relevancy_policy_change(tmp_path):
    baseline_file = _baseline(tmp_path / "baseline-v5.json")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline["evaluation_metadata"]["policy_version"] = "5"
    report = _report(metric_thresholds_passed=True)

    with pytest.raises(ValueError, match="Evaluation policy version mismatch"):
        evaluation.validate_baseline(report, baseline)


def test_rejects_model_configuration_mismatch(tmp_path):
    config = _test_model_configuration()
    config["chat_model"] = "different-chat-model"

    baseline_file = _baseline(
        tmp_path / "baseline.json",
        model_configuration=config,
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="chat_model"):
        evaluation.validate_baseline(report, baseline)


def test_allows_retrieval_mode_change_between_runs(tmp_path):
    baseline_config = _test_model_configuration()
    baseline_config["retrieval_mode"] = "normal"

    current_config = _test_model_configuration()
    current_config["retrieval_mode"] = "degraded"

    _baseline(
        tmp_path / "baseline.json",
        model_configuration=baseline_config,
    )

    report = _report(metric_thresholds_passed=True)
    report["model_configuration"] = current_config

    baseline = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))

    evaluation.validate_baseline(report, baseline)


def test_rejects_missing_baseline_metric_score(tmp_path):
    means = {name: 0.8 for name in evaluation.METRIC_NAMES}
    means["faithfulness"] = None

    baseline_file = _baseline(
        tmp_path / "baseline.json",
        means=means,
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="faithfulness"):
        evaluation.validate_baseline(report, baseline)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "evaluation_metadata",
            {"policy_version": "old", "deepeval_version": "test-deepeval-version"},
            "policy version",
        ),
        (
            "metric_thresholds",
            {name: 0.8 for name in evaluation.METRIC_NAMES},
            "threshold mismatch",
        ),
        (
            "metric_model_configuration",
            {**_test_metric_model_configuration(), "faithfulness": {"model": "different"}},
            "metric_model_configuration mismatch",
        ),
    ],
)
def test_rejects_incompatible_policy_thresholds_and_metric_configuration(
    tmp_path, field, value, message
):
    baseline_file = _baseline(tmp_path / "baseline.json")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline[field] = value
    with pytest.raises(ValueError, match=message):
        evaluation.validate_baseline(_report(metric_thresholds_passed=True), baseline)


def test_rejects_incompatible_deepeval_version(tmp_path):
    baseline_file = _baseline(tmp_path / "baseline.json")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline["evaluation_metadata"]["deepeval_version"] = "different-version"
    with pytest.raises(ValueError, match="DeepEval version mismatch"):
        evaluation.validate_baseline(_report(metric_thresholds_passed=True), baseline)


def test_rejects_baseline_with_old_metric_template_configuration(tmp_path):
    baseline_file = _baseline(tmp_path / "baseline.json")
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline["metric_model_configuration"]["answer_relevancy"][
        "evaluation_template"
    ] = "previous-template"

    with pytest.raises(ValueError, match="metric_model_configuration mismatch"):
        evaluation.validate_baseline(_report(metric_thresholds_passed=True), baseline)


@pytest.mark.parametrize(("value", "expected"), [("0", 0.0), ("0.05", 0.05)])
def test_tolerance_parser_accepts_finite_nonnegative_values(value, expected):
    assert evaluation._parse_tolerance(value) == expected


@pytest.mark.parametrize("value", ["-0.01", "nan", "inf", "-inf"])
def test_tolerance_parser_rejects_negative_and_nonfinite_values(value):
    with pytest.raises(evaluation.argparse.ArgumentTypeError, match="finite number >= 0"):
        evaluation._parse_tolerance(value)


def test_invalid_tolerance_stops_cli_before_run_or_file_writes(tmp_path, monkeypatch, capsys):
    def unexpected_run(*args):
        raise AssertionError("evaluation must not start for invalid tolerance")

    baseline = tmp_path / "baseline.json"
    output = tmp_path / "report.json"
    monkeypatch.setattr(evaluation, "run_evaluation", unexpected_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--baseline",
            "--baseline-file",
            str(baseline),
            "--output",
            str(output),
            "--tolerance",
            "nan",
        ],
    )
    with pytest.raises(SystemExit) as error:
        evaluation.main()
    assert error.value.code == 2
    assert "tolerance must be a finite number >= 0" in capsys.readouterr().err
    assert not baseline.exists()
    assert not output.exists()


@pytest.mark.asyncio
async def test_invalid_api_response_mentions_case_id(tmp_path, monkeypatch):
    _mock_runner_dependencies(monkeypatch)

    dataset = _write_tiny_dataset(
        tmp_path / "cases.jsonl",
        1,
    )

    class InvalidResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "answer": "Some answer",
                # Required fields are deliberately missing.
            }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, path, json):
            return InvalidResponse()

    monkeypatch.setattr(
        evaluation.httpx,
        "AsyncClient",
        lambda **kwargs: FakeClient(),
    )

    with pytest.raises(
        evaluation.EvaluationRequestError,
        match="case-0.*ValidationError",
    ):
        await evaluation.run_evaluation(
            "http://service.test",
            dataset,
            0.7,
        )
