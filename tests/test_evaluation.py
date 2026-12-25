import json
import sys
from pathlib import Path

import httpx
import pytest
from deepeval.test_case import LLMTestCase

import app.evaluate as evaluation


def _test_model_configuration():
    return {
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chat_model": "test-chat-model",
        "embedding_model": "test-embedding-model",
        "evaluation_judge_model": "test-chat-model",
        "retrieval_mode": "normal",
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
                "metric_means": means
                or {
                    name: 0.8
                    for name in evaluation.METRIC_NAMES
                },
                "dataset": {
                    "sha256": dataset_hash,
                },
                "model_configuration": (
                    model_configuration or _test_model_configuration()
                ),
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
        "metric_means": means
        or {
            name: 0.8
            for name in evaluation.METRIC_NAMES
        },
        "dataset": {
            "sha256": "test-dataset-hash",
        },
        "model_configuration": _test_model_configuration(),
        "cases": [],
        "regression_comparison": None,
        "regression_passed": None,
        "regression_failures": [],
        "baseline_run_id": None,
        "metric_deltas": None,
        "passed": metric_thresholds_passed,
    }

def test_dataset_loads_versioned_cases_and_categories():
    cases = evaluation.load_dataset(Path("data/evaluation_cases.jsonl"))
    assert len(cases) >= 25
    assert {
        "document_understanding",
        "retrieval_accuracy",
        "answer_correctness",
        "context_grounding",
        "unanswerable_question",
    } <= {case["category"] for case in cases}


def test_dataset_validation_reports_invalid_json_and_missing_fields(tmp_path):
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"id":\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        evaluation.load_dataset(malformed)

    incomplete = tmp_path / "incomplete.jsonl"
    incomplete.write_text(json.dumps({"id": "only-id"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        evaluation.load_dataset(incomplete)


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
        "AnswerRelevancyMetric",
        "ContextualPrecisionMetric",
        "ContextualRecallMetric",
    ):
        monkeypatch.setattr(
            evaluation,
            metric_name,
            lambda **kwargs: metric_calls.append(kwargs) or object(),
        )

    metrics = evaluation.make_metrics(0.7)
    assert set(metrics) == set(evaluation.METRIC_NAMES)
    assert judge_args == {
        "model": evaluation.settings.openrouter_chat_model,
        "api_key": "test-key",
        "base_url": evaluation.settings.openrouter_base_url,
    }
    assert len(metric_calls) == 4
    assert all(call["threshold"] == 0.7 for call in metric_calls)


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
    test_case = LLMTestCase(input="q", actual_output="a", expected_output="a")
    results = evaluation.evaluate_metrics(test_case, 0.7, judge=object())
    assert all(result["status"] == "completed" for result in results.values())
    assert all(result["score"] == 0.9 and result["passed"] for result in results.values())
    assert all("error_type" not in result for result in results.values())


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
    test_case = LLMTestCase(input="q", actual_output="a", expected_output="a")
    results = evaluation.evaluate_metrics(test_case, 0.7, judge=object())
    calls.extend(results)
    assert len(calls) == 4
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
                    "status": "error" if name == "faithfulness" else "completed",
                    "score": None if name == "faithfulness" else 0.8,
                    "passed": name != "faithfulness",
                }
                for name in evaluation.METRIC_NAMES
            }
        }
    ]
    means, statuses, passed = evaluation._metric_summary(cases)
    assert means["faithfulness"] is None
    assert means["answer_relevancy"] == 0.8
    assert statuses["faithfulness"] == {"completed": 0, "errors": 1, "threshold_failures": 0}
    assert passed is False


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
    assert len(instances) == 1
    assert instances[0].kwargs == {"base_url": "http://service.test", "timeout": 180}
    assert instances[0].case_ids == ["question 0", "question 1", "question 2"]
    assert instances[0].closed is True
    assert report["dataset"]["case_count"] == 3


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

    baseline = _baseline(tmp_path / "baseline.json")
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

    baseline = json.loads(
        baseline_file.read_text(encoding="utf-8")
    )

    with pytest.raises(ValueError, match="did not pass"):
        evaluation.validate_baseline(report, baseline)


def test_rejects_dataset_mismatch(tmp_path):
    baseline_file = _baseline(
        tmp_path / "baseline.json",
        dataset_hash="old-dataset-hash",
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(
        baseline_file.read_text(encoding="utf-8")
    )

    with pytest.raises(ValueError, match="Dataset mismatch"):
        evaluation.validate_baseline(report, baseline)


def test_rejects_model_configuration_mismatch(tmp_path):
    config = _test_model_configuration()
    config["chat_model"] = "different-chat-model"

    baseline_file = _baseline(
        tmp_path / "baseline.json",
        model_configuration=config,
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(
        baseline_file.read_text(encoding="utf-8")
    )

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

    baseline = json.loads(
        (tmp_path / "baseline.json").read_text(encoding="utf-8")
    )

    evaluation.validate_baseline(report, baseline)


def test_rejects_missing_baseline_metric_score(tmp_path):
    means = {
        name: 0.8
        for name in evaluation.METRIC_NAMES
    }
    means["faithfulness"] = None

    baseline_file = _baseline(
        tmp_path / "baseline.json",
        means=means,
    )

    report = _report(metric_thresholds_passed=True)

    baseline = json.loads(
        baseline_file.read_text(encoding="utf-8")
    )

    with pytest.raises(ValueError, match="faithfulness"):
        evaluation.validate_baseline(report, baseline)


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
