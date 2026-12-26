import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from app.judge_usage import JudgeUsageRecorder, metric_request_scope


def _payload(usage=None):
    return {
        "model": "router/model-revision",
        "provider": "provider-route-a",
        "choices": [],
        "usage": usage
        if usage is not None
        else {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "cost": 0.00003,
        },
    }


def test_sync_recorder_captures_attributed_usage_model_and_cost():
    recorder = JudgeUsageRecorder()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_payload(), request=request)
    )
    with httpx.Client(transport=transport, event_hooks=recorder.sync_event_hooks()) as client:
        with metric_request_scope("case-a", "answer_correctness"):
            client.post("https://openrouter.test/v1/chat/completions", json={})
    summary = recorder.summary(
        requested_model="router/model-revision",
        input_price_per_million=1.0,
        output_price_per_million=2.0,
    )
    attempt = summary["attempts"][0]
    assert (attempt["case_id"], attempt["metric"], attempt["attempt_number"]) == (
        "case-a",
        "answer_correctness",
        1,
    )
    assert (attempt["http_status"], attempt["response_received"]) == (200, True)
    assert (attempt["prompt_tokens"], attempt["completion_tokens"], attempt["total_tokens"]) == (
        10,
        4,
        14,
    )
    assert attempt["returned_model"] == "router/model-revision"
    assert attempt["provider_routing"] == "provider-route-a"
    assert attempt["provider_reported_cost_usd"] == 0.00003
    assert summary["accounting_status"] == "complete"
    assert summary["judge_estimated_cost_usd"] == pytest.approx(0.000018)
    assert summary["judge_provider_reported_cost_usd"] == 0.00003


@pytest.mark.asyncio
async def test_async_recorder_counts_each_retry_attempt_once():
    recorder = JudgeUsageRecorder()
    responses = [
        lambda request: httpx.Response(503, json={"error": "temporary"}, request=request),
        lambda request: httpx.Response(200, json=_payload(), request=request),
    ]
    call_count = 0

    def handler(request):
        nonlocal call_count
        response = responses[call_count](request)
        call_count += 1
        return response

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        event_hooks=recorder.async_event_hooks(),
    ) as client:
        with metric_request_scope("case-b", "faithfulness"):
            await client.post("https://openrouter.test/v1/chat/completions", json={})
            await client.post("https://openrouter.test/v1/chat/completions", json={})
    attempts = recorder.summary(
        requested_model="router/model-revision",
        input_price_per_million=1,
        output_price_per_million=2,
    )["attempts"]
    assert len(attempts) == 2
    assert [attempt["attempt_number"] for attempt in attempts] == [1, 2]
    assert [attempt["http_status"] for attempt in attempts] == [503, 200]
    assert attempts[0]["response_received"] is True
    assert attempts[0]["usage_status"] == "missing"
    assert attempts[0]["prompt_tokens"] is None
    assert attempts[1]["usage_status"] == "complete"


@pytest.mark.parametrize(
    ("usage", "expected_status"),
    [(None, "missing"), ("invalid", "malformed"), ({"prompt_tokens": "10"}, "malformed")],
)
def test_missing_or_malformed_usage_is_not_zero(usage, expected_status):
    recorder = JudgeUsageRecorder()
    payload = {"model": "test-model", "usage": usage}
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload, request=request)
    )
    with httpx.Client(transport=transport, event_hooks=recorder.sync_event_hooks()) as client:
        with metric_request_scope("case-c", "answer_relevancy"):
            client.post("https://openrouter.test/v1/chat/completions", json={})
    summary = recorder.summary(
        requested_model="router/model-revision",
        input_price_per_million=1,
        output_price_per_million=2,
    )
    attempt = summary["attempts"][0]
    assert attempt["usage_status"] == expected_status
    assert attempt["prompt_tokens"] is None
    assert attempt["completion_tokens"] is None
    assert attempt["total_tokens"] is None
    assert summary["usage_complete"] is False
    assert summary["judge_estimated_cost_usd"] is None
    assert summary["accounting_status"] == "partial"


def test_transport_failure_and_unattributed_request_are_explicit():
    failed = JudgeUsageRecorder()

    def raise_connect_error(request):
        raise httpx.ConnectError("offline test", request=request)

    with httpx.Client(
        transport=httpx.MockTransport(raise_connect_error), event_hooks=failed.sync_event_hooks()
    ) as client:
        with metric_request_scope("case-d", "faithfulness"), pytest.raises(httpx.ConnectError):
            client.post("https://openrouter.test/v1/chat/completions", json={})
    failed_attempt = failed.summary(
        requested_model="router/model-revision",
        input_price_per_million=1,
        output_price_per_million=1,
    )["attempts"][0]
    assert failed_attempt["case_id"] == "case-d"
    assert failed_attempt["response_received"] is False
    assert failed_attempt["usage_status"] == "not_received"

    unattributed = JudgeUsageRecorder()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_payload(), request=request)
    )
    with httpx.Client(transport=transport, event_hooks=unattributed.sync_event_hooks()) as client:
        client.post("https://openrouter.test/v1/chat/completions", json={})
    summary = unattributed.summary(
        requested_model="router/model-revision",
        input_price_per_million=1,
        output_price_per_million=1,
    )
    assert summary["unattributed_attempt_count"] == 1
    assert summary["attempts"][0]["case_id"] is None
    assert summary["accounting_status"] == "partial"


def test_configured_price_estimate_is_not_applied_to_different_returned_model():
    recorder = JudgeUsageRecorder()
    payload = _payload()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload, request=request)
    )
    with httpx.Client(transport=transport, event_hooks=recorder.sync_event_hooks()) as client:
        with metric_request_scope("case-model", "answer_correctness"):
            client.post("https://openrouter.test/v1/chat/completions", json={})
    summary = recorder.summary(
        requested_model="another/requested-model",
        input_price_per_million=1,
        output_price_per_million=1,
    )
    assert summary["usage_complete"] is True
    assert summary["observed_model_matches_requested"] is False
    assert summary["judge_estimated_cost_usd"] is None
    assert summary["estimated_cost_status"] == "model_mismatch_or_unknown"


@pytest.mark.asyncio
async def test_contextvars_propagated_by_asyncio_worker_thread_keep_attribution():
    recorder = JudgeUsageRecorder()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_payload(), request=request)
    )
    with httpx.Client(transport=transport, event_hooks=recorder.sync_event_hooks()) as client:
        with metric_request_scope("case-thread", "contextual_recall"):
            await asyncio.to_thread(
                client.post, "https://openrouter.test/v1/chat/completions", json={}
            )
    attempt = recorder.summary(
        requested_model="router/model-revision",
        input_price_per_million=1,
        output_price_per_million=1,
    )["attempts"][0]
    assert attempt["case_id"] == "case-thread"
    assert attempt["metric"] == "contextual_recall"


def test_provider_free_preflight_does_not_import_provider_packages():
    root = Path(__file__).resolve().parents[1]
    dataset = root / "data" / "evaluation_cases.jsonl"
    script = "\n".join(
        [
            "import builtins, runpy, sys",
            "original = builtins.__import__",
            "def guarded(name, *args, **kwargs):",
            "    if name.split('.')[0] in {'deepeval', 'openai', 'httpx'}:",
            "        raise AssertionError('provider package imported: ' + name)",
            "    return original(name, *args, **kwargs)",
            "builtins.__import__ = guarded",
            "sys.argv = ['app.preflight', '--dataset', sys.argv[1]]",
            "runpy.run_module('app.preflight', run_name='__main__')",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(dataset)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    assert report["mode"] == "provider_free_preflight"
    assert report["execution_plan"]["case_count"] == 30
    assert report["execution_plan"]["total_expected_metric_measure_calls"] == 181
    assert report["external_requests_made"] is False
    assert report["reports_or_baselines_written"] is False
