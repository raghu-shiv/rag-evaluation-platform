"""Request-level accounting for OpenAI-compatible judge calls."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

import httpx

_evaluation_scope: ContextVar[tuple[str, str] | None] = ContextVar(
    "rag_evaluation_scope", default=None
)


@contextmanager
def metric_request_scope(case_id: str | None, metric_name: str) -> Iterator[None]:
    """Attribute requests made in this context; missing context stays unattributed."""
    token = _evaluation_scope.set((case_id, metric_name))
    try:
        yield
    finally:
        _evaluation_scope.reset(token)


def _valid_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _token_value(usage: dict[str, Any], names: tuple[str, ...]) -> int | None:
    value = next((usage[name] for name in names if name in usage), None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


class JudgeUsageRecorder:
    """Collect one record per HTTPX request attempt without retaining prompts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempts: list[dict[str, Any]] = []
        self._attempt_numbers: dict[tuple[str | None, str | None], int] = {}
        self._request_ids: dict[int, str] = {}
        self._instrumentation_error_count = 0

    def sync_event_hooks(self) -> dict[str, list[Any]]:
        return {"request": [self._on_request], "response": [self._on_sync_response]}

    def async_event_hooks(self) -> dict[str, list[Any]]:
        return {"request": [self._on_async_request], "response": [self._on_async_response]}

    async def _on_async_request(self, request: httpx.Request) -> None:
        self._on_request(request)

    def _on_request(self, request: httpx.Request) -> None:
        try:
            scope = _evaluation_scope.get()
            case_id, metric_name = scope if scope is not None else (None, None)
            key = (case_id, metric_name)
            with self._lock:
                attempt_number = self._attempt_numbers.get(key, 0) + 1
                self._attempt_numbers[key] = attempt_number
                request_id = str(uuid4())
                attempt = {
                    "request_attempt_id": request_id,
                    "case_id": case_id,
                    "metric": metric_name,
                    "attempt_number": attempt_number,
                    "http_status": None,
                    "response_received": False,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "usage_status": "not_received",
                    "returned_model": None,
                    "provider_routing": None,
                    "provider_reported_cost_usd": None,
                    "provider_cost_status": "not_received",
                }
                self._attempts.append(attempt)
                self._request_ids[id(request)] = request_id
        except Exception:
            self._record_instrumentation_error()

    def _on_sync_response(self, response: httpx.Response) -> None:
        try:
            response.read()
            self._record_response(response)
        except Exception:
            self._record_instrumentation_error()

    async def _on_async_response(self, response: httpx.Response) -> None:
        try:
            await response.aread()
            self._record_response(response)
        except Exception:
            self._record_instrumentation_error()

    def _record_instrumentation_error(self) -> None:
        with self._lock:
            self._instrumentation_error_count += 1

    def _record_response(self, response: httpx.Response) -> None:
        with self._lock:
            request_id = self._request_ids.pop(id(response.request), None)
            attempt = next(
                (
                    record
                    for record in reversed(self._attempts)
                    if record["request_attempt_id"] == request_id
                ),
                None,
            )
            if attempt is None:
                return
            attempt["http_status"] = response.status_code
            attempt["response_received"] = True
            try:
                payload = response.json()
            except (ValueError, UnicodeDecodeError):
                attempt["usage_status"] = "malformed_response"
                attempt["provider_cost_status"] = "missing"
                return

            if not isinstance(payload, dict):
                attempt["usage_status"] = "malformed_response"
                attempt["provider_cost_status"] = "missing"
                return

            model = payload.get("model")
            if isinstance(model, str) and model:
                attempt["returned_model"] = model
            provider = payload.get("provider") or payload.get("provider_name")
            if isinstance(provider, str) and provider:
                attempt["provider_routing"] = provider

            usage = payload.get("usage")
            if usage is None:
                attempt["usage_status"] = "missing"
                attempt["provider_cost_status"] = "missing"
                return
            if not isinstance(usage, dict):
                attempt["usage_status"] = "malformed"
                attempt["provider_cost_status"] = "malformed"
                return

            prompt = _token_value(usage, ("prompt_tokens", "input_tokens"))
            completion = _token_value(usage, ("completion_tokens", "output_tokens"))
            total = _token_value(usage, ("total_tokens",))
            attempt["prompt_tokens"] = prompt
            attempt["completion_tokens"] = completion
            attempt["total_tokens"] = total
            attempt["usage_status"] = (
                "complete"
                if prompt is not None and completion is not None and total is not None
                else "malformed"
                if any(
                    name in usage
                    for name in (
                        "prompt_tokens",
                        "input_tokens",
                        "completion_tokens",
                        "output_tokens",
                        "total_tokens",
                    )
                )
                else "missing"
            )
            raw_cost = usage.get("cost")
            if raw_cost is None:
                attempt["provider_cost_status"] = "missing"
            else:
                cost = _valid_number(raw_cost)
                if cost is None:
                    attempt["provider_cost_status"] = "malformed"
                else:
                    attempt["provider_reported_cost_usd"] = float(cost)
                    attempt["provider_cost_status"] = "reported"

    def summary(
        self,
        *,
        requested_model: str,
        input_price_per_million: float | None,
        output_price_per_million: float | None,
    ) -> dict[str, Any]:
        with self._lock:
            attempts = [dict(attempt) for attempt in self._attempts]
            instrumentation_error_count = self._instrumentation_error_count

        token_names = ("prompt_tokens", "completion_tokens", "total_tokens")
        complete_usage = bool(attempts) and instrumentation_error_count == 0 and all(
            attempt["case_id"] is not None
            and attempt["metric"] is not None
            and attempt["response_received"]
            and attempt["usage_status"] == "complete"
            for attempt in attempts
        )
        known_totals = {
            name: sum(attempt[name] for attempt in attempts if attempt[name] is not None)
            for name in token_names
        }
        totals: dict[str, int | None] = {
            name: known_totals[name]
            if any(attempt[name] is not None for attempt in attempts)
            else None
            for name in token_names
        }
        models_match = bool(attempts) and all(
            attempt["returned_model"] == requested_model for attempt in attempts
        )
        if (
            complete_usage
            and models_match
            and input_price_per_million is not None
            and output_price_per_million is not None
        ):
            estimated_cost = (
                known_totals["prompt_tokens"] * input_price_per_million
                + known_totals["completion_tokens"] * output_price_per_million
            ) / 1_000_000
            cost_status = "complete_estimate"
        else:
            estimated_cost = None
            cost_status = "model_mismatch_or_unknown" if complete_usage else "incomplete"

        costs = [attempt["provider_reported_cost_usd"] for attempt in attempts]
        known_costs = [cost for cost in costs if cost is not None]
        provider_cost_complete = (
            bool(attempts)
            and instrumentation_error_count == 0
            and all(cost is not None for cost in costs)
        )
        provider_cost = sum(known_costs) if known_costs else None
        provider_cost_status = (
            "complete"
            if provider_cost_complete
            else "partial"
            if known_costs
            else "unavailable"
        )
        accounting_status = (
            "complete"
            if complete_usage
            else "partial"
            if attempts or instrumentation_error_count
            else "unavailable"
        )
        return {
            "requested_model": requested_model,
            "observed_model_matches_requested": models_match,
            "attempt_count": len(attempts),
            "instrumentation_error_count": instrumentation_error_count,
            "response_received_count": sum(attempt["response_received"] for attempt in attempts),
            "attributed_attempt_count": sum(
                attempt["case_id"] is not None and attempt["metric"] is not None
                for attempt in attempts
            ),
            "unattributed_attempt_count": sum(
                attempt["case_id"] is None or attempt["metric"] is None for attempt in attempts
            ),
            "accounting_status": accounting_status,
            "usage_complete": complete_usage,
            "token_totals": totals,
            "judge_estimated_cost_usd": estimated_cost,
            "estimated_cost_status": cost_status,
            "judge_provider_reported_cost_usd": provider_cost,
            "provider_cost_status": provider_cost_status,
            "missing_usage_attempt_count": sum(
                attempt["usage_status"] != "complete" for attempt in attempts
            ),
            "missing_provider_cost_attempt_count": sum(
                attempt["provider_cost_status"] != "reported" for attempt in attempts
            ),
            "observed_models": sorted(
                {attempt["returned_model"] for attempt in attempts if attempt["returned_model"]}
            ),
            "observed_provider_routes": sorted(
                {attempt["provider_routing"] for attempt in attempts if attempt["provider_routing"]}
            ),
            "attempts": attempts,
        }
