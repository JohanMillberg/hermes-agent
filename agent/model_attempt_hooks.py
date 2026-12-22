"""``on_model_attempt``: one content-free telemetry event per primary model request attempt.

Unlike ``post_api_request``/``api_request_error`` the payload never holds prompts, responses or
provider error text, and it also covers interrupted attempts, retries made inside one streaming
call and the iteration-limit summary. Auxiliary calls report through ``post_auxiliary_call``.
Observer only and fail-open.
"""

import logging
import time
from contextlib import suppress
from typing import Any, Callable, Optional

from hermes_constants import PARTIAL_STREAM_STUB_ID

logger = logging.getLogger(__name__)

HOOK = "on_model_attempt"


class _Attempt:
    """The request in flight; :meth:`report` emits it and starts the clock for a retry."""

    def __init__(self, agent: Any, api_request_id: str, turn_id: str):
        self.agent, self.api_request_id, self.turn_id = agent, api_request_id, turn_id
        self._restart()

    def _restart(self) -> None:
        self.started_at, self._start = time.time(), time.monotonic()

    def report(self, outcome: str, *, response: Any = None, error_type: Optional[str] = None,
               status_code: Optional[int] = None) -> None:
        try:
            from hermes_cli.lifecycle import invoke_hook

            agent = self.agent
            last_id, count = getattr(agent, "_model_attempt_count", ("", 0))
            count = count + 1 if last_id == self.api_request_id else 1
            agent._model_attempt_count = (self.api_request_id, count)
            usage, cost_usd, cost_status = _usage_and_cost(agent, response)
            latency = time.monotonic() - self._start
            invoke_hook(
                HOOK, session_id=agent.session_id or "", turn_id=self.turn_id,
                api_request_id=self.api_request_id, user_id=getattr(agent, "_user_id", None) or "",
                platform=agent.platform or "", provider=agent.provider, model=agent.model,
                response_model=getattr(response, "model", None), api_mode=agent.api_mode,
                attempt=count, outcome=outcome, error_type=error_type, status_code=status_code,
                started_at=self.started_at, ended_at=self.started_at + latency, latency_s=latency,
                usage=usage, cost_usd=cost_usd, cost_status=cost_status,
            )
        except Exception:  # an observer must never fail the model call
            logger.debug("%s hook failed", HOOK, exc_info=True)
        self._restart()

    def failed(self, error: BaseException) -> None:
        status = getattr(error, "status_code", None)
        self.report("interrupted" if isinstance(error, InterruptedError) else "error",
                    error_type=type(error).__name__,
                    status_code=status if isinstance(status, int) else None)

    def returned(self, response: Any) -> None:
        error_type = None
        with suppress(Exception):
            from agent.turn_recovery import validate_response_shape

            if getattr(response, "id", None) == PARTIAL_STREAM_STUB_ID:
                error_type = "PartialStream"
            elif validate_response_shape(self.agent, response)[0]:
                error_type = "InvalidAPIResponse"
        self.report("error" if error_type else "ok", response=response, error_type=error_type)


def _usage_and_cost(agent: Any, response: Any) -> tuple[Optional[dict], Optional[float], str]:
    with suppress(Exception):
        usage = agent._usage_summary_for_api_request_hook(response)
        if usage:
            from agent.turn_usage import usage_cost_or_unknown
            from agent.usage_pricing import normalize_usage

            cost = usage_cost_or_unknown(
                agent.model, normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode),
                provider=agent.provider, base_url=agent.base_url, api_key=getattr(agent, "api_key", ""))
            amount = None if cost.amount_usd is None else float(cost.amount_usd)
            return usage, amount, cost.status
    return None, None, "unknown"


def _subscribed(agent: Any) -> bool:
    if getattr(agent, "_loop_aux_task", None):  # a plugin session fork: auxiliary work
        return False
    try:
        from hermes_cli.lifecycle import has_hook

        return has_hook(HOOK)
    except Exception:  # an observer must never fail the model call
        logger.debug("%s subscription check failed", HOOK, exc_info=True)
        return False


def observe_model_attempt(agent: Any, api_request_id: str, turn_id: str, call: Callable[[], Any]) -> Any:
    """Run one provider request, reporting how it ended."""
    if not _subscribed(agent):
        return call()
    attempt = agent._model_attempt = _Attempt(agent, api_request_id, turn_id)
    try:
        response = call()
    except BaseException as error:
        attempt.failed(error)
        raise
    else:
        attempt.returned(response)
        return response
    finally:
        agent._model_attempt = None


def managed_summary_call(agent: Any, api_request_id: str, request: Any, callback: Callable, *,
                         retry_count: int) -> Any:
    """One iteration-limit summary request, through the relay and observed like a loop request."""
    from agent import relay_llm

    return observe_model_attempt(
        agent, api_request_id, getattr(agent, "_current_turn_id", "") or "",
        lambda: relay_llm.execute_current(
            request, callback,
            name=str(getattr(agent, "provider", "") or "provider"),
            model_name=str(getattr(agent, "model", "") or ""),
            metadata={"api_mode": str(getattr(agent, "api_mode", "") or "chat_completions"),
                      "api_request_id": api_request_id, "call_role": "iteration_summary",
                      "retry_count": retry_count},
            defer_logical_completion=True))


def report_stream_retry(agent: Any, error: BaseException) -> None:
    """A streaming call dropped a failed attempt and is about to retry inside the same request."""
    attempt = getattr(agent, "_model_attempt", None)
    if isinstance(attempt, _Attempt):
        attempt.failed(error)
