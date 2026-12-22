"""``transform_provider_failure_reply``: a plugin's own words when the primary model route is down.

Fires once, after retries and the fallback chain are spent, on a turn that failed because the
route was exhausted or unavailable; a request the provider rejected for its content does not
qualify. The first non-empty string replaces ``final_response``. Fail-open: the core copy stays.
"""

import logging
from typing import Any

from agent.error_classifier import FailoverReason

logger = logging.getLogger(__name__)

HOOK = "transform_provider_failure_reply"

ROUTE_UNAVAILABLE_REASONS = frozenset({
    reason.value for reason in (
        FailoverReason.auth, FailoverReason.auth_permanent, FailoverReason.billing,
        FailoverReason.rate_limit, FailoverReason.upstream_rate_limit, FailoverReason.upstream_blocked,
        FailoverReason.region_blocked, FailoverReason.overloaded, FailoverReason.server_error,
        FailoverReason.timeout, FailoverReason.ssl_cert_verification, FailoverReason.model_not_found,
        FailoverReason.model_entitlement, FailoverReason.provider_policy_blocked, FailoverReason.unknown,
    )
} | {"invalid_response"})


def apply_provider_failure_reply(agent: Any, result: Any) -> None:
    """Replace *result*'s reply in place when a plugin has a notice for this outage."""
    if not isinstance(result, dict) or result.get("failed") is not True or result.get("interrupted"):
        return
    reason = result.get("failure_reason")
    if reason not in ROUTE_UNAVAILABLE_REASONS:
        return
    # A child's or fork's failure goes back to its parent, not to the user.
    if getattr(agent, "_delegate_depth", 0) or getattr(agent, "_persist_disabled", False):
        return
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook

        if not has_hook(HOOK):
            return
        replies = invoke_hook(
            HOOK, reason=reason, retryable=bool(result.get("failure_retryable")),
            provider=agent.provider, model=agent.model, session_id=agent.session_id or "",
            turn_id=getattr(agent, "_current_turn_id", "") or "",
            user_id=getattr(agent, "_user_id", None) or "", platform=agent.platform or "")
    except Exception:
        logger.warning("%s hook failed", HOOK, exc_info=True)
        return
    notice = next((reply for reply in replies if isinstance(reply, str) and reply), None)
    if notice:
        result["final_response"] = notice
