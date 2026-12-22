"""``post_gateway_delivery``: when an inbound message arrived and when its reply reached the chat.

One event per message the adapter processed, content-free, observer only and fail-open. The
adapter opens the record; the runner notes which agent turn answered it.
"""

import logging
import time
from contextvars import ContextVar
from typing import Any, Optional

logger = logging.getLogger(__name__)

HOOK = "post_gateway_delivery"

_turn: ContextVar[Optional[dict[str, Any]]] = ContextVar("gateway_delivery_turn", default=None)


class DeliveryTally:
    """Outcome of the sends made for one reply."""

    attempted = succeeded = False

    def record(self, result: Any) -> None:
        if result is not None:
            self.attempted = True
            self.succeeded = self.succeeded or bool(getattr(result, "success", False))

    @property
    def outcome(self) -> str:
        if not self.attempted:
            return "no_reply"
        return "delivered" if self.succeeded else "failed"


def begin_delivery() -> None:
    _turn.set({})


def note_delivery_turn(agent_result: Any) -> None:
    """Record the turn answering the message in flight; a streamed reply is already in the chat."""
    record = _turn.get()
    if record is None or not isinstance(agent_result, dict):
        return
    streamed = bool(agent_result.get("already_sent"))
    record.update(session_id=agent_result.get("session_id") or "",
                  turn_id=agent_result.get("turn_id") or "",
                  streamed=streamed, streamed_at=time.time() if streamed else None)


async def report_delivery(adapter: Any, event: Any, outcome: str) -> None:
    """Fire the hook; *outcome* is ``delivered``, ``failed`` or ``no_reply`` (nothing to send)."""
    record = _turn.get()
    if record is None:
        record = {}
    if event.internal or record.get("reported"):  # a failure after the report is not a second message
        return
    record["reported"] = True
    streamed = bool(record.get("streamed"))
    delivered_at = time.time()
    if streamed and outcome == "no_reply":
        outcome, delivered_at = "delivered", record["streamed_at"]
    try:
        from hermes_cli.lifecycle import ainvoke_hook, has_hook

        with adapter._media_delivery_scope(event.source):
            if not has_hook(HOOK):
                return
            source = event.source
            await ainvoke_hook(
                HOOK, platform=source.platform.value, chat_type=source.chat_type,
                user_id=source.user_id or "", chat_id=source.chat_id, message_id=event.message_id or "",
                session_id=record.get("session_id", ""), turn_id=record.get("turn_id", ""),
                received_at=event._received_at,
                delivered_at=delivered_at if outcome == "delivered" else None,
                outcome=outcome, streamed=streamed)
    except Exception:  # an observer must never disturb delivery
        logger.debug("%s hook failed", HOOK, exc_info=True)
