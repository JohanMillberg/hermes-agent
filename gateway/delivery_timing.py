"""``post_gateway_delivery``: when an inbound message arrived and when its reply reached the chat.

One event per message that was answered, content-free, observer only and fail-open. Whoever sends
the reply (the adapter task, or the shared runtime's busy observer) opens the record; the runner
notes which agent turn answered it, and closes it early when a queued or interrupting follow-up
takes over the same adapter task. Under a session authority the turn runs in its drain task, so
the record and the turn's notes are joined by admission id. ``delivered`` means the reply
text reached the chat (attachments count only for a reply without text).
"""

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

logger = logging.getLogger(__name__)

HOOK = "post_gateway_delivery"

_turn: ContextVar[Optional[dict[str, Any]]] = ContextVar("gateway_delivery_turn", default=None)


class DeliveryTally:
    """Outcome of the sends made for one reply."""

    attempted = succeeded = False
    text_sent: Optional[bool] = None

    def record_text(self, result: Any) -> None:
        if result is not None:
            self.record(result)
            self.text_sent = bool(getattr(result, "success", False))

    def record(self, result: Any) -> None:
        if result is not None:
            self.attempted = True
            self.succeeded = self.succeeded or bool(getattr(result, "success", False))

    @property
    def outcome(self) -> str:
        if self.text_sent is None and not self.attempted:
            return "no_reply"
        sent = self.succeeded if self.text_sent is None else self.text_sent
        return "delivered" if sent else "failed"


def begin_delivery(event: Any) -> None:
    _turn.set({"event": event})


def join_admission(turns: dict, admission_id: str) -> None:
    """The message being delivered was admitted: its turn's notes are those of *admission_id*."""
    record = _turn.get()
    if record is not None and "event" in record:
        record["turn"] = turns.setdefault(admission_id, {})


def message_was_admitted() -> bool:
    """False for input no turn of its own answers (a steer, a command)."""
    return "turn" in (_turn.get() or {})


def note_message_dropped() -> None:
    """The admitted message was cancelled before any turn answered it (a later /stop or /new)."""
    record = _turn.get()
    if record is not None:
        record["interrupted"] = True


@contextmanager
def admitted_turn(turns: dict, admission_id: str):
    """Collect one admitted turn's notes apart: the drain task outlives the message that began it."""
    token = _turn.set(turns.setdefault(admission_id, {}))
    try:
        yield
    finally:
        _turn.reset(token)


def note_delivery_agent(agent_holder: list) -> None:
    """Keep the running turn's agent reachable: a cancelled turn never returns a result."""
    record = _turn.get()
    if record is not None:
        record["agent_holder"] = agent_holder


def note_reply_result(result: Any) -> None:
    """Record the text send of a reply the runner made itself; ``True`` means already streamed."""
    if result is not None:
        sent = result is True or bool(getattr(result, "success", False))
        note_reply_outcome("delivered" if sent else "failed")


def note_reply_outcome(outcome: str) -> None:
    """Record the outcome of a reply the runner sent itself, ahead of a follow-up."""
    record = _turn.get()
    if record is not None:
        record.update(sent_outcome=outcome, sent_at=time.time())


async def report_before_followup(adapter: Any, followup_event: Any, interrupted: bool) -> None:
    """Close the record of the message just answered and open one for *followup_event*.

    A follow-up without an event (steer, interrupt text) is not a message and gets no record."""
    record = _turn.get()
    if record is None:
        return
    if "event" not in record:  # an authority turn, reported by its sender: keep its notes its own
        _turn.set({})
        return
    await report_delivery(adapter, record.get("event"), "cancelled" if interrupted else "no_reply")
    if followup_event is not None:
        record.clear()
        record["event"] = followup_event


def note_delivery_turn(agent_result: Any) -> None:
    """Record the turn answering the message in flight; a streamed reply is already in the chat."""
    record = _turn.get()
    if record is None or not isinstance(agent_result, dict):
        return
    streamed = bool(agent_result.get("already_sent"))
    record.update(interrupted=bool(agent_result.get("interrupted")),
                  session_id=agent_result.get("session_id") or "",
                  turn_id=agent_result.get("turn_id") or "",
                  streamed=streamed, streamed_at=time.time() if streamed else None)


async def report_delivery(adapter: Any, event: Any, outcome: str) -> None:
    """Fire the hook; *outcome* is ``delivered``, ``failed``, ``cancelled`` or ``no_reply``."""
    record = _turn.get()
    if record is None:
        record = {}
    event = record.get("event") or event
    if event is None or event.internal or record.get("reported"):  # a failure after the report is not a second message
        return
    record["reported"] = True
    record = {**record, **record.get("turn", {})}
    if record.get("interrupted"):  # whatever went out was the interrupt notice, not the reply
        outcome = "cancelled"
    streamed = bool(record.get("streamed"))
    delivered_at = time.time()
    sent = record.get("sent_outcome")
    if sent == "delivered" or (sent and outcome == "no_reply"):
        outcome, delivered_at = sent, record["sent_at"]
    elif streamed:
        outcome, delivered_at = "delivered", record["streamed_at"]
    agent = (record.get("agent_holder") or [None])[0]
    if outcome == "cancelled" and not record.get("turn_id") and agent is not None:
        record.update(session_id=getattr(agent, "session_id", "") or "",
                      turn_id=getattr(agent, "_current_turn_id", "") or "")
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
