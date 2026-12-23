"""A message that arrives during a reply passes ``pre_gateway_dispatch`` exactly once, before it is
steered, redirected, queued or interrupts, and no log line previews its text."""

import logging
from unittest.mock import MagicMock

import pytest

from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import build_session_key
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source

SECRET = "sk-synthetic-000000000000"


def _screen(calls):
    async def _hook(name, **kwargs):
        if name != "pre_gateway_dispatch":
            return []
        event = kwargs["event"]
        calls.append(event.text)
        return [{"action": "rewrite", "text": event.text.replace(SECRET, "[removed]")}]

    return _hook


@pytest.fixture
def busy(monkeypatch):
    """A runner whose Telegram session is mid-reply, with the screening plugin installed."""
    calls = []
    monkeypatch.setattr("hermes_cli.plugins.ainvoke_hook", _screen(calls))
    runner, adapter = make_restart_runner()
    runner.session_store = MagicMock()
    source = make_restart_source()
    session_key = build_session_key(source)
    agent = MagicMock()
    agent.get_activity_summary.return_value = {}
    agent.steer.return_value = True
    agent.redirect.return_value = True
    agent._active_children = []
    runner._session_state(session_key).turn.agent = agent
    adapter._active_sessions[session_key] = MagicMock()
    event = MessageEvent(text=f"key {SECRET}", source=source, message_id="m2", message_type=MessageType.TEXT)
    return runner, adapter, agent, session_key, event, calls


def _queued_texts(runner, adapter, session_key):
    head = adapter._pending_messages.get(session_key)
    return ([head.text] if head else []) + [e.text for e in runner._session_state(session_key).conversation.queued_events]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["queue", "steer", "redirect", "interrupt"])
async def test_busy_message_is_screened_before_it_reaches_the_run(busy, mode, caplog):
    runner, adapter, agent, session_key, event, calls = busy
    runner._busy_input_mode = "interrupt" if mode == "redirect" else mode
    agent._supports_active_turn_redirect = mode == "redirect"
    caplog.set_level(logging.DEBUG)

    await adapter.handle_message(event)

    assert calls == [f"key {SECRET}"]
    received = {
        "steer": lambda: [c.args[0] for c in agent.steer.call_args_list],
        "redirect": lambda: [c.args[0] for c in agent.redirect.call_args_list],
    }.get(mode, lambda: _queued_texts(runner, adapter, session_key))()
    assert received and all("[removed]" in text for text in received)
    assert SECRET not in str(agent.mock_calls)
    assert SECRET not in str(_queued_texts(runner, adapter, session_key))
    assert SECRET not in caplog.text


@pytest.mark.asyncio
async def test_text_mode_queue_left_to_the_adapter_is_screened(busy):
    runner, adapter, _agent, _session_key, event, calls = busy
    runner._busy_text_mode = "queue"
    adapter._busy_text_mode = "queue"
    adapter._busy_text_debounce_seconds = 0

    await adapter.handle_message(event)

    assert len(calls) == 1
    assert SECRET not in event.text


@pytest.mark.asyncio
async def test_queued_message_is_not_screened_again_when_it_runs(busy):
    runner, adapter, _agent, session_key, event, calls = busy
    runner._busy_input_mode = "queue"
    await adapter.handle_message(event)

    admitted = await runner._hm_admit_event(adapter._pending_messages[session_key])

    assert admitted[0].text == "key [removed]"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_skip_during_a_reply_drops_the_message(busy, monkeypatch):
    runner, adapter, agent, session_key, event, _calls = busy
    async def _skip(name, **kwargs):
        return [{"action": "skip"}]

    monkeypatch.setattr("hermes_cli.plugins.ainvoke_hook", _skip)

    await adapter.handle_message(event)

    assert not _queued_texts(runner, adapter, session_key)
    agent.interrupt.assert_not_called()
    agent.steer.assert_not_called()


def test_delivering_a_steer_logs_no_message_text(caplog):
    from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results

    agent = MagicMock()
    agent._drain_pending_steer.return_value = f"key {SECRET}"
    caplog.set_level(logging.DEBUG)

    apply_pending_steer_to_tool_results(agent, [{"role": "tool", "content": "ok"}], 1)

    assert "Delivered /steer" in caplog.text
    assert SECRET not in caplog.text
