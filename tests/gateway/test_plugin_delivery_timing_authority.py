"""``post_gateway_delivery`` on the production path: a runner with a session authority.

Messages arriving mid-reply go through the authority's FIFO and are delivered by
``dispatch_shared_busy``, not by the adapter task that carried the first message.
"""

import asyncio
import threading

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.gateway.test_plugin_delivery_timing import _DirectMessages
from tests.waiting import async_wait_until


class _Chat(_DirectMessages):
    """Refuses to send any reply containing ``refused``."""

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        if "refused" in content:
            return SendResult(success=False, error="refused")
        return await super().send(chat_id, content, reply_to, metadata)


async def _two_messages(tmp_path, monkeypatch, *, mode, replies, expected, then=None):
    """Send a second message while the first turn is held at its model call; the delivery events."""
    import gateway.run as gateway_run

    manager = PluginManager()
    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    plugin = PluginContext(PluginManifest(name="timing", source="user"), manager)
    deliveries, turns, screened = [], [], []
    running, release = threading.Event(), threading.Event()

    def hold_first_turn(**kwargs):
        turns.append(kwargs["turn_id"])
        if len(turns) == 1:
            running.set()
            release.wait(30)

    plugin.register_hook("pre_llm_call", hold_first_turn)
    plugin.register_hook("post_gateway_delivery", lambda **kwargs: deliveries.append(kwargs))
    plugin.register_hook("pre_gateway_dispatch", lambda **kwargs: screened.append(kwargs["event"].text))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    with FakeLLMServer([Text(reply) for reply in replies]) as server:
        write_hermes_home(tmp_path, server.base_url)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake", "base_url": server.base_url, "provider": "custom",
            "api_mode": "chat_completions"})
        adapter = _Chat()
        runner = GatewayRunner(config=GatewayConfig(
            sessions_dir=tmp_path / "sessions",
            platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="x")},
            streaming=StreamingConfig(enabled=False)))
        adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}
        monkeypatch.setattr(runner, "_effective_busy_input_mode", lambda *_: mode)
        await initialize_session_authority(runner, profile_id="default", instance_id="test")
        runner._wire_adapter_handlers(adapter)
        source = SessionSource(platform=Platform.DISCORD, chat_id="dm-1", chat_type="dm", user_id="synthetic-user")

        def message(text, message_id):
            return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, message_id=message_id)

        try:
            await adapter.handle_message(message("first question", "in-1"))
            await async_wait_until(running.is_set, timeout=30)
            # The agent is tracked on a poll; until then a busy message has nothing to interrupt.
            [session_key] = adapter._active_sessions
            await async_wait_until(lambda: runner._session_state(session_key).turn.agent
                                   not in (None, gateway_run._AGENT_PENDING_SENTINEL), timeout=30)
            await adapter.handle_message(message("second question", "in-2"))
            if then:
                await then(adapter, message)
        finally:
            release.set()
        await async_wait_until(lambda: len(deliveries) >= expected, timeout=30)
        # every sender has finished, so a second report for either message would be in
        await async_wait_until(lambda: not adapter._background_tasks, timeout=30)
    return {d["message_id"]: d for d in deliveries}, deliveries, turns, screened


@pytest.mark.asyncio
async def test_a_mid_turn_message_that_gets_its_own_turn_reports_its_own_delivery(tmp_path, monkeypatch):
    by_id, deliveries, turns, screened = await _two_messages(
        tmp_path, monkeypatch, mode="queue", replies=["answer one", "answer two"], expected=2)

    assert len(deliveries) == 2
    assert [(by_id[m]["turn_id"], by_id[m]["outcome"]) for m in ("in-1", "in-2")] == [
        (turns[0], "delivered"), (turns[1], "delivered")]
    assert by_id["in-1"]["received_at"] < by_id["in-2"]["received_at"] <= by_id["in-2"]["delivered_at"]
    assert screened == ["first question", "second question"]


@pytest.mark.asyncio
async def test_a_late_steer_adds_no_event_and_leaves_the_first_turn_its_own(tmp_path, monkeypatch):
    # The held turn makes no tool call, so the steer is left over and answered by a further turn.
    # A steer is not a message of its own (as without an authority): only the first one is reported.
    _by_id, deliveries, turns, screened = await _two_messages(
        tmp_path, monkeypatch, mode="steer", replies=["answer one", "answer two"], expected=1)

    assert [(d["message_id"], d["turn_id"], d["outcome"]) for d in deliveries] == [
        ("in-1", turns[0], "delivered")]
    assert len(turns) == 2
    assert screened == ["first question", "second question"]  # a steered message is screened too


@pytest.mark.asyncio
async def test_a_refused_follow_up_reply_is_reported_failed(tmp_path, monkeypatch):
    by_id, _deliveries, turns, _screened = await _two_messages(
        tmp_path, monkeypatch, mode="queue", replies=["answer one", "refused answer"], expected=2)

    assert (by_id["in-1"]["outcome"], by_id["in-2"]["outcome"]) == ("delivered", "failed")
    assert (by_id["in-2"]["turn_id"], by_id["in-2"]["delivered_at"]) == (turns[1], None)


@pytest.mark.asyncio
async def test_an_interrupted_turn_is_reported_cancelled(tmp_path, monkeypatch):
    by_id, deliveries, turns, _screened = await _two_messages(
        tmp_path, monkeypatch, mode="interrupt", replies=["answer one", "answer two"], expected=2)

    assert len(deliveries) == 2
    assert [(by_id[m]["turn_id"], by_id[m]["outcome"]) for m in ("in-1", "in-2")] == [
        (turns[0], "cancelled"), (turns[-1], "delivered")]


@pytest.mark.asyncio
async def test_a_stop_reports_the_running_and_the_queued_message_cancelled(tmp_path, monkeypatch):
    async def stop(adapter, message):
        await adapter.handle_message(message("/stop", "in-3"))

    by_id, deliveries, _turns, _screened = await _two_messages(
        tmp_path, monkeypatch, mode="queue", replies=["answer one", "answer two"], expected=2, then=stop)

    assert [(d["message_id"], d["outcome"]) for d in sorted(deliveries, key=lambda d: d["message_id"])] == [
        ("in-1", "cancelled"), ("in-2", "cancelled")]
    assert by_id["in-2"]["turn_id"] == ""  # it never ran


@pytest.mark.asyncio
async def test_cancelled_reply_tasks_report_both_messages_cancelled(tmp_path, monkeypatch):
    async def shut_down(adapter, message):
        await adapter.cancel_background_tasks()

    _by_id, deliveries, _turns, _screened = await _two_messages(
        tmp_path, monkeypatch, mode="queue", replies=["answer one", "answer two"], expected=2,
        then=shut_down)

    assert sorted((d["message_id"], d["outcome"]) for d in deliveries) == [
        ("in-1", "cancelled"), ("in-2", "cancelled")]
