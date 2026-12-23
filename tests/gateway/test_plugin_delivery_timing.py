"""``post_gateway_delivery``: when a message arrived and when its reply reached the chat.

Real ``GatewayRunner`` + real ``AIAgent`` against the loopback provider; only the chat transport
is a recording adapter.
"""

import asyncio
import threading
import time

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.waiting import async_wait_until


class _DirectMessages(BasePlatformAdapter):
    def __init__(self, *, refuses=False):
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.DISCORD)
        self.sent, self.refuses, self.SUPPORTS_MESSAGE_EDITING = [], refuses, True

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        if self.refuses:
            return SendResult(success=False, error="refused")
        self.sent.append(content)
        return SendResult(success=True, message_id=f"m{len(self.sent)}")

    async def edit_message(self, chat_id, message_id, content, **_):
        self.sent.append(content)
        return SendResult(success=True, message_id=message_id)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming, refuses, outcome", [
    (False, False, "delivered"), (True, False, "delivered"), (False, True, "failed"),
], ids=["final-send", "streamed", "refused"])
async def test_a_dm_turn_reports_receipt_and_delivery_times(tmp_path, monkeypatch, streaming, refuses, outcome):
    import gateway.run as gateway_run

    manager = PluginManager()
    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    plugin = PluginContext(PluginManifest(name="timing", source="user"), manager)
    deliveries, turns = [], []
    plugin.register_hook("post_gateway_delivery", lambda **kwargs: deliveries.append(kwargs))
    plugin.register_hook("pre_llm_call", lambda **kwargs: turns.append((kwargs["session_id"], kwargs["turn_id"])))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    with FakeLLMServer([Text("synthetic reply")]) as server:
        write_hermes_home(tmp_path, server.base_url)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake", "base_url": server.base_url, "provider": "custom",
            "api_mode": "chat_completions"})
        adapter = _DirectMessages(refuses=refuses)
        runner = GatewayRunner(config=GatewayConfig(
            platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="x")},
            streaming=StreamingConfig(enabled=streaming, transport="edit", edit_interval=0.01,
                                      buffer_threshold=1)))
        runner.adapters = {Platform.DISCORD: adapter}
        adapter.set_message_handler(runner._handle_message)
        source = SessionSource(platform=Platform.DISCORD, chat_id="dm-1", chat_type="dm", user_id="synthetic-user")
        before = time.time()
        await adapter.handle_message(MessageEvent(
            text="synthetic question", message_type=MessageType.TEXT, source=source, message_id="in-1"))
        await async_wait_until(lambda: deliveries, timeout=30)

    [delivery] = deliveries
    assert (delivery["outcome"], delivery["streamed"]) == (outcome, streaming)
    assert (delivery["platform"], delivery["chat_type"], delivery["user_id"], delivery["message_id"]) == (
        "discord", "dm", "synthetic-user", "in-1")
    assert (delivery["session_id"], delivery["turn_id"]) == turns[0]
    assert before <= delivery["received_at"] <= time.time()
    if outcome == "delivered":
        assert delivery["received_at"] <= delivery["delivered_at"] <= time.time()
    else:
        assert delivery["delivered_at"] is None
    assert "synthetic" not in str({k: v for k, v in delivery.items() if k != "user_id"})


def _register_hooks(monkeypatch):
    manager = PluginManager()
    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    plugin = PluginContext(PluginManifest(name="timing", source="user"), manager)
    deliveries = []
    plugin.register_hook("post_gateway_delivery", lambda **kwargs: deliveries.append(kwargs))
    return plugin, deliveries


def _dm_event(text, message_id):
    source = SessionSource(platform=Platform.DISCORD, chat_id="dm-1", chat_type="dm", user_id="synthetic-user")
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, message_id=message_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("busy_mode, refuses_first, first_outcome", [
    ("queue", False, "delivered"), ("queue", True, "failed"), ("interrupt", False, "cancelled"),
], ids=["queued", "queued-first-send-refused", "interrupting"])
async def test_a_follow_up_sent_mid_turn_gets_its_own_delivery_event(
        tmp_path, monkeypatch, busy_mode, refuses_first, first_outcome):
    import gateway.run as gateway_run

    class _RefusesFirstAnswer(_DirectMessages):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            if refuses_first and "first answer" in content:
                return SendResult(success=False, error="refused")
            return await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)

    plugin, deliveries = _register_hooks(monkeypatch)
    turns, started, release = [], threading.Event(), threading.Event()

    def hold_first_turn(**kwargs):
        turns.append(kwargs["turn_id"])
        if len(turns) == 1:
            started.set()
            release.wait(20)

    plugin.register_hook("pre_llm_call", hold_first_turn)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_INPUT_MODE", busy_mode)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    # An interrupted first turn never reaches the provider, so the follow-up takes its script entry.
    scripts = [Text("second answer")] if busy_mode == "interrupt" else [Text("first answer"), Text("second answer")]
    with FakeLLMServer(scripts) as server:
        write_hermes_home(tmp_path, server.base_url)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake", "base_url": server.base_url, "provider": "custom",
            "api_mode": "chat_completions"})
        adapter = _RefusesFirstAnswer()
        runner = GatewayRunner(config=GatewayConfig(
            platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="x")},
            streaming=StreamingConfig(enabled=False)))
        runner.adapters = {Platform.DISCORD: adapter}
        adapter.set_message_handler(runner._handle_message)
        adapter.set_busy_session_handler(runner._handle_active_session_busy_message)
        await adapter.handle_message(_dm_event("first question", "in-1"))
        await async_wait_until(started.is_set, timeout=30)
        # The gateway starts tracking a new agent on a poll, which a warm process can outrun; until
        # then a busy message has no agent to interrupt and the held turn could finish untouched.
        [session_key] = adapter._active_sessions
        await async_wait_until(lambda: runner._session_state(session_key).turn.agent
                               not in (None, gateway_run._AGENT_PENDING_SENTINEL), timeout=30)
        between = time.time()
        await adapter.handle_message(_dm_event("second question", "in-2"))
        release.set()
        await async_wait_until(lambda: len(deliveries) >= 2, timeout=30)
        await async_wait_until(lambda: not adapter._background_tasks, timeout=30)

    first, second = deliveries
    assert [(d["message_id"], d["outcome"]) for d in deliveries] == [("in-1", first_outcome), ("in-2", "delivered")]
    assert [first["turn_id"], second["turn_id"]] == turns
    assert first["received_at"] <= between <= second["received_at"]


@pytest.mark.asyncio
async def test_a_cancelled_reply_is_reported_as_cancelled(monkeypatch):
    _, deliveries = _register_hooks(monkeypatch)
    adapter = _DirectMessages()
    started = asyncio.Event()

    async def never_answers(event):
        started.set()
        await asyncio.Event().wait()

    adapter.set_message_handler(never_answers)
    event = _dm_event("synthetic question", "in-1")
    await adapter.handle_message(event)
    await started.wait()
    await adapter.cancel_session_processing(next(iter(adapter._session_tasks)))

    [delivery] = deliveries
    assert (delivery["message_id"], delivery["outcome"], delivery["delivered_at"]) == ("in-1", "cancelled", None)


@pytest.mark.asyncio
async def test_a_reply_whose_text_failed_is_not_delivered_by_its_attachment(tmp_path, monkeypatch):
    _, deliveries = _register_hooks(monkeypatch)
    attachment = tmp_path / "plan.pdf"
    attachment.write_bytes(b"synthetic")
    uploads = []

    class _TextRefused(_DirectMessages):
        async def send_document(self, chat_id, file_path, **_):
            uploads.append(file_path)
            return SendResult(success=True, message_id="file-1")

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    adapter = _TextRefused(refuses=True)

    async def answer(event):
        return f"synthetic reply\nMEDIA:{attachment}"

    adapter.set_message_handler(answer)
    await adapter.handle_message(_dm_event("synthetic question", "in-1"))
    await async_wait_until(lambda: deliveries, timeout=30)

    assert uploads and deliveries[0]["outcome"] == "failed"
