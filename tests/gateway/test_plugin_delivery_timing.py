"""``post_gateway_delivery``: when a message arrived and when its reply reached the chat.

Real ``GatewayRunner`` + real ``AIAgent`` against the loopback provider; only the chat transport
is a recording adapter.
"""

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
