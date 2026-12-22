"""What a plugin can observe about a turn: tool identity, model attempts, outage replies.

Real ``AIAgent`` against the loopback provider, with real plugin registration.
"""

import json

import pytest

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.fakes.fake_llm_provider import DropMidStream, Error, FakeLLMServer, Hang, Raw, Text, ToolCall, write_hermes_home
from tools.registry import registry


@pytest.fixture
def plugin(monkeypatch):
    manager = PluginManager()
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    return PluginContext(PluginManifest(name="turn-observer", source="user"), manager)


@pytest.fixture
def demo_tools():
    names = []

    def register(name, handler):
        names.append(name)
        schema = {"name": name, "description": "demo", "parameters": {"type": "object", "properties": {}}}
        registry.register(name=name, toolset="demo", schema=schema, handler=handler)

    yield register
    for name in names:
        registry.deregister(name)


def _run(tmp_path, monkeypatch, script, *, retries=1, on_agent=None, **agent_kwargs):
    from run_agent import AIAgent

    with FakeLLMServer(script) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url)
        config = home / "config.yaml"
        config.write_text(config.read_text().replace("api_max_retries: 1", f"api_max_retries: {retries}"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="fake-model", provider="custom", base_url=server.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, **agent_kwargs)
        if on_agent:
            on_agent(agent)
        return agent.run_conversation("synthetic question"), agent


def test_tool_handlers_receive_the_active_turn_and_narrow_handlers_still_run(
        tmp_path, monkeypatch, plugin, demo_tools):
    received, narrow_calls, turns = [], [], []
    demo_tools("demo_wide", lambda args, **kwargs: received.append(kwargs) or "{}")
    demo_tools("demo_narrow", lambda args: narrow_calls.append(args) or "{}")
    plugin.register_hook("pre_llm_call", lambda **kwargs: turns.append(kwargs["turn_id"]))

    result, agent = _run(
        tmp_path, monkeypatch, [ToolCall("demo_wide", parallel=[("demo_narrow", {})]), Text("done")],
        enabled_toolsets=["demo"], user_id="synthetic-user")

    assert result["final_response"] == "done"
    assert narrow_calls == [{}]
    [kwargs] = received
    assert turns and kwargs["turn_id"] == turns[0]
    assert kwargs["session_id"] == agent.session_id
    assert kwargs["user_id"] == "synthetic-user"


_MARKER = "synthetic-content-marker"


@pytest.mark.parametrize("first_failure, error_type, status", [
    (Error(500, _MARKER), "InternalServerError", 500),
    (Raw('{"id": "x", "choices": []}'), None, None),
    (DropMidStream(after_chars=0), None, None),
], ids=["http-error", "empty-response", "stream-drop"])
def test_every_model_attempt_is_reported_without_content(
        tmp_path, monkeypatch, plugin, first_failure, error_type, status):
    attempts, turns = [], []
    plugin.register_hook("on_model_attempt", lambda **kwargs: attempts.append(kwargs))
    plugin.register_hook("pre_llm_call", lambda **kwargs: turns.append(kwargs["turn_id"]))
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")

    result, agent = _run(tmp_path, monkeypatch, [first_failure, Text(_MARKER + " answer")],
                         user_id="synthetic-user", retries=3)

    assert result["final_response"] == f"{_MARKER} answer"
    failed, succeeded = attempts
    assert (failed["outcome"], succeeded["outcome"]) == ("error", "ok")
    assert (failed["attempt"], succeeded["attempt"]) == (1, 2)
    assert failed["api_request_id"] == succeeded["api_request_id"]
    assert failed["error_type"] and succeeded["error_type"] is None
    if error_type:
        assert (failed["error_type"], failed["status_code"]) == (error_type, status)
    for event in attempts:
        assert (event["provider"], event["model"]) == ("custom", "fake-model")
        assert (event["session_id"], event["turn_id"], event["user_id"]) == (
            agent.session_id, turns[0], "synthetic-user")
        assert event["latency_s"] >= 0 and event["ended_at"] >= event["started_at"]
    assert (succeeded["usage"]["input_tokens"], succeeded["usage"]["output_tokens"]) == (100, 20)
    assert succeeded["cost_usd"] is None and succeeded["cost_status"] == "unknown"
    assert _MARKER not in json.dumps(attempts) and "synthetic question" not in json.dumps(attempts)


def test_interrupted_attempt_and_iteration_summary_are_reported(tmp_path, monkeypatch, plugin, demo_tools):
    attempts = []
    plugin.register_hook("on_model_attempt", lambda **kwargs: attempts.append(kwargs))
    demo_tools("demo_wide", lambda args, **kwargs: "{}")

    _run(tmp_path, monkeypatch, [ToolCall("demo_wide"), Text("summary")],
         enabled_toolsets=["demo"], max_iterations=1)

    first, summary = attempts
    assert summary["api_request_id"].startswith("iteration-summary:")
    assert (summary["outcome"], summary["attempt"]) == ("ok", 1)
    assert summary["turn_id"] == first["turn_id"] != ""

    attempts.clear()
    agents = []
    plugin.register_hook("pre_api_request", lambda **kwargs: agents[0].interrupt("stop"))
    _run(tmp_path / "interrupted", monkeypatch, [Hang(5)], on_agent=agents.append)
    assert [event["outcome"] for event in attempts] == ["interrupted"]


_OUTAGE_NOTICE = "Coaching is unavailable right now."


def test_plugin_replaces_the_reply_when_the_primary_route_is_exhausted(tmp_path, monkeypatch, plugin):
    failures = []
    plugin.register_hook(
        "transform_provider_failure_reply", lambda **kwargs: failures.append(kwargs) or _OUTAGE_NOTICE)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)

    result, agent = _run(tmp_path, monkeypatch, [Error(503, _MARKER)] * 8, user_id="synthetic-user")

    assert result["failed"] and result["final_response"] == _OUTAGE_NOTICE
    [failure] = failures
    assert failure["reason"] == "overloaded"
    assert (failure["provider"], failure["model"], failure["user_id"]) == (
        "custom", "fake-model", "synthetic-user")
    assert failure["session_id"] == agent.session_id and failure["turn_id"]
    assert _MARKER not in json.dumps(failures)


@pytest.mark.parametrize("script", [
    [Text("fine")],
    [Error(400, "malformed request")] * 4,
], ids=["success", "rejected-request"])
def test_outage_reply_hook_stays_quiet_when_the_route_is_not_down(tmp_path, monkeypatch, plugin, script):
    plugin.register_hook("transform_provider_failure_reply", lambda **kwargs: _OUTAGE_NOTICE)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)

    result, _ = _run(tmp_path, monkeypatch, script)

    assert result["final_response"] != _OUTAGE_NOTICE
