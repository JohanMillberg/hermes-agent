"""``auxiliary.background_review.fallback_to_main: false`` keeps an unavailable Claude route
from substituting the parent/primary model for automatic memory/skill maintenance.

With the opt-out false, a route that cannot resolve or a review run that fails is deferred (no
fork on the parent model) and surfaced through the existing warning rails; absent or explicit
true keeps the historical fallback behavior.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import background_review as bg


class _FakeParent:
    def __init__(self, provider="opencode-go", model="kimi-k3.1-pro"):
        self.provider = provider
        self.model = model
        self.platform = "discord"
        self.session_id = "s-review"
        self.request_overrides = {}
        self.max_tokens = None
        self.acp_command = None
        self.acp_args = []
        self._credential_pool = None
        self.client = SimpleNamespace()
        self.emitted: list[str] = []
        self.failures: list[tuple[str, str]] = []
        self._session_messages: list[dict] = []
        self.run_conversation = MagicMock()
        self._emit_warning = self.emitted.append
        self._emit_auxiliary_failure = lambda task, exc: self.failures.append((task, str(exc)))
        self._safe_print = lambda *_a, **_k: None
        self.background_review_callback = None

    def _current_main_runtime(self):
        return {
            "api_key": "main-key",
            "base_url": "https://main.example/v1",
            "api_mode": "chat_completions",
        }


def _claude_task_cfg(fallback_to_main=None):
    task = {"provider": "opencode-go", "model": "claude-haiku-5-5"}
    if fallback_to_main is not None:
        task["fallback_to_main"] = fallback_to_main
    return task


def _config(task: dict) -> dict:
    return {"auxiliary": {"background_review": task}}


def _routed_runtime():
    return {
        "provider": "opencode-go",
        "model": "claude-haiku-5-5",
        "api_key": "claude-key",
        "base_url": "https://opencode.example/v1",
        "api_mode": "chat_completions",
        "credential_pool": None,
        "request_overrides": {},
        "max_tokens": None,
        "command": None,
        "args": [],
        "routed": True,
    }


def _fake_fork(result: dict):
    return SimpleNamespace(
        model="claude-haiku-5-5",
        provider="opencode-go",
        _memory_enabled=True,
        _user_profile_enabled=False,
        _session_messages=[],
        release_clients=MagicMock(),
        run_conversation=MagicMock(return_value=result),
    )


def _run_thread(parent, task_cfg, fork_result):
    fork = _fake_fork(fork_result)
    run = bg._BackgroundReviewRun()
    with (
        patch.object(bg, "build_cache_parity_fork", return_value=(fork, _routed_runtime(), True)),
        patch.object(bg, "_plugin_skips_skill_review", return_value=False),
        patch.object(bg, "_review_tool_whitelist", return_value=(set(), set())),
        patch("hermes_cli.plugins.set_thread_tool_whitelist"),
        patch("hermes_cli.plugins.clear_thread_tool_whitelist"),
        patch.object(bg, "_set_thread_approval_callback"),
    ):
        bg._run_review_in_thread(
            parent,
            [{"role": "user", "content": "hi"}],
            "review please",
            task_cfg,
            run,
            review_memory=True,
        )
    return fork, run


@pytest.mark.parametrize("fallback_to_main", [None, True])
def test_route_resolution_failure_keeps_parent_fallback_by_default(fallback_to_main):
    parent = _FakeParent()
    config = _config(_claude_task_cfg(fallback_to_main))
    with (
        patch("hermes_cli.config.load_config_readonly", return_value=config),
        patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=RuntimeError("missing OPENCODE_GO_API_KEY"),
        ),
    ):
        rt = bg._resolve_review_runtime(parent)
    assert rt["routed"] is False
    assert (rt["provider"], rt["model"]) == (parent.provider, parent.model)
    assert any("falling back" in message for message in parent.emitted)


def test_route_resolution_failure_honors_fallback_to_main_false(caplog):
    parent = _FakeParent()
    config = _config(_claude_task_cfg(False))
    with (
        patch("hermes_cli.config.load_config_readonly", return_value=config),
        patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=RuntimeError("missing OPENCODE_GO_API_KEY"),
        ),
    ):
        with caplog.at_level(logging.WARNING, logger=bg.logger.name):
            with pytest.raises(bg.ReviewRouteUnavailable, match="missing OPENCODE_GO_API_KEY"):
                bg._resolve_review_runtime(parent)

    assert "opencode-go" in caplog.text and "claude-haiku-5-5" in caplog.text
    assert "deferred" in caplog.text
    assert len(parent.emitted) == 1
    assert "opencode-go" in parent.emitted[0] and "claude-haiku-5-5" in parent.emitted[0]
    assert "not falling back" in parent.emitted[0]


def test_unknown_review_provider_fails_closed_when_opted_out(caplog):
    parent = _FakeParent()
    config = _config(
        {"provider": "no-such-provider", "model": "claude-haiku-5-5", "fallback_to_main": False}
    )
    with patch("hermes_cli.config.load_config_readonly", return_value=config):
        with caplog.at_level(logging.WARNING, logger=bg.logger.name):
            with pytest.raises(bg.ReviewRouteUnavailable):
                bg._resolve_review_runtime(parent)

    assert "no-such-provider" in caplog.text
    assert "deferred" in caplog.text
    assert parent.emitted and "no-such-provider" in parent.emitted[0]


def test_working_routed_route_is_not_blocked_by_opt_out():
    parent = _FakeParent()
    config = _config(_claude_task_cfg(False))
    with (
        patch("hermes_cli.config.load_config_readonly", return_value=config),
        patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={
                "provider": "opencode-go",
                "api_key": "claude-key",
                "base_url": "https://opencode.example/v1",
                "api_mode": "chat_completions",
            },
        ),
    ):
        rt = bg._resolve_review_runtime(parent)
    assert rt["routed"] is True
    assert (rt["provider"], rt["model"]) == ("opencode-go", "claude-haiku-5-5")


def test_unresolvable_route_defers_without_parent_fork_when_opted_out():
    parent = _FakeParent()
    run = bg._BackgroundReviewRun()
    with (
        patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=RuntimeError("missing OPENCODE_GO_API_KEY"),
        ),
        patch("run_agent.AIAgent") as mock_aiagent,
        patch.object(bg, "_set_thread_approval_callback"),
    ):
        bg._run_review_in_thread(
            parent,
            [{"role": "user", "content": "hi"}],
            "review please",
            _claude_task_cfg(False),
            run,
            review_memory=True,
        )

    mock_aiagent.assert_not_called()
    parent.run_conversation.assert_not_called()
    assert parent.emitted and "missing OPENCODE_GO_API_KEY" in parent.emitted[0]
    assert run.request_done.is_set()


def test_api_failure_warns_and_defers_without_parent_model_call(caplog):
    parent = _FakeParent()
    with caplog.at_level(logging.WARNING, logger=bg.logger.name):
        fork, run = _run_thread(
            parent,
            _claude_task_cfg(False),
            {"completed": False, "failed": True, "interrupted": False, "error": "claude upstream 503"},
        )

    assert fork.run_conversation.call_count == 1
    parent.run_conversation.assert_not_called()
    assert parent.failures and "claude upstream 503" in parent.failures[0][1]
    assert "claude upstream 503" in caplog.text
    assert run.request_done.is_set()


@pytest.mark.parametrize("fallback_to_main", [None, True])
def test_api_failure_keeps_default_behavior_without_opt_out(fallback_to_main):
    parent = _FakeParent()
    fork, run = _run_thread(
        parent,
        _claude_task_cfg(fallback_to_main),
        {"completed": False, "failed": True, "interrupted": False, "error": "claude upstream 503"},
    )

    assert fork.run_conversation.call_count == 1
    parent.run_conversation.assert_not_called()
    assert parent.failures == []
    assert run.request_done.is_set()
