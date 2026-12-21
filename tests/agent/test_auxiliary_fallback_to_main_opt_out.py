"""``auxiliary.<task>.fallback_to_main: false`` keeps a routed auxiliary task off the main model.

Covers the transport-level capacity/timeout/payment fallback, the main/provider fallback chain,
the discovery chain and compression's main-model summary retry. Absent or explicit true keeps
today's fallback ladders.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import openai
import pytest
import httpx

from agent.auxiliary_client import call_llm
from agent.context_compressor import ContextCompressor

_REQ = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
_MESSAGES = [{"role": "user", "content": "hi"}]


def _sdk_status(status: int, message: str) -> Exception:
    body = {"message": message}
    cls = {429: openai.RateLimitError, 402: openai.PermissionDeniedError}.get(
        status, openai.InternalServerError if status >= 500 else openai.APIStatusError
    )
    return cls(f"Error code: {status} - {{'error': {body!r}}}", response=httpx.Response(status, request=_REQ), body=body)


def _run_explicit_call(fallback_to_main, *, primary_error=None):
    primary = MagicMock(base_url="https://openrouter.ai/api/v1", api_key="sk-primary")
    primary.chat.completions.create = MagicMock(side_effect=primary_error or _sdk_status(503, "down"))
    main_client = MagicMock(base_url="https://main.example/v1", api_key="sk-main")
    main_client.chat.completions.create = MagicMock(return_value=MagicMock(
        choices=[MagicMock(message=MagicMock(content="main summary"))]
    ))
    task_config = {"provider": "openrouter", "model": "aux-model"}
    if fallback_to_main is not None:
        task_config["fallback_to_main"] = fallback_to_main
    with (
        patch("agent.auxiliary_client._get_auxiliary_task_config", return_value=task_config),
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("openrouter", "aux-model", None, None, None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(primary, "aux-model")),
        patch("agent.auxiliary_client._transient_retry_count", return_value=0),
        patch("agent.auxiliary_client._recoverable_pool_provider", return_value=None),
        patch("agent.auxiliary_client._mark_provider_unhealthy"),
        patch("agent.auxiliary_client._try_configured_fallback_chain", return_value=(None, None, "")),
        patch("agent.auxiliary_client._read_main_provider", return_value="opencode-go"),
        patch("agent.auxiliary_client._read_main_model", return_value="kimi-k3.1-pro"),
        patch("agent.auxiliary_client._is_provider_unhealthy", return_value=False),
        patch("agent.auxiliary_client.resolve_provider_client", return_value=(main_client, "kimi-k3.1-pro")),
    ):
        try:
            result = call_llm(task="title_generation", messages=_MESSAGES)
        except Exception as exc:  # the outcome under test
            result = exc
    return result, primary, main_client


def test_explicit_route_fallback_to_main_absent_keeps_main_fallback():
    result, _primary, main_client = _run_explicit_call(None)
    assert result.choices[0].message.content == "main summary"
    assert main_client.chat.completions.create.call_count == 1


def test_explicit_route_fallback_to_main_explicit_true_keeps_main_fallback():
    result, _primary, main_client = _run_explicit_call(True)
    assert result.choices[0].message.content == "main summary"
    assert main_client.chat.completions.create.call_count == 1


class _PaymentError(Exception):
    status_code = 402


@pytest.mark.parametrize("error", [
    pytest.param(_sdk_status(503, "service unavailable"), id="capacity"),
    pytest.param(TimeoutError("request timed out"), id="timeout"),
    pytest.param(_PaymentError("Payment Required: insufficient credits"), id="payment"),
])
def test_explicit_route_fallback_never_calls_main_model_when_opted_out(error):
    result, primary, main_client = _run_explicit_call(False, primary_error=error)
    assert isinstance(result, Exception)
    assert main_client.chat.completions.create.call_count == 0
    assert primary.chat.completions.create.call_count == 1


@pytest.mark.parametrize("value, expected", [
    (None, True),
    ("", True),
    ("   ", True),
    ("maybe", True),
    (True, True),
    ("true", True),
    ("yes", True),
    ("on", True),
    (1, True),
    (False, False),
    ("false", False),
    ("no", False),
    ("off", False),
    ("0", False),
    (0, False),
])
def test_main_fallback_allowed_parses_recognized_tokens_and_stays_permissive_on_malformed(value, expected):
    from agent.auxiliary_task_config import main_fallback_allowed

    assert main_fallback_allowed("title_generation", {"fallback_to_main": value}) is expected


def test_main_fallback_chain_honors_opt_out():
    from agent import auxiliary_client as aux

    chain_config = {
        "auxiliary": {"title_generation": {"fallback_to_main": False}},
        "fallback_providers": [{"provider": "openrouter", "model": "vendor/fallback"}],
    }
    fallback_client = MagicMock(name="fallback")
    with (
        patch("hermes_cli.config.load_config_readonly", return_value=chain_config),
        patch.object(aux, "_get_auxiliary_task_config", return_value={"fallback_to_main": False}),
        patch.object(aux, "_resolve_fallback_entry", return_value=(fallback_client, "vendor/fallback")) as resolve_entry,
    ):
        assert aux._try_main_fallback_chain("title_generation", "auto", reason="main provider unavailable") == (None, None, "")
        resolve_entry.assert_not_called()


def test_main_fallback_chain_without_opt_out_keeps_main_fallback():
    from agent import auxiliary_client as aux

    chain_config = {"fallback_providers": [{"provider": "openrouter", "model": "vendor/fallback"}]}
    fallback_client = MagicMock(name="fallback")
    with (
        patch("hermes_cli.config.load_config_readonly", return_value=chain_config),
        patch.object(aux, "_get_auxiliary_task_config", return_value={}),
        patch.object(aux, "_resolve_fallback_entry", return_value=(fallback_client, "vendor/fallback")),
    ):
        client, model, label = aux._try_main_fallback_chain("title_generation", "auto", reason="main provider unavailable")
    assert (client, model, label) == (fallback_client, "vendor/fallback", "openrouter")


def test_discovery_fallback_chain_honors_opt_out():
    from agent import auxiliary_client as aux

    with (
        patch.object(aux, "_get_auxiliary_task_config", return_value={"fallback_to_main": False}),
        patch.object(aux, "_get_provider_chain") as provider_chain,
    ):
        assert aux._try_payment_fallback("openrouter", task="title_generation",
                                         main_runtime={"provider": "auto"}) == (None, None, "")
        provider_chain.assert_not_called()


def test_quarantine_fallback_honors_opt_out_for_explicit_route():
    from agent import auxiliary_client as aux

    route = aux._LadderRoute(None, "title_generation", "", False, "", "openrouter", None, None, None, None, None,
                             {"provider": "auto"}, None, None)
    with (
        patch.object(aux, "_get_auxiliary_task_config", return_value={"fallback_to_main": False}),
        patch.object(aux, "_try_configured_fallback_chain", return_value=(None, None, "")),
        patch.object(aux, "_get_provider_chain") as provider_chain,
    ):
        assert aux._next_fallback_after_quarantine(
            "title_generation", "openrouter", False, route, None, None
        ) == (None, None, "")
        provider_chain.assert_not_called()


def test_auto_route_skips_main_chain_and_discovery_when_opted_out():
    from agent import auxiliary_client as aux

    chain_config = {"fallback_providers": [{"provider": "openrouter", "model": "vendor/fallback"}]}
    with (
        patch("hermes_cli.config.load_config_readonly", return_value=chain_config),
        patch.object(aux, "_get_auxiliary_task_config", return_value={"fallback_to_main": False}),
        patch.object(aux, "_try_main_provider_route", return_value=None),
        patch.object(aux, "_try_configured_fallback_chain", return_value=(None, None, "")),
        patch.object(aux, "_resolve_fallback_entry") as resolve_entry,
        patch.object(aux, "_try_discovery_chain") as discovery,
        patch.object(aux, "_read_main_provider", return_value="auto"),
        patch.object(aux, "_read_main_model", return_value=""),
    ):
        assert aux._resolve_auto_route(main_runtime={"provider": "auto"}, task="title_generation") == (None, None, "")
        resolve_entry.assert_not_called()
        discovery.assert_not_called()


def test_unavailable_explicit_provider_does_not_rescue_through_auto_when_opted_out():
    from agent.auxiliary_client import AuxiliaryClientUnavailable

    with (
        patch("agent.auxiliary_client._get_auxiliary_task_config", return_value={"fallback_to_main": False}),
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("openrouter", "aux-model", None, None, None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(None, None)) as get_client,
    ):
        with pytest.raises(AuxiliaryClientUnavailable):
            call_llm(task="title_generation", messages=_MESSAGES)
    assert [call.args[0] for call in get_client.call_args_list] == ["openrouter"]


def test_unavailable_explicit_vision_provider_does_not_fall_back_to_auto_when_opted_out():
    from agent.auxiliary_client import AuxiliaryClientUnavailable

    with (
        patch("agent.auxiliary_client._get_auxiliary_task_config", return_value={"fallback_to_main": False}),
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("openrouter", "aux-vision", None, None, None)),
        patch("agent.auxiliary_client.resolve_vision_provider_client", return_value=(None, None, None)) as resolve_vision,
    ):
        with pytest.raises(AuxiliaryClientUnavailable):
            call_llm(task="vision", messages=_MESSAGES)
    assert [call.kwargs.get("provider") for call in resolve_vision.call_args_list] == ["openrouter"]


def _compressor(**overrides):
    params = dict(
        model="main-model", provider="main-provider", base_url="https://main.example/v1",
        api_key="sk-main", quiet_mode=True, config_context_length=100_000,
        summary_model_override="claude-haiku-5-5",
    )
    params.update(overrides)
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        return ContextCompressor(**params)


def _model_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")]
    )


def _summary_messages():
    return [
        {"role": "user", "content": "do something"},
        {"role": "assistant", "content": "ok"},
    ]


def _compression_block(fallback_to_main):
    block = {"provider": "opencode-go", "model": "claude-haiku-5-5"}
    if fallback_to_main is not None:
        block["fallback_to_main"] = fallback_to_main
    return block


def test_compression_opt_out_skips_main_model_retry_and_keeps_route():
    compressor = _compressor()
    failure = Exception("Error code: 500 - claude upstream down")
    with (
        patch("agent.auxiliary_task_config._get_auxiliary_task_config",
              return_value=_compression_block(False)),
        patch("agent.context_compressor.call_llm", side_effect=[failure, _model_response("claude summary")]) as mock_call,
    ):
        assert compressor._generate_summary(_summary_messages()) is None
        failure_error = compressor._last_summary_error
        retried = compressor._generate_summary(_summary_messages(), bypass_cooldown=True)

    assert retried is not None and "claude summary" in retried
    assert [c.kwargs.get("model") for c in mock_call.call_args_list] == ["claude-haiku-5-5", "claude-haiku-5-5"]
    assert compressor.summary_model == "claude-haiku-5-5"
    assert getattr(compressor, "_summary_model_fallen_back", False) is False
    assert "claude upstream down" in (failure_error or "")


def test_compression_opt_out_applies_to_auto_resolved_summary_model():
    compressor = _compressor(summary_model_override="")

    def failing_call(**kwargs):
        kwargs["route_info"].update(provider="opencode-go", model="claude-haiku-5-5")
        raise Exception("Error code: 500 - claude upstream down")

    with (
        patch("agent.auxiliary_task_config._get_auxiliary_task_config",
              return_value=_compression_block(False)),
        patch("agent.context_compressor.call_llm", side_effect=failing_call) as mock_call,
    ):
        assert compressor._generate_summary(_summary_messages()) is None

    assert mock_call.call_count == 1
    assert compressor.summary_model == ""
    assert getattr(compressor, "_summary_model_fallen_back", False) is False
    assert "claude upstream down" in (compressor._last_summary_error or "")


def test_compression_opt_out_with_abort_preserves_history_and_surfaces_failure():
    compressor = _compressor(abort_on_summary_failure=True, protect_first_n=1, protect_last_n=1)
    msgs = [{"role": "system", "content": "sys"}] + [
        {"role": "user" if idx % 2 else "assistant", "content": f"msg {idx}"} for idx in range(1, 8)
    ]
    failure = Exception("Error code: 500 - claude upstream down")
    with (
        patch("agent.auxiliary_task_config._get_auxiliary_task_config",
              return_value=_compression_block(False)),
        patch("agent.context_compressor.call_llm", side_effect=failure) as mock_call,
    ):
        result = compressor.compress([dict(m) for m in msgs], current_tokens=999_999, force=True)

    assert result == msgs
    assert mock_call.call_count == 1
    assert compressor._last_compress_aborted is True
    assert compressor._last_summary_fallback_used is False
    assert compressor._last_summary_dropped_count == 0
    assert "claude upstream down" in (compressor._last_summary_error or "")
    assert compressor.summary_model == "claude-haiku-5-5"
    assert getattr(compressor, "_summary_model_fallen_back", False) is False


def test_compression_fallback_to_main_true_still_retries_primary_summary():
    compressor = _compressor()
    failure = Exception("Error code: 500 - claude upstream down")
    with (
        patch("agent.auxiliary_task_config._get_auxiliary_task_config",
              return_value=_compression_block(True)),
        patch("agent.context_compressor.call_llm", side_effect=[failure, _model_response("main summary")]) as mock_call,
    ):
        summary = compressor._generate_summary(_summary_messages())

    assert summary is not None and "main summary" in summary
    assert mock_call.call_count == 2
    assert mock_call.call_args_list[1].kwargs.get("model") == "main-model"


def test_parse_bool_is_imported_at_module_level():
    from agent import auxiliary_task_config as atc
    from utils.booleans import parse_bool

    assert atc.parse_bool is parse_bool


def test_resolve_fallback_chain_entry_reads_chain_through_the_callers_reader():
    from agent.auxiliary_task_config import _resolve_fallback_chain_entry

    tasks = []

    def reader(task):
        tasks.append(task)
        return {"fallback_chain": [{"provider": "openrouter", "model": "vendor/fallback"}]}

    entry = _resolve_fallback_chain_entry("title_generation", "fallback_chain[0](openrouter)", reader)

    assert entry == {"provider": "openrouter", "model": "vendor/fallback"}
    assert tasks == ["title_generation"]
    assert _resolve_fallback_chain_entry("title_generation", "fallback_chain[1](openrouter)", reader) is None
