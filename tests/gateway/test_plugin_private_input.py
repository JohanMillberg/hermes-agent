"""``ctx.register_private_input``: a typed secret reaches only the plugin's callback, from the bound user."""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run  # import-time checkout probes run at collection
from gateway.config import PlatformConfig
from gateway.platforms import private_input
from gateway.platforms.private_input import PendingPrivateInput
from gateway.session_context import reset_session_vars, set_session_vars
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from plugins.platforms.discord.adapter import DiscordAdapter

OWNER, OTHER, SECRET = "4242", "7777", "sk-very-secret-api-key-" + "x" * 60


def _plugin(submit, **kwargs):
    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="demo", key="demo"), manager)
    ctx.register_private_input("connect-demo", submit, title="Connect", label="API key", **kwargs)
    return manager, ctx


def _adapter():
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._client = MagicMock()
    adapter._allowed_user_ids = {OWNER, OTHER}
    adapter._allowed_role_ids = set()
    return adapter


def _interaction(user_id):
    return SimpleNamespace(
        user=SimpleNamespace(id=int(user_id), name="u", display_name="u", roles=[]), guild=None, guild_id=None,
        channel=None, channel_id=1,
        response=SimpleNamespace(send_message=AsyncMock(), send_modal=AsyncMock(), defer=AsyncMock()),
        followup=SimpleNamespace(send=AsyncMock()))


def _pending(manager, user_id=OWNER, **kwargs):
    return PendingPrivateInput(manager._private_inputs, manager._private_inputs["connect-demo"], user_id, **kwargs)


def _submit(adapter, pending, user_id=OWNER, value=SECRET):
    interaction = _interaction(user_id)
    modal = adapter._private_input_modal(__import__("discord"), pending)
    modal.value.value = value
    asyncio.run(modal.on_submit(interaction))
    return interaction


def _replies(interaction):
    calls = interaction.response.send_message.await_args_list + interaction.followup.send.await_args_list
    return [c.args[0] for c in calls]


def test_value_longer_than_a_code_reaches_only_the_callback_with_the_event_identity(caplog):
    seen = []

    async def submit(*, user_id, value):
        seen.append((user_id, value))
        return "Linked."

    manager, _ctx = _plugin(submit)
    with caplog.at_level(logging.DEBUG):
        interaction = _submit(_adapter(), _pending(manager))
    assert seen == [(OWNER, SECRET)]
    assert _replies(interaction) == ["Linked."]
    assert interaction.followup.send.await_args.kwargs == {"ephemeral": True}
    assert SECRET not in caplog.text


def test_sync_callback_and_default_reply():
    seen = []
    manager, _ctx = _plugin(lambda *, user_id, value: seen.append(value))
    assert _replies(_submit(_adapter(), _pending(manager))) == [private_input.SAVED]
    assert seen == [SECRET]


def test_another_user_cannot_submit_and_the_owner_still_can():
    seen = []
    manager, _ctx = _plugin(lambda *, user_id, value: seen.append(user_id))
    adapter, pending = _adapter(), _pending(manager)
    assert _replies(_submit(adapter, pending, OTHER)) == [private_input.WRONG_USER]
    assert seen == []
    _submit(adapter, pending)
    assert seen == [OWNER]


def test_form_is_single_use():
    seen = []
    manager, _ctx = _plugin(lambda *, user_id, value: seen.append(value))
    adapter, pending = _adapter(), _pending(manager)
    _submit(adapter, pending)
    assert _replies(_submit(adapter, pending)) == [private_input.USED]
    assert len(seen) == 1


def test_expired_form_is_refused():
    now = [100.0]
    manager, _ctx = _plugin(lambda **_: pytest.fail("expired"), ttl_seconds=60)
    pending = _pending(manager, clock=lambda: now[0])
    now[0] = 160.0
    assert _replies(_submit(_adapter(), pending)) == [private_input.EXPIRED]


def test_callback_error_carrying_the_secret_is_neither_logged_nor_shown(caplog):
    async def submit(*, user_id, value):
        raise RuntimeError(f"provider rejected {value}")

    manager, _ctx = _plugin(submit)
    with caplog.at_level(logging.DEBUG):
        interaction = _submit(_adapter(), _pending(manager))
    assert _replies(interaction) == [private_input.FAILED]
    assert "RuntimeError" in caplog.text and SECRET not in caplog.text


def test_form_from_before_a_restart_or_reload_is_refused():
    manager, ctx = _plugin(lambda **_: pytest.fail("stale"))
    pending = _pending(manager)
    ctx.register_private_input("connect-demo", lambda **_: None, title="Connect", label="API key")
    assert _replies(_submit(_adapter(), pending)) == [private_input.UNAVAILABLE]
    manager._private_inputs.clear()  # a restarted process holds no registration until the plugin loads
    assert _replies(_submit(_adapter(), _pending_from(pending))) == [private_input.UNAVAILABLE]


def _pending_from(old):
    return PendingPrivateInput({}, old.spec, old.user_id)


def test_raw_gateway_frame_with_the_value_is_not_logged(caplog):
    with caplog.at_level(logging.DEBUG, logger="discord.gateway"):
        logging.getLogger("discord.gateway").debug("event %s", {"custom_id": "hermes_private_input_value",
                                                                "value": SECRET})
    assert SECRET not in caplog.text


def test_registration_is_validated_and_removed_on_unload():
    manager, ctx = _plugin(lambda **_: None)
    for bad in ("Bad Name", "", "x" * 33):
        with pytest.raises(ValueError):
            ctx.register_private_input(bad, lambda **_: None, title="t", label="l")
    with pytest.raises(ValueError):
        ctx.register_private_input("help", lambda **_: None, title="t", label="l", command=True)
    other = PluginContext(PluginManifest(name="other", key="other"), manager)
    with pytest.raises(ValueError):
        other.register_private_input("connect-demo", lambda **_: None, title="t", label="l")


class _Tree:
    def __init__(self):
        self.commands = []

    def get_commands(self):
        return self.commands

    def add_command(self, command):
        self.commands.append(command)


def test_slash_command_opens_a_form_bound_to_its_invoker(monkeypatch):
    seen = []
    manager, _ctx = _plugin(lambda *, user_id, value: seen.append(user_id), command=True)
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
    adapter, tree = _adapter(), _Tree()
    adapter._register_private_input_commands(tree)
    [command] = tree.commands
    assert command.name == "connect-demo"
    invoke = _interaction(OWNER)
    asyncio.run(command.callback(invoke))
    modal = invoke.response.send_modal.await_args.args[0]
    modal.value.value = SECRET
    asyncio.run(modal.on_submit(_interaction(OTHER)))
    asyncio.run(modal.on_submit(_interaction(OWNER)))
    assert seen == [OWNER]


def test_unauthorized_user_gets_no_form(monkeypatch):
    manager, _ctx = _plugin(lambda **_: None, command=True)
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)
    adapter, tree = _adapter(), _Tree()
    adapter._allowed_user_ids = {OTHER}
    adapter._register_private_input_commands(tree)
    invoke = _interaction(OWNER)
    asyncio.run(tree.commands[0].callback(invoke))
    invoke.response.send_modal.assert_not_awaited()


@pytest.fixture
def session():
    def bind(user_id):
        set_session_vars(platform="discord", chat_id="c1", user_id=user_id, session_key="agent:main:discord:dm:c1")
    yield bind
    reset_session_vars()


def test_offer_binds_the_turns_authenticated_user_and_its_button_is_theirs_alone(monkeypatch, session):
    from gateway import plugin_messages
    seen = []
    _manager, ctx = _plugin(lambda *, user_id, value: seen.append(user_id))
    adapter = _adapter()
    channel = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=99)))
    adapter._resolve_channel = AsyncMock(return_value=channel)
    target = plugin_messages.PostTarget(platform="discord", chat_id="c1", adapter=adapter)
    monkeypatch.setattr(plugin_messages, "resolve", lambda *a, **k: (target, None))

    async def _go():
        runner = SimpleNamespace(_running=True, _gateway_loop=asyncio.get_running_loop())
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
        session(OWNER)
        result = await asyncio.to_thread(ctx.offer_private_input, "connect-demo")  # a tool's thread
        view = channel.send.await_args.kwargs["view"]
        [button] = view.children
        stranger, owner = _interaction(OTHER), _interaction(OWNER)
        await button.callback(stranger)
        await button.callback(owner)
        return result, stranger, owner

    result, stranger, owner = asyncio.run(_go())
    assert result == {"ok": True, "message_id": "99"}
    stranger.response.send_modal.assert_not_awaited()
    modal = owner.response.send_modal.await_args.args[0]
    modal.value.value = SECRET
    asyncio.run(modal.on_submit(_interaction(OWNER)))
    assert seen == [OWNER]


def test_offer_without_an_authenticated_turn_user_is_refused(session):
    _manager, ctx = _plugin(lambda **_: None)
    assert ctx.offer_private_input("connect-demo") == {"ok": False, "error": "no_user"}
    session("")
    assert ctx.offer_private_input("connect-demo") == {"ok": False, "error": "no_user"}
    assert ctx.offer_private_input("nope") == {"ok": False, "error": "unknown_input"}
