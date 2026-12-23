"""Private input and ``asend_dm`` for a satellite profile served through the default profile's bot."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import gateway.run  # import-time checkout probes run at collection
from gateway.config import GatewayConfig, Platform
from gateway.profile_routing import parse_profile_routes
from gateway.run import GatewayRunner, _profile_runtime_scope
from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_hermes_home, hermes_home_key
from tests.gateway.test_plugin_private_input import OTHER, OWNER, SECRET, _adapter, _interaction, _Tree


@pytest.fixture
def shared_bot():
    """``coach`` owns no bot; OWNER's messages to the default bot are routed to it."""
    home = get_profile_dir("coach")
    home.mkdir(parents=True, exist_ok=True)
    adapter = _adapter()
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True, profile_routes=parse_profile_routes(
        [{"name": "owner", "platform": "discord", "profile": "coach", "user_id": OWNER}]))
    runner.config._runtime_profile_homes = [("default", get_hermes_home()), ("coach", home)]
    runner.adapters = {Platform.DISCORD: adapter}
    runner._profile_adapters = {"coach": {}}
    runner._primary_profile_name = "default"
    runner._running = True
    adapter.gateway_runner = runner
    return SimpleNamespace(runner=runner, adapter=adapter, home=home)


def _register(home, seen, label):
    """A ``connect-demo`` command in the plugin manager of the profile at *home*."""
    def submit(*, user_id, value):
        seen.append((label, user_id, hermes_home_key(get_hermes_home())))

    with _profile_runtime_scope(home):
        ctx = PluginContext(PluginManifest(name="demo", key="demo"), get_plugin_manager())
        ctx.register_private_input("connect-demo", submit, title="Connect", label="API key", command=True)
    return ctx


def _run_command(adapter, command, user_id):
    async def _go():
        invoke = _interaction(user_id)
        await command.callback(invoke)
        modal = invoke.response.send_modal.await_args.args[0]
        modal.value.value = SECRET
        await modal.on_submit(_interaction(user_id))

    asyncio.run(_go())


def _command(adapter):
    tree = _Tree()
    adapter._register_private_input_commands(tree)
    [command] = tree.commands
    return command


def test_slash_command_submission_reaches_the_invokers_routed_profile(shared_bot):
    seen = []
    default_home = get_hermes_home()
    _register(default_home, seen, "default")
    _register(shared_bot.home, seen, "coach")
    command = _command(shared_bot.adapter)
    _run_command(shared_bot.adapter, command, OWNER)
    _run_command(shared_bot.adapter, command, OTHER)
    assert seen == [("coach", OWNER, hermes_home_key(shared_bot.home)),
                    ("default", OTHER, hermes_home_key(default_home))]


def test_slash_command_of_a_plugin_only_the_routed_profile_has_is_registered(shared_bot):
    seen = []
    _register(shared_bot.home, seen, "coach")
    _run_command(shared_bot.adapter, _command(shared_bot.adapter), OWNER)
    assert seen == [("coach", OWNER, hermes_home_key(shared_bot.home))]


def _dm_from_coach(shared_bot, monkeypatch, *user_ids):
    """``asend_dm`` from ``coach``; the statuses and the user ids Discord actually posted to."""
    posted = []

    def user(uid):
        channel = SimpleNamespace(id=int(uid) + 1, send=AsyncMock(
            side_effect=lambda **_: posted.append(str(uid)) or SimpleNamespace(id=1)))
        return SimpleNamespace(dm_channel=channel)

    shared_bot.adapter._client = SimpleNamespace(get_user=user)
    shared_bot.adapter._running = True
    ctx = _register(shared_bot.home, [], "coach")
    monkeypatch.setattr(ctx, "_granted_in_own_home", lambda cap: True)

    async def _go():
        shared_bot.runner._gateway_loop = asyncio.get_running_loop()
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: shared_bot.runner)
        return [await ctx.asend_dm(user_id, "hi") for user_id in user_ids]

    return [(result.status, result.error) for result in asyncio.run(_go())], posted


def test_satellite_profile_can_dm_its_routed_user_and_nobody_else(shared_bot, monkeypatch):
    results, posted = _dm_from_coach(shared_bot, monkeypatch, OWNER, OTHER)
    assert results == [("delivered", ""), ("not_sent", "adapter_unavailable")]
    assert posted == [OWNER]


def test_satellite_profile_cannot_dm_a_user_whose_dm_channel_routes_elsewhere(shared_bot, monkeypatch):
    # OWNER's DM channel is routed to another profile: the more specific user route is absent.
    shared_bot.runner.config.profile_routes = parse_profile_routes([
        {"name": "other-dm", "platform": "discord", "profile": "default", "chat_id": str(int(OWNER) + 1)},
        {"name": "everyone", "platform": "discord", "profile": "coach"},
    ])
    results, posted = _dm_from_coach(shared_bot, monkeypatch, OWNER, OTHER)
    assert results == [("not_sent", "adapter_unavailable"), ("delivered", "")]
    assert posted == [OTHER]


def test_satellite_profile_can_dm_a_user_whose_dm_channel_routes_to_it(shared_bot, monkeypatch):
    shared_bot.runner.config.profile_routes = parse_profile_routes(
        [{"name": "owner-dm", "platform": "discord", "profile": "coach", "chat_id": str(int(OWNER) + 1)}])
    results, posted = _dm_from_coach(shared_bot, monkeypatch, OWNER, OTHER)
    assert results == [("delivered", ""), ("not_sent", "adapter_unavailable")]
    assert posted == [OWNER]
