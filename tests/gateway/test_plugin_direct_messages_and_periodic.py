"""``ctx.asend_dm`` outcomes and ``ctx.register_periodic_task`` scheduling."""
import asyncio
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run  # import-time checkout probes run at collection
from agent import estop
from gateway.config import Platform, PlatformConfig
from gateway.plugin_periodic import PluginPeriodicScheduler
from gateway.run_shutdown import GatewayShutdownMixin
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from plugins.platforms.discord import adapter as discord_adapter
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.waiting import async_wait_until


class _HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


@pytest.fixture(autouse=True)
def _discord_errors(monkeypatch):
    monkeypatch.setattr(discord_adapter.discord, "HTTPException", _HTTPError, raising=False)
    monkeypatch.setattr(discord_adapter.discord, "RateLimited", type("RateLimited", (Exception,), {}),
                        raising=False)


def _adapter(send):
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    channel = SimpleNamespace(id=9001, send=send)
    user = SimpleNamespace(dm_channel=None, create_dm=AsyncMock(return_value=channel))
    adapter._client = MagicMock()
    adapter._client.get_user.return_value = None
    adapter._client.fetch_user = AsyncMock(return_value=user)
    adapter._running = True
    return adapter


def _send(adapter, content="hello", **kwargs):
    return asyncio.run(adapter.send_direct_message("4242", content, **kwargs))


def test_delivered_with_message_id_and_enforced_nonce():
    send = AsyncMock(return_value=SimpleNamespace(id=55))
    result = _send(_adapter(send), idempotency_key="job-1")
    assert (result.status, result.message_id) == ("delivered", "55")
    assert send.await_args.kwargs == {"content": "hello", "nonce": "job-1"}


def test_long_key_becomes_a_stable_nonce_discord_accepts():
    send = AsyncMock(return_value=SimpleNamespace(id=1))
    adapter = _adapter(send)
    for _ in range(2):
        _send(adapter, idempotency_key="athlete:post-workout:2026-12-22:activity-123456789")
    first, second = (c.kwargs["nonce"] for c in send.await_args_list)
    assert first == second and len(first) <= 25


@pytest.mark.parametrize("error,status", [
    (_HTTPError(403), "not_sent"), (_HTTPError(429), "not_sent"), (_HTTPError(500), "ambiguous"),
    (_HTTPError(408), "ambiguous"), (ConnectionResetError(), "ambiguous"), (TimeoutError(), "ambiguous"),
])
def test_send_failures_are_classified(error, status):
    result = _send(_adapter(AsyncMock(side_effect=error)))
    assert (result.status, result.message_id) == (status, None)


def test_failures_before_the_post_are_not_sent():
    send = AsyncMock()
    adapter = _adapter(send)
    assert _send(adapter, "x" * 2001).status == "not_sent"
    adapter._client.fetch_user = AsyncMock(side_effect=ConnectionResetError())
    assert _send(adapter).status == "not_sent"
    adapter._running = False
    assert _send(adapter).error == "adapter_disconnected"
    send.assert_not_awaited()


def _context():
    manager = PluginManager()
    return manager, PluginContext(PluginManifest(name="demo", key="demo"), manager)


def _runner(adapter, profile="default"):
    return SimpleNamespace(
        _running=True, _served_profile_for_home=lambda home: profile,
        _authorization_adapter=lambda platform, p: adapter if platform == Platform.DISCORD else None,
        _shared_bot_user_allowed=lambda *a: True)


def _ctx_send(ctx, runner, monkeypatch):
    async def _go():
        runner._gateway_loop = asyncio.get_running_loop()
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
        return await ctx.asend_dm("4242", "hello", idempotency_key="k")
    return asyncio.run(_go())


def test_ctx_send_needs_the_capability(monkeypatch):
    send = AsyncMock(return_value=SimpleNamespace(id=7))
    _manager, ctx = _context()
    runner = _runner(_adapter(send))
    assert _ctx_send(ctx, runner, monkeypatch).error == "capability_not_granted"
    monkeypatch.setattr(ctx, "_granted_in_own_home", lambda cap: cap == "gateway.direct_messages")
    assert _ctx_send(ctx, runner, monkeypatch).message_id == "7"
    assert _ctx_send(ctx, _runner(None), monkeypatch).error == "adapter_unavailable"
    assert _ctx_send(ctx, _runner(_adapter(send), None), monkeypatch).error == "adapter_unavailable"
    runner._running = False
    assert _ctx_send(ctx, runner, monkeypatch).error == "gateway_unavailable"
    assert send.await_count == 1


def _scheduler(manager, now):
    runner = SimpleNamespace(_served_profile_for_home=lambda home: "default")
    return PluginPeriodicScheduler(runner, clock=lambda: now[0], managers=lambda: [manager])


async def _settle():
    for _ in range(20):
        await asyncio.sleep(0)


async def _finish(scheduler):
    await asyncio.gather(*[task for _spec, task in scheduler._running.values()])


def test_periodic_task_runs_once_then_per_interval_without_overlap_and_survives_errors():
    manager, ctx = _context()
    runs, now = [], [0.0]

    async def tick():
        runs.append(now[0])
        if len(runs) == 1:
            raise RuntimeError("first run fails")

    ctx.register_periodic_task("drain", tick, interval_seconds=60)

    async def _go():
        scheduler = _scheduler(manager, now)
        for moment in (0.0, 0.0, 59.0, 60.0, 60.0):
            now[0] = moment
            scheduler.tick()
            scheduler.tick()
            await _finish(scheduler)
            await _settle()

    asyncio.run(_go())
    assert runs == [0.0, 60.0]


async def _tick_until(scheduler, event):
    # The callback starts only after the profile scope is entered (off-loop), so keep ticking.
    await async_wait_until(lambda: scheduler.tick() or event.is_set(), timeout=30)


def test_stop_returns_when_a_callback_ignores_cancellation(caplog):
    manager, ctx = _context()

    async def _go():
        started, release = asyncio.Event(), asyncio.Event()

        async def stubborn():
            started.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass

        ctx.register_periodic_task("drain", stubborn, interval_seconds=60)
        scheduler = _scheduler(manager, [0.0])
        await _tick_until(scheduler, started)
        stopping = asyncio.ensure_future(scheduler.stop(grace=0, cancel_grace=0.05))
        done, _ = await asyncio.wait([stopping], timeout=5)
        release.set()
        await stopping
        assert done, "stop() waited for a callback that ignores cancellation"

    asyncio.run(_go())
    assert f"periodic task {ctx.plugin_id}:drain did not stop" in caplog.text


def test_reload_waits_for_the_old_run_that_is_still_working_in_a_thread():
    manager, ctx = _context()

    async def _go():
        old_started, new_started = asyncio.Event(), asyncio.Event()
        release = threading.Event()

        async def old():
            old_started.set()
            await asyncio.to_thread(release.wait, 30)

        async def new():
            new_started.set()

        scheduler = _scheduler(manager, [0.0])
        registration = ctx.register_periodic_task("drain", old, interval_seconds=60)
        await _tick_until(scheduler, old_started)
        registration.dispose()
        scheduler.tick()  # a tick may land between unload and load
        await _settle()
        ctx.register_periodic_task("drain", new, interval_seconds=60)
        ticks = iter(range(10))
        await async_wait_until(lambda: scheduler.tick() or next(ticks, None) is None)
        overlapped = new_started.is_set()
        release.set()
        assert not overlapped
        await _tick_until(scheduler, new_started)  # due at once, not after old's interval
        await scheduler.stop()

    asyncio.run(_go())


def test_no_periodic_run_starts_while_paused():
    manager, ctx = _context()

    async def _go():
        started = asyncio.Event()

        async def drain():
            started.set()

        ctx.register_periodic_task("drain", drain, interval_seconds=60)
        scheduler = _scheduler(manager, [0.0])
        estop.engage("test")
        try:
            scheduler.tick()
            assert not scheduler._running
        finally:
            estop.disengage()
        await _tick_until(scheduler, started)
        await scheduler.stop()

    asyncio.run(_go())


def test_stop_cancels_a_run_that_outlasts_the_grace():
    manager, ctx = _context()
    cancelled = []

    async def _go():
        started = asyncio.Event()

        async def hang():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        ctx.register_periodic_task("drain", hang, interval_seconds=60)
        scheduler = _scheduler(manager, [0.0])
        await _tick_until(scheduler, started)
        await scheduler.stop(grace=0)
        scheduler.tick()
        assert cancelled == [True]
        assert not scheduler._running

    asyncio.run(_go())


def test_periodic_task_registration_is_validated():
    _manager, ctx = _context()
    with pytest.raises(TypeError):
        ctx.register_periodic_task("x", lambda: None, interval_seconds=60)

    async def ok():
        pass

    with pytest.raises(ValueError):
        ctx.register_periodic_task("x", ok, interval_seconds=1)


def test_hosted_plugins_are_told_these_surfaces_are_unavailable():
    from hermes_cli.plugin_isolation import HOST_UNSUPPORTED_CTX_METHODS
    assert {"register_private_input", "offer_private_input", "aoffer_private_input", "asend_dm",
            "register_periodic_task"} <= set(HOST_UNSUPPORTED_CTX_METHODS)


def test_shutdown_refuses_new_turns_while_periodic_tasks_get_their_grace():
    seen = []

    class _Stop(Exception):
        pass

    async def stop_services():
        seen.append(runner._draining)
        raise _Stop

    runner = SimpleNamespace(_restart_requested=False, _running=True, _draining=False,
                             _stop_plugin_services=stop_services)
    with pytest.raises(_Stop):
        asyncio.run(GatewayShutdownMixin._stop_begin_teardown(runner, SimpleNamespace()))
    assert seen == [True]


def test_importing_the_plugin_system_does_not_load_the_gateway_platforms():
    """Plugin discovery runs in the CLI, cron and library processes; the gateway surface stays lazy."""
    code = "import sys, hermes_cli.plugins; print('gateway.platforms' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2],
                         capture_output=True, text=True, check=True, timeout=120)
    assert out.stdout.strip() == "False"
