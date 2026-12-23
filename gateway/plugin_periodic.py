"""Drives ``ctx.register_periodic_task`` registrations while the gateway serves.

One supervisor task reads the live registrations of every served profile's plugin manager, so a
plugin loaded, unloaded or reloaded mid-run starts or stops ticking without a restart. Each run gets
its plugin's profile scope; runs of one task never overlap, across reloads too: unload does not
cancel a run (cancelling cannot stop a thread it waits on), the next one just waits for it. Nothing
starts while ``hermes pause`` is engaged.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from agent.estop import check_paused
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

logger = logging.getLogger(__name__)

_POLL_S = 1.0
_STOP_GRACE_S = 10.0
_CANCEL_GRACE_S = 2.0


def _known_managers() -> list:
    from hermes_cli.plugins import _known_plugin_managers
    return _known_plugin_managers()


class PluginPeriodicScheduler:
    def __init__(self, runner: Any, *, clock: Callable[[], float] = time.monotonic,
                 managers: Callable[[], list] = _known_managers):
        self._runner, self._clock, self._managers = runner, clock, managers
        # Both keyed by (profile home, task key), which a reload keeps; the spec tells them apart.
        self._due: dict[tuple[str, str], tuple[Any, float]] = {}  # -> (spec, next run)
        self._running: dict[tuple[str, str], tuple[Any, asyncio.Task]] = {}  # -> (spec, run)
        self._supervisor: asyncio.Task | None = None
        self._stopped = False

    def start(self, context=None) -> None:
        self._supervisor = asyncio.get_running_loop().create_task(self._supervise(), context=context)

    async def _supervise(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:  # health: allow BLE001 -- one bad registry must not end every plugin's ticks
                logger.warning("plugin periodic tick failed", exc_info=True)
            await asyncio.sleep(_POLL_S)

    def tick(self) -> None:
        """Start every due task whose previous run has finished."""
        if self._stopped:
            return
        live: set[tuple[str, str]] = set()
        for manager in self._managers():
            specs = list(manager._periodic_tasks.values())
            if not specs or self._runner._served_profile_for_home(manager.home_path) is None:
                continue
            paused = self._paused(manager.home_path)
            for spec in specs:
                key = (str(manager.home_path), spec.key)
                live.add(key)
                if paused or key in self._running:
                    continue
                due_spec, due_at = self._due.get(key, (None, 0.0))
                if due_spec is spec and self._clock() < due_at:
                    continue
                task = asyncio.get_running_loop().create_task(self._run(manager.home_path, spec))
                self._running[key] = (spec, task)
                task.add_done_callback(lambda _t, k=key, s=spec: self._finished(k, s))
        for key in [k for k in self._due if k not in live]:
            del self._due[key]

    def _paused(self, home) -> bool:
        token = set_hermes_home_override(home)  # a profile's own ESTOP counts, not only the root's
        try:
            return check_paused(f"plugin periodic tasks ({home})", logger)
        finally:
            reset_hermes_home_override(token)

    def _finished(self, key: tuple[str, str], spec: Any) -> None:
        self._running.pop(key, None)
        self._due[key] = (spec, self._clock() + spec.interval_seconds)

    async def _run(self, home, spec) -> None:
        from gateway.run import _async_profile_runtime_scope
        try:
            async with _async_profile_runtime_scope(home):
                await spec.callback()
        except Exception:  # health: allow BLE001 -- a plugin's failure is logged, the task runs again
            logger.warning("plugin periodic task %s failed", spec.key, exc_info=True)

    async def stop(self, grace: float = _STOP_GRACE_S, cancel_grace: float = _CANCEL_GRACE_S) -> None:
        """Start nothing more, give running tasks *grace* seconds, then cancel them. A run still
        alive *cancel_grace* seconds after that is logged and abandoned, so shutdown goes on."""
        self._stopped = True
        if self._supervisor is not None:
            self._supervisor.cancel()
        runs = {task: spec for spec, task in self._running.values()}
        if not runs:
            return
        _done, pending = await asyncio.wait(runs, timeout=grace)
        if not pending:
            return
        for task in pending:
            task.cancel()
        _done, stuck = await asyncio.wait(pending, timeout=cancel_grace)
        for task in stuck:
            logger.warning("plugin periodic task %s did not stop when cancelled; abandoning it",
                           runs[task].key)
