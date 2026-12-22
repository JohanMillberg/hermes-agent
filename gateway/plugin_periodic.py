"""Drives ``ctx.register_periodic_task`` registrations while the gateway serves.

One supervisor task reads the live registrations of every served profile's plugin manager, so a
plugin loaded, unloaded or reloaded mid-run starts or stops ticking without a restart. Each run gets
its plugin's profile scope; runs of one task never overlap.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

_POLL_S = 1.0
_STOP_GRACE_S = 10.0


def _known_managers() -> list:
    from hermes_cli.plugins import _known_plugin_managers
    return _known_plugin_managers()


class PluginPeriodicScheduler:
    def __init__(self, runner: Any, *, clock: Callable[[], float] = time.monotonic,
                 managers: Callable[[], list] = _known_managers):
        self._runner, self._clock, self._managers = runner, clock, managers
        self._due: dict[int, float] = {}  # id(spec) -> next run
        self._running: dict[int, tuple[Any, asyncio.Task]] = {}  # id(spec) -> (spec, run)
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
        """Start every due task and cancel runs whose registration is gone."""
        if self._stopped:
            return
        live: set[int] = set()
        for manager in self._managers():
            specs = list(manager._periodic_tasks.values())
            if not specs or self._runner._served_profile_for_home(manager.home_path) is None:
                continue
            for spec in specs:
                key = id(spec)
                live.add(key)
                if key in self._running or self._clock() < self._due.get(key, 0.0):
                    continue
                task = asyncio.get_running_loop().create_task(self._run(manager.home_path, spec))
                self._running[key] = (spec, task)
                task.add_done_callback(lambda _t, k=key, s=spec: self._finished(k, s))
        for key, (_spec, task) in list(self._running.items()):
            if key not in live:
                task.cancel()
        for key in [k for k in self._due if k not in live]:
            del self._due[key]

    def _finished(self, key: int, spec: Any) -> None:
        self._running.pop(key, None)
        self._due[key] = self._clock() + spec.interval_seconds

    async def _run(self, home, spec) -> None:
        from gateway.run import _async_profile_runtime_scope
        try:
            async with _async_profile_runtime_scope(home):
                await spec.callback()
        except Exception:  # health: allow BLE001 -- a plugin's failure is logged, the task runs again
            logger.warning("plugin periodic task %s failed", spec.key, exc_info=True)

    async def stop(self, grace: float = _STOP_GRACE_S) -> None:
        """Start nothing more, give running tasks *grace* seconds, then cancel them."""
        self._stopped = True
        if self._supervisor is not None:
            self._supervisor.cancel()
        tasks = [task for _spec, task in self._running.values()]
        if tasks:
            _done, pending = await asyncio.wait(tasks, timeout=grace)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
