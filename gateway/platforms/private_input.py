"""A value a user types into a platform form and that only the registering plugin's callback sees.

``ctx.register_private_input`` stores a :class:`PrivateInputSpec`; an adapter turns an authenticated
platform event into a :class:`PendingPrivateInput` bound to that event's user. The value is never put
into a message, session, model request, tool argument or log line, and nothing here is persisted: a
restart forgets every open form, so a stale submission is refused.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

WRONG_USER = "This form belongs to someone else."
USED = "This form was already used. Ask for a new one."
EXPIRED = "This form has expired. Ask for a new one."
UNAVAILABLE = "This form is no longer available."
SAVED = "Received."
FAILED = "Something went wrong. Ask for a new form to try again."


@dataclass(frozen=True)
class PrivateInputSpec:
    name: str
    plugin_id: str
    submit: Callable[..., Any]
    title: str
    label: str
    description: str
    button_label: str
    command: bool
    ttl_seconds: float
    max_length: int


class PendingPrivateInput:
    """One offered form: bound to one user, single-use, expiring. *registry* is the live
    ``name -> spec`` mapping, so an unloaded or reloaded plugin's old forms are refused."""

    def __init__(self, registry: dict, spec: PrivateInputSpec, user_id: str,
                 clock: Callable[[], float] = time.monotonic, *, home: Any = None):
        self.spec, self.user_id = spec, str(user_id)
        self._home = home  # the registering plugin's profile; ``submit`` runs scoped to it
        self._registry, self._clock = registry, clock
        self._expires_at = clock() + spec.ttl_seconds
        self._used = False

    def _scope(self):
        if self._home is None:
            return nullcontext()
        from gateway.run import _async_profile_runtime_scope
        return _async_profile_runtime_scope(self._home)

    def refusal(self, user_id: str) -> Optional[str]:
        """Why *user_id* may not use this form now, or ``None``."""
        if str(user_id) != self.user_id:
            return WRONG_USER
        if self._used:
            return USED
        if self._clock() >= self._expires_at:
            return EXPIRED
        if self._registry.get(self.spec.name) is not self.spec:
            return UNAVAILABLE
        return None

    def claim(self, user_id: str) -> Optional[str]:
        """:meth:`refusal`, and on ``None`` the form is spent. No await between check and mark."""
        refusal = self.refusal(user_id)
        if refusal is None:
            self._used = True
        return refusal

    async def deliver(self, value: str) -> str:
        """Hand a claimed form's *value* to the plugin; the reply to show the user. An exception is
        reported by type only: its text or traceback may carry the value."""
        try:
            async with self._scope():
                if inspect.iscoroutinefunction(self.spec.submit):
                    reply = await self.spec.submit(user_id=self.user_id, value=value)
                else:
                    reply = await asyncio.to_thread(self.spec.submit, user_id=self.user_id, value=value)
        except Exception as exc:  # health: allow BLE001 -- never propagate: the SDK would log it
            logger.warning("private_input plugin=%s input=%s callback failed: %s",
                           self.spec.plugin_id, self.spec.name, type(exc).__name__)
            return FAILED
        return str(reply)[:2000] if reply else SAVED
