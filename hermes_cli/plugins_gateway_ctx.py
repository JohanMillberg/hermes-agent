"""``PluginContext`` surfaces that need the live messaging gateway: private input forms, direct
messages (``gateway.direct_messages``) and periodic tasks."""
from __future__ import annotations

import asyncio
import inspect
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

from hermes_cli.plugins_capability_ctx import PluginCapabilityCtxMixin
from hermes_cli.plugins_loader import _serialized_replacement

if TYPE_CHECKING:  # runtime imports stay local: gateway.platforms is too heavy for plugin startup
    from gateway.platforms.direct_message import DirectMessageResult

logger = logging.getLogger("hermes_cli.plugins")

DIRECT_MESSAGE_CAPABILITY = "gateway.direct_messages"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_DISCORD_OWN_COMMANDS = frozenset({"skill", "thread"})  # adapter-native, outside the command registry
_MIN_INTERVAL_S = 5.0
_TIMEOUT_S = 30.0


def _err(code: str) -> dict[str, Any]:
    return {"ok": False, "error": code}


def _check_command_name(name: str) -> None:
    from hermes_cli.commands import resolve_command, retired_command
    if name in _DISCORD_OWN_COMMANDS or resolve_command(name) is not None or retired_command(name) is not None:
        raise ValueError(f"/{name} is a built-in command")


@dataclass(frozen=True)
class PeriodicTaskSpec:
    key: str
    plugin_id: str
    callback: Callable[[], Awaitable[Any]]
    interval_seconds: float


class PluginGatewayCtxMixin(PluginCapabilityCtxMixin):
    """Mixed into :class:`hermes_cli.plugins.PluginContext`."""

    _manager: Any
    _register_entry: Callable[..., Any]
    if TYPE_CHECKING:
        @property
        def plugin_id(self) -> str: ...

    @_serialized_replacement
    def register_private_input(
        self, name: str, submit: Callable[..., Any], *, title: str, label: str, description: str = "",
        button_label: str = "Enter privately", command: bool = False, ttl_seconds: float = 600.0,
        max_length: int = 1000,
    ):
        """Register a form whose value reaches only ``submit(*, user_id, value) -> str | None`` (sync or
        async; the string is shown to that user alone). ``command=True`` adds ``/name`` on Discord;
        :meth:`offer_private_input` posts a button. Returns a ``PluginRegistration``."""
        if not _NAME_RE.match(name or ""):
            raise ValueError("private input name must be 1-32 characters of a-z, 0-9, '_' or '-'")
        if not callable(submit):
            raise TypeError("submit must be callable")
        if not (0 < len(title) <= 45 and 0 < len(label) <= 45 and 0 < len(button_label) <= 80):
            raise ValueError("title and label take 1-45 characters, button_label 1-80")
        if not 1 <= max_length <= 4000 or not 0 < ttl_seconds <= 900:
            raise ValueError("max_length must be 1-4000 and ttl_seconds at most 900")
        if command:
            _check_command_name(name)
        existing = self._manager._private_inputs.get(name)
        if existing is not None and existing.plugin_id != self.plugin_id:
            raise ValueError(f"private input {name!r} belongs to plugin {existing.plugin_id}")
        from gateway.platforms.private_input import PrivateInputSpec
        spec = PrivateInputSpec(
            name=name, plugin_id=self.plugin_id, submit=submit, title=title, label=label,
            description=description, button_label=button_label, command=command,
            ttl_seconds=float(ttl_seconds), max_length=max_length)
        return self._register_entry("private_input", name, self._manager._private_inputs, spec,
                                    "Plugin %s registered private input: %s", name)

    async def aoffer_private_input(self, name: str) -> dict:
        """``offer_private_input`` for code already running on the gateway's event loop."""
        from hermes_cli.plugin_private_input import aoffer
        return await aoffer(self, name)

    def offer_private_input(self, name: str) -> dict:
        """Post the button for form *name* into the calling turn's Discord conversation, usable only by
        that turn's authenticated author. ``{"ok": True, "message_id"}`` or ``{"ok": False, "error"}``."""
        from hermes_cli.plugin_private_input import offer
        return offer(self, name)

    async def asend_dm(self, user_id: str, content: str, *,
                       idempotency_key: Optional[str] = None) -> DirectMessageResult:
        """DM *user_id* on Discord through this profile's bot, from the gateway loop (a periodic task,
        an async hook or command). Needs ``gateway.direct_messages``. Never raises except on
        cancellation: treat a cancelled send as ``ambiguous``."""
        from gateway.platforms.direct_message import DirectMessageResult
        if not self._granted_in_own_home(DIRECT_MESSAGE_CAPABILITY):
            return DirectMessageResult("not_sent", error="capability_not_granted")
        from hermes_cli.plugin_messages import _gateway_loop, _on_gateway_loop
        runner, _loop = _gateway_loop()
        if runner is None:
            return DirectMessageResult("not_sent", error="gateway_unavailable")
        if not _on_gateway_loop():
            return DirectMessageResult("not_sent", error="not_on_gateway_loop")
        from gateway.config import Platform
        profile = runner._served_profile_for_home(self._manager.home_path)
        adapter = runner._authorization_adapter(Platform.DISCORD, profile) if profile else None
        if adapter is None:
            return DirectMessageResult("not_sent", error="adapter_unavailable")
        result = await adapter.send_direct_message(
            str(user_id), content, idempotency_key=idempotency_key,
            allow_channel=lambda chat_id: runner._shared_bot_user_allowed(
                Platform.DISCORD, profile, user_id, chat_id))
        logger.info("plugin_direct_message plugin=%s status=%s %s", self.plugin_id, result.status, result.error)
        return result

    @_serialized_replacement
    def register_periodic_task(self, name: str, callback: Callable[[], Any], *, interval_seconds: float):
        """Run ``async callback()`` in the messaging gateway: once when it is serving, then
        ``interval_seconds`` after each run ends. One run at a time; cancelled on unload and at
        shutdown (after a short grace). Nothing is persisted: keep durable state in the plugin."""
        if not _NAME_RE.match(name or ""):
            raise ValueError("periodic task name must be 1-32 characters of a-z, 0-9, '_' or '-'")
        if not inspect.iscoroutinefunction(callback):
            raise TypeError("periodic callback must be an async function")
        if not interval_seconds >= _MIN_INTERVAL_S:
            raise ValueError(f"interval_seconds must be at least {_MIN_INTERVAL_S:.0f}")
        key = f"{self.plugin_id}:{name}"
        spec = PeriodicTaskSpec(key, self.plugin_id, callback, float(interval_seconds))
        return self._register_entry("periodic_task", key, self._manager._periodic_tasks, spec,
                                    "Plugin %s registered periodic task: %s", name)
