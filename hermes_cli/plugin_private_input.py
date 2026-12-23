"""``PluginContext.offer_private_input``: the button for a registered form, in the calling turn's
conversation. The user it is bound to is read from the session the gateway bound for the turn (the
authenticated platform event), never from an argument, so a model can only trigger the offer."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Any

logger = logging.getLogger("hermes_cli.plugins")

_TIMEOUT_S = 30.0


def _err(code: str) -> dict[str, Any]:
    return {"ok": False, "error": code}


def _caller(ctx: Any, name: str):
    """``(spec, session_key, route, user_id, None)`` read on the caller's own context, or a refusal."""
    from gateway.plugin_messages import bound_route
    from gateway.session_context import bound_session_env, bound_session_key

    spec = ctx._manager._private_inputs.get(name)
    if spec is None or spec.plugin_id != ctx.plugin_id:
        return None, "", None, "", _err("unknown_input")
    session_key, user_id = bound_session_key(), bound_session_env("HERMES_SESSION_USER_ID")
    if not session_key or not user_id:
        return None, "", None, "", _err("no_user")
    return spec, session_key, bound_route(), user_id, None


async def _post(runner: Any, ctx: Any, spec: Any, session_key: str, route: Any, user_id: str) -> dict:
    from gateway import plugin_messages
    from gateway.platforms.private_input import PendingPrivateInput

    try:
        target, refusal = await asyncio.to_thread(
            plugin_messages.resolve, runner, session_key=session_key, route=route,
            plugin_home=ctx._manager.home_path, plugin_id=ctx.plugin_id)
        if target is None:
            return refusal or _err("no_conversation")
        send = getattr(target.adapter, "send_private_input_offer", None)
        if target.platform != "discord" or send is None:
            return _err("unsupported_platform")
        pending = PendingPrivateInput(ctx._manager._private_inputs, spec, user_id,
                                      home=ctx._manager.home_path)
        sent = await send(target.chat_id, pending, metadata=target.metadata)
    except Exception:  # health: allow BLE001 -- the plugin gets a result, never the raise
        logger.warning("private_input plugin=%s offer failed", ctx.plugin_id, exc_info=True)
        return _err("post_failed")
    return {"ok": True, "message_id": sent.message_id} if sent.success else _err("post_failed")


async def aoffer(ctx: Any, name: str) -> dict:
    from hermes_cli.plugin_messages import _gateway_loop

    spec, session_key, route, user_id, refusal = _caller(ctx, name)
    if refusal is not None:
        return refusal
    runner, _loop = _gateway_loop()
    if runner is None:
        return _err("gateway_unavailable")
    return await _post(runner, ctx, spec, session_key, route, user_id)


def offer(ctx: Any, name: str) -> dict:
    """For a tool handler or hook on a worker thread; waits up to 30 s."""
    from hermes_cli.plugin_cards import _schedule
    from hermes_cli.plugin_messages import _gateway_loop, _on_gateway_loop

    spec, session_key, route, user_id, refusal = _caller(ctx, name)
    if refusal is not None:
        return refusal
    runner, loop = _gateway_loop()
    if runner is None or loop is None:
        return _err("gateway_unavailable")
    if _on_gateway_loop():
        return _err("on_event_loop")  # use await ctx.aoffer_private_input(...)
    future = _schedule(runner, loop, _post(runner, ctx, spec, session_key, route, user_id))
    if future is None:
        return _err("gateway_unavailable")
    try:
        return future.result(_TIMEOUT_S)
    except concurrent.futures.TimeoutError:
        return _err("timeout")
    except concurrent.futures.CancelledError:
        return _err("cancelled")
