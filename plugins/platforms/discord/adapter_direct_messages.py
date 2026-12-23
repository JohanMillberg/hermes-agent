"""``send_direct_message``: one DM to a user, with an outcome the caller can act on."""
from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Callable, Optional

from gateway.platforms.direct_message import DirectMessageResult

logger = logging.getLogger(__name__)

_NONCE_LIMIT = 25  # Discord's cap
_CONTENT_LIMIT = 2000
_TIMEOUT_S = 30.0


def _nonce(key: str) -> str:
    return key if len(key) <= _NONCE_LIMIT else hashlib.sha256(key.encode()).hexdigest()[:_NONCE_LIMIT]


def _refused_by_discord(discord, exc: BaseException) -> bool:
    """Discord answered with a refusal, so nothing was posted. A 5xx, a dropped connection or a
    timeout can follow an accepted message and stays ambiguous."""
    rate_limited = getattr(discord, "RateLimited", None)
    if rate_limited is not None and isinstance(exc, rate_limited):
        return True
    status = getattr(exc, "status", None)
    return isinstance(exc, discord.HTTPException) and isinstance(status, int) and 400 <= status < 500 \
        and status != 408


class DiscordDirectMessageMixin:
    _client: Any
    is_connected: bool

    async def send_direct_message(self, user_id: str, content: str, *,
                                  idempotency_key: Optional[str] = None,
                                  allow_channel: Optional[Callable[[str], bool]] = None) -> DirectMessageResult:
        """*content* as one message (never split). With *idempotency_key*, Discord's enforced nonce
        returns the first message instead of posting a duplicate for a few minutes. *allow_channel*
        is asked about the DM channel id once it is known, before anything is posted."""
        from plugins.platforms.discord.adapter import discord

        if not content or len(content) > _CONTENT_LIMIT:
            return DirectMessageResult("not_sent", error="invalid_content")
        client = self._client
        if client is None or not self.is_connected:
            return DirectMessageResult("not_sent", error="adapter_disconnected")
        try:
            uid = int(user_id)
            async with asyncio.timeout(_TIMEOUT_S):
                user = client.get_user(uid) or await client.fetch_user(uid)
                channel = user.dm_channel or await user.create_dm()
            if allow_channel is not None and not allow_channel(str(channel.id)):
                return DirectMessageResult("not_sent", error="adapter_unavailable")
        except Exception as exc:  # health: allow BLE001 -- nothing was posted yet
            logger.warning("direct_message: recipient unavailable (%s)", type(exc).__name__)
            return DirectMessageResult("not_sent", error="recipient_unavailable")
        kwargs: dict[str, Any] = {"content": content}
        if idempotency_key:
            kwargs["nonce"] = _nonce(idempotency_key)
        try:
            async with asyncio.timeout(_TIMEOUT_S):
                message = await channel.send(**kwargs)
        except Exception as exc:  # health: allow BLE001 -- classified, never re-raised
            refused = _refused_by_discord(discord, exc)
            logger.warning("direct_message: send %s (%s)", "refused" if refused else "uncertain",
                           type(exc).__name__)
            return DirectMessageResult("not_sent" if refused else "ambiguous",
                                       error="rejected" if refused else "uncertain_delivery")
        return DirectMessageResult("delivered", message_id=str(message.id))
