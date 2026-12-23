"""The outcome of one plugin-initiated direct message (``ctx.asend_dm``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class DirectMessageResult:
    """``delivered``: the platform accepted it (``message_id``). ``not_sent``: it certainly did not
    arrive, so sending again cannot duplicate it. ``ambiguous``: it may have arrived; reconcile
    before sending again. ``error`` is a short code, never message text."""

    status: Literal["delivered", "not_sent", "ambiguous"]
    message_id: Optional[str] = None
    error: str = ""
