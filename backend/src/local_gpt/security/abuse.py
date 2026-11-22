"""Strikes and temporary bans for clients that keep sending blocked requests."""

import threading
import time
from collections import defaultdict, deque

from .. import config as settings
from . import metrics

_lock = threading.Lock()
_strikes: dict[str, deque] = defaultdict(deque)
_banned_until: dict[str, float] = {}


def banned_for(client: str) -> int:
    """Seconds left on a ban (0 = not banned)."""
    with _lock:
        left = _banned_until.get(client, 0) - time.time()
        if left <= 0:
            _banned_until.pop(client, None)
            return 0
        return int(left) + 1


def strike(client: str, reason: str) -> None:
    cfg = settings.security()["rate_limit"]
    now = time.time()
    with _lock:
        q = _strikes[client]
        q.append(now)
        while q and q[0] < now - cfg["strike_window_seconds"]:
            q.popleft()
        if len(q) >= cfg["strikes"] and client not in _banned_until:
            _banned_until[client] = now + cfg["ban_seconds"]
            q.clear()
            metrics.bans.inc()
