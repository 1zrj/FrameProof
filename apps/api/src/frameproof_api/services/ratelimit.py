from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError


class SlidingWindowRateLimiter:
    """In-process per-user + global 60-second sliding-window AI quota guard.

    Checks BOTH user and global buckets before recording a hit so a rejected
    request never consumes quota.
    """

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._user_hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._global_hits: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def check_and_consume(
        self,
        *,
        scope: str,
        user_id: uuid.UUID,
        user_limit: int,
        global_limit: int,
    ) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        u_key = (scope, str(user_id))
        u_bucket = self._user_hits[u_key]
        g_bucket = self._global_hits[scope]

        self._prune(u_bucket, cutoff)
        self._prune(g_bucket, cutoff)

        if len(u_bucket) >= user_limit:
            raise AppError(
                429,
                "USER_RATE_LIMITED",
                f"AI request rate limit exceeded ({user_limit}/min). Please wait a moment.",
            )
        if len(g_bucket) >= global_limit:
            raise AppError(
                429,
                "GLOBAL_RATE_LIMITED",
                "System AI capacity is currently busy. Please retry shortly.",
            )

        u_bucket.append(now)
        g_bucket.append(now)

    def reset(self) -> None:
        self._user_hits.clear()
        self._global_hits.clear()


_ai_limiter = SlidingWindowRateLimiter(window_seconds=60.0)


def get_ai_rate_limiter() -> SlidingWindowRateLimiter:
    return _ai_limiter


def enforce_ai_quota(
    user_id: uuid.UUID,
    *,
    scope: str = "ai",
    settings: Settings | None = None,
) -> None:
    cfg = settings or get_settings()
    _ai_limiter.check_and_consume(
        scope=scope,
        user_id=user_id,
        user_limit=cfg.ai_rate_limit_user_per_min,
        global_limit=cfg.ai_rate_limit_global_per_min,
    )
