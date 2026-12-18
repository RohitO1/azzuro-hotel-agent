from __future__ import annotations

import asyncio
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Async rate limiter ensuring we stay strictly at or below 3 req/s (under API's 5 req/s cap)."""

    def __init__(self, max_calls: int = 3, period_sec: float = 1.05, min_spacing_sec: float = 0.35) -> None:
        self.max_calls = max_calls
        self.period_sec = period_sec
        self.min_spacing_sec = min_spacing_sec
        self._timestamps: deque[float] = deque()
        self._last_call: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self.period_sec:
                    self._timestamps.popleft()

                wait_window = 0.0
                if len(self._timestamps) >= self.max_calls:
                    wait_window = self.period_sec - (now - self._timestamps[0])

                wait_spacing = 0.0
                if self._last_call > 0:
                    wait_spacing = self.min_spacing_sec - (now - self._last_call)

                wait = max(wait_window, wait_spacing, 0.0)
                if wait <= 0.001:
                    self._timestamps.append(now)
                    self._last_call = now
                    return
            await asyncio.sleep(wait)


GLOBAL_HOTEL_RATE_LIMITER = SlidingWindowRateLimiter(
    max_calls=3, period_sec=1.05, min_spacing_sec=0.35
)
