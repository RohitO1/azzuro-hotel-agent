from __future__ import annotations

import time
import pytest
import httpx

from hotel_agent.api_client import DayNotRunningError, HotelApiClient
from hotel_agent.rate_limiter import SlidingWindowRateLimiter


@pytest.mark.asyncio
async def test_rate_limiter_never_exceeds_3_req_per_sec() -> None:
    limiter = SlidingWindowRateLimiter()
    timestamps: list[float] = []
    for _ in range(7):
        await limiter.acquire()
        timestamps.append(time.monotonic())
    # Within any 1.0 second window, at most 3 calls should occur
    for idx, t in enumerate(timestamps):
        within_1s = sum(1 for t2 in timestamps[idx:] if t2 - t < 1.0)
        assert within_1s <= 3, f"Exceeded 3 req/s: {within_1s} calls in 1.0s"


@pytest.mark.asyncio
async def test_api_client_409_day_not_running() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"error": "No hotel day is running. Start one on your interview page."})

    client = HotelApiClient(
        base_url="https://example.test/api/hotel/v1",
        api_key="abc",
        rate_limiter=SlidingWindowRateLimiter(max_calls=50, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(DayNotRunningError):
            await client.get_status()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_api_client_retries_429_and_parses_rooms() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "Too many requests"}, headers={"Retry-After": "0.05"})
        return httpx.Response(
            200,
            json={
                "hotel_time": "08:15",
                "rooms": [
                    {"room": 101, "floor": 1, "type": "single", "occupied_by": None, "clean": True, "cleaner_inside": False},
                    {"room": 305, "floor": 3, "type": "family", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
                ],
            },
        )

    client = HotelApiClient(
        base_url="https://example.test/api/hotel/v1",
        api_key="abc",
        rate_limiter=SlidingWindowRateLimiter(max_calls=50, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.MockTransport(handler),
    )
    try:
        rooms = await client.get_rooms()
        assert len(rooms) == 2
        assert client.last_hotel_time == "08:15"
        assert client.last_hotel_minutes == 8 * 60 + 15
        assert client.format_room_for_api("101") == 101
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_api_client_retries_timeout_and_5xx() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if calls["n"] == 2:
            return httpx.Response(503, json={"error": "upstream busy"})
        return httpx.Response(200, json={"hotel_time": "09:00", "finished": False})

    client = HotelApiClient(
        base_url="https://example.test/api/hotel/v1",
        api_key="abc",
        rate_limiter=SlidingWindowRateLimiter(max_calls=100, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.MockTransport(handler),
    )
    try:
        st = await client.get_status()
        assert st["hotel_time"] == "09:00"
        assert calls["n"] == 3
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_events_pagination_over_50_and_dedup(tmp_path) -> None:
    from hotel_agent.config import Settings
    from hotel_agent.engine import HotelEngine
    from hotel_agent.llm_client import UnifiedLLMClient
    from hotel_agent.nlp import HotelNLP

    all_events = [
        {
            "event_id": i,
            "type": "booking.created",
            "occurred_at": "06:10",
            "data": {"booking_id": f"B{i}", "guest": f"Guest {i}", "room_type": "single", "status": "confirmed"},
        }
        for i in range(1, 121)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/status"):
            return httpx.Response(200, json={"hotel_time": "06:15", "finished": False})
        if path.endswith("/rooms"):
            return httpx.Response(200, json={"hotel_time": "06:15", "rooms": []})
        if path.endswith("/bookings"):
            return httpx.Response(200, json={"hotel_time": "06:15", "bookings": []})
        if path.endswith("/events"):
            after = int(request.url.params.get("after", 0))
            # Return overlapping event on purpose when after > 0 to test dedup
            batch = [e for e in all_events if e["event_id"] >= max(1, after)][:50] if after > 0 else all_events[:50]
            nxt = batch[-1]["event_id"] if batch else after
            return httpx.Response(200, json={"hotel_time": "06:15", "events": batch, "next": nxt})
        return httpx.Response(404)

    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    client = HotelApiClient(
        base_url="https://example.test/api/hotel/v1",
        api_key="abc",
        rate_limiter=SlidingWindowRateLimiter(max_calls=1000, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.MockTransport(handler),
    )
    nlp = HotelNLP(UnifiedLLMClient(settings))
    engine = HotelEngine(settings, client, nlp, enable_desktop_notify=False)
    try:
        await engine.initialize()
        assert len(engine.state.bookings) == 120
        assert int(engine.state.event_cursor) == 120
    finally:
        await client.close()
        await nlp.llm.close()
