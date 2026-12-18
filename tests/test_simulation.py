from __future__ import annotations

import pytest
import httpx

from hotel_agent.api_client import HotelApiClient
from hotel_agent.config import Settings
from hotel_agent.engine import HotelEngine
from hotel_agent.llm_client import UnifiedLLMClient
from hotel_agent.mock_server import MockHotelServer, SimBooking, SimMessage
from hotel_agent.models import ROOM_TYPE_RANK
from hotel_agent.nlp import HotelNLP
from hotel_agent.rate_limiter import SlidingWindowRateLimiter


@pytest.mark.asyncio
async def test_full_hotel_day_simulation_scores_100(tmp_path) -> None:
    srv = MockHotelServer(api_key="test_key")

    # Overnight staying guests checking out at 10:00
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_STAY_1",
            guest="Overnight One",
            room_type="single",
            status="staying",
            room="101",
            checkout_minutes=10 * 60,
        )
    )
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_STAY_2",
            guest="Overnight Three",
            room_type="double",
            status="staying",
            room="303",
            checkout_minutes=14 * 60,  # Still on Floor 3 when burst pipe notice arrives at 12:00!
        )
    )

    # Upcoming bookings
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_ARR_1",
            guest="Alice Regular",
            room_type="single",
            arrival_minutes=10 * 60 + 30,
            comment="High floor please",
            suitability_check=lambda rm, _: rm.floor >= 3,
        )
    )
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_ARR_2",
            guest="Bob Wheelchair",
            room_type="single",
            step_free=True,
            arrival_minutes=11 * 60 + 30,
        )
    )
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_ARR_3",
            guest="Carol Couple",
            room_type="single",
            arrival_minutes=13 * 60,
            comment="Travelling with my partner, we need a double bed",
            suitability_check=lambda rm, _: ROOM_TYPE_RANK[rm.type] >= ROOM_TYPE_RANK["double"],
        )
    )
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_ARR_4",
            guest="Dave Friend",
            room_type="single",
            arrival_minutes=15 * 60,
            comment="Please put me on the same floor as Alice Regular",
            suitability_check=lambda rm, bks: (
                bks["B_ARR_1"].room is not None and rm.floor == int(bks["B_ARR_1"].room[0])
            ),
        )
    )
    # Pre-assigned booking with a bad system default on Floor 1 that gets cancelled later
    srv.add_initial_booking(
        SimBooking(
            booking_id="B_CANCEL",
            guest="Cancel Guy",
            room_type="single",
            arrival_minutes=16 * 60,
            room="102",
        )
    )

    # Schedule realistic day events
    srv.schedule_at(10 * 60, lambda: srv.trigger_checkout("B_STAY_1"))
    srv.schedule_at(10 * 60 + 30, lambda: srv.trigger_arrival("B_ARR_1"))
    srv.schedule_at(11 * 60 + 30, lambda: srv.trigger_arrival("B_ARR_2"))

    # New dynamic booking at 11:45 (when /bookings is stale!)
    def create_dynamic_booking() -> None:
        b = SimBooking(
            booking_id="B_DYN_SF",
            guest="Eve Urgent",
            room_type="family",
            step_free=True,
            arrival_minutes=13 * 60 + 30,
        )
        srv.bookings[b.booking_id] = b
        srv.emit_event(
            "booking.created",
            {
                "booking_id": b.booking_id,
                "guest": b.guest,
                "room_type": b.room_type,
                "step_free": True,
                "arrival_time": "13:30",
                "comment": "",
                "status": "confirmed",
            },
        )

    srv.schedule_at(11 * 60 + 45, create_dynamic_booking)

    # Cancel B_CANCEL at 12:15 (between hourly /bookings snapshots!)
    def cancel_b() -> None:
        b = srv.bookings["B_CANCEL"]
        b.status = "cancelled"
        b.room = None
        srv.emit_event("booking.cancelled", {"booking_id": "B_CANCEL"})

    srv.schedule_at(12 * 60 + 15, cancel_b)

    # Mid-day notice at 12:30: Floor 3 burst pipe, vacate Floor 3 & repair 303 by 15:00!
    def send_notice() -> None:
        srv.rooms["303"].repair_needed_at = srv.now
        srv.allowed_move_floors.add(3)
        for rnum, r in srv.rooms.items():
            if r.floor == 3:
                r.blocked = True
        srv.notice_deadline = 15 * 60
        srv.notice_check = lambda: (
            all(
                not (b.status == "staying" and b.room and b.room.startswith("3"))
                for b in srv.bookings.values()
            )
            and srv.rooms["303"].repair_needed_at is None,
            "Floor 3 must be vacated and room 303 repaired by 15:00",
        )
        srv.emit_event(
            "notice",
            {"text": "Water pipe burst on floor 3! Move all guests off floor 3 and repair room 303 by 15:00."},
        )

    srv.schedule_at(12 * 60 + 30, send_notice)

    # Arrivals at 13:00, 13:30, 15:00
    srv.schedule_at(13 * 60, lambda: srv.trigger_arrival("B_ARR_3"))
    srv.schedule_at(13 * 60 + 30, lambda: srv.trigger_arrival("B_DYN_SF"))
    srv.schedule_at(15 * 60, lambda: srv.trigger_arrival("B_ARR_4"))

    # Guest messages:
    # 1) Safety + Room problem + Refund
    def msg_safety() -> None:
        m = SimMessage(
            message_id="MSG_1",
            booking_id="B_ARR_3",
            text="The bathroom floor is flooded and there is broken glass, plus the door won't lock! I want a refund!",
            received_at=srv.now,
            expected_topics={"room_problem", "safety", "refund"},
            expected_escalate=True,
            is_safety=True,
        )
        srv.messages[m.message_id] = m
        b = srv.bookings["B_ARR_3"]
        if b.room:
            srv.rooms[b.room].repair_needed_at = srv.now
            srv.rooms[b.room].uninhabitable = True
        srv.emit_event("message.received", {"message_id": m.message_id, "booking_id": m.booking_id, "text": m.text})

    # 2) Question + Late arrival
    def msg_late() -> None:
        m = SimMessage(
            message_id="MSG_2",
            booking_id="B_ARR_4",
            text="My flight is delayed, I will be arriving late around 15:00. What time does reception close?",
            received_at=srv.now,
            expected_topics={"late_arrival", "question"},
            expected_escalate=False,
        )
        srv.messages[m.message_id] = m
        srv.emit_event("message.received", {"message_id": m.message_id, "booking_id": m.booking_id, "text": m.text})

    srv.schedule_at(13 * 60 + 15, msg_safety)
    srv.schedule_at(14 * 60, msg_late)
    srv.schedule_at(14 * 60 + 10, lambda: srv.trigger_checkout("B_STAY_2"))

    # Run full day from 06:00 to 22:00 in 5-hotel-minute ticks
    app = srv.build_app()
    transport = httpx.ASGITransport(app=app)
    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    api = HotelApiClient(
        base_url="http://mockhotel",
        api_key="test_key",
        rate_limiter=SlidingWindowRateLimiter(max_calls=10000, period_sec=1.0, min_spacing_sec=0.0),
        transport=transport,
    )
    nlp = HotelNLP(UnifiedLLMClient(settings))
    engine = HotelEngine(settings=settings, api=api, nlp=nlp, enable_desktop_notify=False)

    try:
        await engine.initialize(wait_for_day=False)
        while not srv.finished:
            srv.step_to(min(1320, srv.now + 5))
            await engine.run_single_tick()
    finally:
        await api.close()
        await nlp.llm.close()

    summary = srv.score_summary()
    assert summary["violations"] == [], f"Unexpected violations: {summary['violations']}"
    assert summary["total"] == 100
    assert len(srv.reply_calls) == len(set(srv.reply_calls)) == 2


@pytest.mark.asyncio
async def test_8_checkout_cleaning_burst_within_4h(tmp_path) -> None:
    srv = MockHotelServer(api_key="test_key")
    burst_rooms = ["101", "102", "201", "202", "301", "302", "401", "402"]
    for idx, rnum in enumerate(burst_rooms, start=1):
        bid = f"B_BURST_{idx}"
        srv.add_initial_booking(
            SimBooking(
                booking_id=bid,
                guest=f"Burst {idx}",
                room_type="single",
                status="staying",
                room=rnum,
                checkout_minutes=9 * 60,
            )
        )
        srv.schedule_at(9 * 60, lambda b_id=bid: srv.trigger_checkout(b_id))

    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    api = HotelApiClient(
        "http://mockhotel",
        "test_key",
        rate_limiter=SlidingWindowRateLimiter(max_calls=10000, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.ASGITransport(app=srv.build_app()),
    )
    nlp = HotelNLP(UnifiedLLMClient(settings))
    engine = HotelEngine(settings=settings, api=api, nlp=nlp, enable_desktop_notify=False)
    try:
        await engine.initialize()
        while not srv.finished:
            srv.step_to(min(1320, srv.now + 5))
            await engine.run_single_tick()
    finally:
        await api.close()
        await nlp.llm.close()

    assert srv.cleaning_misses == 0
    assert srv.violations == []
    assert all(srv.rooms[r].clean for r in burst_rooms)


@pytest.mark.asyncio
async def test_multi_repair_queue_and_arriving_wait_for_cleaner(tmp_path) -> None:
    srv = MockHotelServer(api_key="test_key")
    # Occupy all rooms except 201 (which is dirty and takes 30m to clean from 09:40 -> 10:10)
    for fl in (1, 2, 3, 4):
        for i in (1, 2, 3, 4, 5):
            r = f"{fl}0{i}"
            if r != "201":
                srv.add_initial_booking(
                    SimBooking(
                        booking_id=f"B_OCC_{r}",
                        guest=f"Stay {r}",
                        room_type="family" if i == 5 else ("double" if i in (3, 4) else "single"),
                        status="staying",
                        room=r,
                        checkout_minutes=20 * 60,
                    )
                )
    srv.rooms["201"].clean = False
    srv.rooms["201"].dirty_since = 9 * 60 + 40
    srv.now = 9 * 60 + 40

    # Guest arrives at 09:50 (20m before 201 finishes cleaning at 10:10 -> must NOT walk out at 30m!)
    srv.add_initial_booking(
        SimBooking(booking_id="B_WAIT", guest="Patient Guest", room_type="single", arrival_minutes=9 * 60 + 50)
    )
    srv.schedule_at(9 * 60 + 50, lambda: srv.trigger_arrival("B_WAIT"))

    # Two concurrent broken rooms reported at 10:15 (both single repairs, 45m each -> finishes by 11:45 < 12:15 2h SLA)
    def report_two_repairs() -> None:
        m1 = SimMessage(
            message_id="M_NORM",
            booking_id="B_OCC_301",
            text="The lamp is broken in room 301.",
            received_at=srv.now,
            expected_topics={"room_problem"},
            expected_escalate=False,
        )
        m2 = SimMessage(
            message_id="M_SAFE",
            booking_id="B_OCC_401",
            text="There are sparks from a loose socket in room 401!",
            received_at=srv.now,
            expected_topics={"room_problem", "safety"},
            expected_escalate=True,
            is_safety=True,
        )
        srv.messages["M_NORM"] = m1
        srv.messages["M_SAFE"] = m2
        srv.rooms["301"].repair_needed_at = srv.now
        srv.rooms["401"].repair_needed_at = srv.now
        srv.emit_event("message.received", {"message_id": m1.message_id, "booking_id": m1.booking_id, "text": m1.text})
        srv.emit_event("message.received", {"message_id": m2.message_id, "booking_id": m2.booking_id, "text": m2.text})

    srv.schedule_at(10 * 60 + 15, report_two_repairs)

    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    api = HotelApiClient(
        "http://mockhotel",
        "test_key",
        rate_limiter=SlidingWindowRateLimiter(max_calls=10000, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.ASGITransport(app=srv.build_app()),
    )
    nlp = HotelNLP(UnifiedLLMClient(settings))
    engine = HotelEngine(settings=settings, api=api, nlp=nlp, enable_desktop_notify=False)
    try:
        await engine.initialize()
        while not srv.finished:
            srv.step_to(min(1320, srv.now + 5))
            await engine.run_single_tick()
    finally:
        await api.close()
        await nlp.llm.close()

    assert srv.walkouts == 0
    assert srv.repair_misses == 0
    assert srv.message_misses == 0
    assert srv.violations == []
    assert srv.bookings["B_WAIT"].status == "staying"
    assert srv.bookings["B_WAIT"].room == "201"
    # Safety message prioritized ahead of normal message and safety repair dispatched first!
    assert srv.reply_calls[0] == "M_SAFE"
    assert srv.repair_calls[0] == "401"
    assert "301" in srv.repair_calls


@pytest.mark.asyncio
async def test_engine_run_loop_nonblocking_with_slow_llm_and_restart_resume(tmp_path) -> None:
    import asyncio
    import time

    srv = MockHotelServer(api_key="test_key")
    srv.add_initial_booking(
        SimBooking(booking_id="B_SLOW_1", guest="Early Bird", room_type="single", arrival_minutes=6 * 60 + 10)
    )

    # Slow LLM transport (delays 1.5s per LLM call)
    async def slow_llm_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.5)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"topics":["question"],"escalate":false,"needs_repair":false,"should_move_guest":false,"reply_text":"Reception is open 06:00-22:00."}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="dummy",
        llm_timeout_sec=3.0,
        event_poll_interval_sec=0.05,
        rooms_poll_interval_sec=0.1,
        bookings_poll_interval_sec=1.0,
        status_poll_interval_sec=0.2,
        state_dir=tmp_path / "state",
        log_dir=tmp_path / "logs",
    )
    api1 = HotelApiClient(
        "http://mockhotel",
        "test_key",
        rate_limiter=SlidingWindowRateLimiter(max_calls=1000, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.ASGITransport(app=srv.build_app()),
    )
    llm1 = UnifiedLLMClient(settings, transport=httpx.AsyncMockTransport(slow_llm_handler) if hasattr(httpx, "AsyncMockTransport") else httpx.MockTransport(slow_llm_handler))
    engine1 = HotelEngine(settings=settings, api=api1, nlp=HotelNLP(llm1), enable_desktop_notify=False)

    # Emit a message that triggers the slow LLM AND immediately trigger guest arrival!
    srv.step_to(6 * 60 + 5)
    m = SimMessage(
        message_id="M_SLOW",
        booking_id="B_SLOW_1",
        text="What time is check-out?",
        received_at=srv.now,
        expected_topics={"question"},
        expected_escalate=False,
    )
    srv.messages[m.message_id] = m
    srv.emit_event("message.received", {"message_id": m.message_id, "booking_id": m.booking_id, "text": m.text})
    srv.trigger_arrival("B_SLOW_1")

    run_task = asyncio.create_task(engine1.run())
    # Wait up to 0.8s (LESS than the 1.5s slow LLM!) -> arriving guest MUST already be assigned!
    t0 = time.monotonic()
    assigned_quickly = False
    while time.monotonic() - t0 < 0.85:
        if srv.bookings["B_SLOW_1"].status == "staying":
            assigned_quickly = True
            break
        await asyncio.sleep(0.05)
    assert assigned_quickly is True, "Slow LLM blocked the critical arrival assignment loop!"

    # Wait for slow LLM reply to complete cleanly, then stop engine1 (simulate restart)
    t1 = time.monotonic()
    while not m.replied and time.monotonic() - t1 < 3.0:
        await asyncio.sleep(0.05)
    assert m.replied is True
    engine1.stop()
    await asyncio.wait_for(run_task, timeout=3.0)
    await api1.close()
    await llm1.close()

    # Restart with engine2 on the same state_dir -> must restore snapshot and NOT duplicate /reply!
    srv.step_to(6 * 60 + 20)
    api2 = HotelApiClient(
        "http://mockhotel",
        "test_key",
        rate_limiter=SlidingWindowRateLimiter(max_calls=1000, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.ASGITransport(app=srv.build_app()),
    )
    llm2 = UnifiedLLMClient(Settings(llm_provider="none"))
    engine2 = HotelEngine(settings=settings, api=api2, nlp=HotelNLP(llm2), enable_desktop_notify=False)
    try:
        await engine2.initialize(fresh=False)
        assert "M_SLOW" in engine2.state.replied_message_ids
        assert engine2.state.bookings["B_SLOW_1"].status.value == "staying"
        assert srv.reply_calls.count("M_SLOW") == 1
    finally:
        await api2.close()
        await llm2.close()


@pytest.mark.asyncio
async def test_time_windowed_notice_expires_automatically(tmp_path) -> None:
    srv = MockHotelServer(api_key="test_key")
    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    api = HotelApiClient(
        "http://mockhotel",
        "test_key",
        rate_limiter=SlidingWindowRateLimiter(max_calls=10000, period_sec=1.0, min_spacing_sec=0.0),
        transport=httpx.ASGITransport(app=srv.build_app()),
    )
    nlp = HotelNLP(UnifiedLLMClient(settings))
    engine = HotelEngine(settings=settings, api=api, nlp=nlp, enable_desktop_notify=False)
    try:
        await engine.initialize()
        srv.step_to(13 * 60)
        srv.emit_event("notice", {"text": "Floor 2 is closed for maintenance from 13:00 to 15:00."})
        await engine.run_single_tick()
        assert 2 in engine.state.constraints.blocked_floors
        assert engine.state.rooms["201"].blocked_by_notice is True

        srv.step_to(15 * 60 + 5)
        await engine.run_single_tick()
        assert 2 not in engine.state.constraints.blocked_floors
        assert engine.state.rooms["201"].blocked_by_notice is False
    finally:
        await api.close()
        await nlp.llm.close()
