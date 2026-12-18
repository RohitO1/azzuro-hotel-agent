from __future__ import annotations

import pytest

from hotel_agent.config import Settings
from hotel_agent.models import (
    BookingState,
    CommentRequirements,
    NormalizedStatus,
    NoticeActionPlan,
    NoticeRecord,
    RoomState,
    infer_floor_from_number,
    infer_room_type_from_number,
)
from hotel_agent.scheduler import HotelScheduler
from hotel_agent.state_store import StateStore


def build_clean_hotel() -> StateStore:
    state = StateStore()
    state.hotel_minutes = 600  # 10:00
    state.hotel_time = "10:00"
    for fl in (1, 2, 3, 4):
        for i in (1, 2, 3, 4, 5):
            r = f"{fl}0{i}"
            state.rooms[r] = RoomState(
                room=r,
                raw_room=int(r),
                floor=fl,
                type=infer_room_type_from_number(r),
                clean=True,
            )
    return state


def test_preserves_floor1_for_future_step_free_guest() -> None:
    state = build_clean_hotel()
    # Occupy all floor 2/3/4 singles so only floor 1 singles + floor 2 doubles remain
    for r in ("201", "202", "301", "302", "401", "402"):
        state.rooms[r].occupied_by = f"X_{r}"

    # Arrived non-step-free single guest waiting now
    b_now = BookingState(
        booking_id="B_NOW",
        guest="Regular Guest",
        room_type="single",
        step_free=False,
        status=NormalizedStatus.ARRIVED_WAITING,
        arrived_at=600,
    )
    # Future step-free single arriving at 14:00
    b_future = BookingState(
        booking_id="B_SF",
        guest="Wheelchair Guest",
        room_type="single",
        step_free=True,
        status=NormalizedStatus.CONFIRMED,
        arrival_minutes=14 * 60,
    )
    state.bookings["B_NOW"] = b_now
    state.bookings["B_SF"] = b_future

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    assigned = dict((bid, rm) for bid, rm, _ in actions.assignments)
    assert "B_NOW" in assigned
    # Should upgrade to Floor 2 double (cost 1200) instead of stealing Floor 1 (cost 4000)!
    assert infer_floor_from_number(assigned["B_NOW"]) != 1


def test_adjacent_companion_rooms_placed_together() -> None:
    state = build_clean_hotel()
    # Occupy 402..405 so Floor 4 only has 401 free (cannot fit pair!)
    for r in ("402", "403", "404", "405"):
        state.rooms[r].occupied_by = f"X_{r}"

    b1 = BookingState(
        booking_id="B1",
        guest="Jane Doe",
        room_type="single",
        status=NormalizedStatus.STAYING,
        room="201",
    )
    state.rooms["201"].occupied_by = "B1"
    b2 = BookingState(
        booking_id="B2",
        guest="John Doe",
        room_type="single",
        status=NormalizedStatus.ARRIVED_WAITING,
        arrived_at=600,
        comment_reqs=CommentRequirements(near_guest_or_booking=["B1"]),
    )
    state.bookings["B1"] = b1
    state.bookings["B2"] = b2

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    assigned = {bid: rm for bid, rm, _ in actions.assignments}
    assert assigned["B2"] == "202"


def test_cleaners_max_2_never_in_occupied_and_prioritize_waiting() -> None:
    state = build_clean_hotel()
    # Dirty rooms: 101 (dirty since 06:30), 201 (dirty since 09:50), 301 (occupied + dirty flag edge!)
    state.rooms["101"].clean = False
    state.rooms["101"].dirty_since = 390
    state.rooms["201"].clean = False
    state.rooms["201"].dirty_since = 590
    state.rooms["301"].clean = False
    state.rooms["301"].occupied_by = "B_STAY"
    state.rooms["303"].clean = False
    state.rooms["303"].dirty_since = 500
    state.bookings["B_STAY"] = BookingState(
        booking_id="B_STAY", guest="Stay", room_type="single", status=NormalizedStatus.STAYING, room="301"
    )

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    cleaned = [rm for rm, _ in actions.cleans]
    assert len(cleaned) == 2
    assert "301" not in cleaned
    # 101 has oldest dirty_since AND Floor 1 scarcity, 303 older than 201
    assert "101" in cleaned


def test_notice_forces_staying_guests_to_move_off_vacated_floor() -> None:
    state = build_clean_hotel()
    b_stay = BookingState(
        booking_id="B302",
        guest="Floor 3 Guest",
        room_type="single",
        status=NormalizedStatus.STAYING,
        room="302",
    )
    state.bookings["B302"] = b_stay
    state.rooms["302"].occupied_by = "B302"

    notice = NoticeRecord(notice_id="N1", text="Water shutoff on floor 3!", received_at=600)
    plan = NoticeActionPlan(summary="Vacate floor 3", vacate_floors=[3], blocked_floors=[3])
    state.apply_notice_plan(notice, plan)

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    assigned = {bid: rm for bid, rm, _ in actions.assignments}
    assert "B302" in assigned
    assert infer_floor_from_number(assigned["B302"]) != 3


def test_swaps_unarrived_floor1_preassignment_for_waiting_step_free_guest() -> None:
    state = build_clean_hotel()
    # Occupy 101..104 so only 105 is left on Floor 1, and suppose an unarrived non-step-free guest pre-holds 105
    for r in ("101", "102", "103", "104"):
        state.rooms[r].occupied_by = f"X_{r}"

    b_holder = BookingState(
        booking_id="B_HOLD",
        guest="Preassigned Family",
        room_type="family",
        step_free=False,
        status=NormalizedStatus.CONFIRMED,
        room="105",
        arrival_minutes=18 * 60,
    )
    b_wait_sf = BookingState(
        booking_id="B_SF_NOW",
        guest="Step Free Waiting",
        room_type="family",
        step_free=True,
        status=NormalizedStatus.ARRIVED_WAITING,
        arrived_at=600,
    )
    state.bookings["B_HOLD"] = b_holder
    state.bookings["B_SF_NOW"] = b_wait_sf

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    assigned = {bid: rm for bid, rm, _ in actions.assignments}
    assert assigned["B_SF_NOW"] == "105"
    assert assigned["B_HOLD"] in {"205", "305", "405"}


def test_stale_hourly_bookings_never_clobber_events() -> None:
    state = build_clean_hotel()
    state.apply_event(
        {
            "event_id": 1,
            "type": "booking.created",
            "occurred_at": "08:00",
            "data": {"booking_id": "B9", "guest": "New Guest", "room_type": "single", "status": "confirmed"},
        }
    )
    state.apply_event({"event_id": 2, "type": "booking.cancelled", "occurred_at": "08:15", "data": {"booking_id": "B9"}})

    # Stale hourly snapshot still reports B9 as confirmed
    stale = BookingState(booking_id="B9", guest="New Guest", room_type="single", status=NormalizedStatus.CONFIRMED)
    state.merge_hourly_bookings([stale])
    assert state.bookings["B9"].status == NormalizedStatus.CANCELLED


def test_never_assigns_smaller_room_and_validates_strictly() -> None:
    state = build_clean_hotel()
    # Occupy every double & family room so only singles remain
    for fl in (1, 2, 3, 4):
        for i in (3, 4, 5):
            r = f"{fl}0{i}"
            state.rooms[r].occupied_by = f"X_{r}"

    b_fam = BookingState(
        booking_id="B_FAM",
        guest="Family Guest",
        room_type="family",
        status=NormalizedStatus.ARRIVED_WAITING,
        arrived_at=600,
    )
    state.bookings["B_FAM"] = b_fam

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    assert actions.assignments == []

    # Direct validator also rejects smaller room, dirty room, cleaner inside, and non-floor-1 step_free
    ok, _ = state.validate_assignment(b_fam, state.rooms["201"])
    assert ok is False

    b_sf = BookingState(booking_id="B_SF", guest="SF", room_type="single", step_free=True)
    assert state.validate_assignment(b_sf, state.rooms["201"])[0] is False
    state.rooms["101"].cleaner_inside = True
    assert state.validate_assignment(b_sf, state.rooms["101"])[0] is False
    state.rooms["101"].cleaner_inside = False
    state.rooms["101"].clean = False
    assert state.validate_assignment(b_sf, state.rooms["101"])[0] is False
    state.rooms["101"].clean = True
    assert state.validate_assignment(b_sf, state.rooms["101"])[0] is True


def test_staying_guest_not_moved_for_soft_comment_but_moved_on_booking_changed_step_free() -> None:
    state = build_clean_hotel()
    b = BookingState(
        booking_id="B1",
        guest="Overnight",
        room_type="single",
        status=NormalizedStatus.STAYING,
        room="201",
        comment="High floor please",
        comment_reqs=CommentRequirements(required_floors=[4], prefer_high_floor=True),
    )
    state.bookings["B1"] = b
    state.rooms["201"].occupied_by = "B1"

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    # Must NOT move an already-staying guest without a genuine hard reason!
    assert actions.assignments == []

    # Now booking.changed arrives flipping step_free=True mid-stay!
    state.apply_event(
        {
            "event_id": 10,
            "type": "booking.changed",
            "occurred_at": "09:00",
            "data": {"booking_id": "B1", "step_free": True},
        }
    )
    actions2 = sched.plan_actions(state)
    assigned = {bid: rm for bid, rm, _ in actions2.assignments}
    assert "B1" in assigned
    assert infer_floor_from_number(assigned["B1"]) == 1


def test_away_from_guest_and_companion_created_later() -> None:
    state = build_clean_hotel()
    # Guest A books first mentioning "next to Guest B" before Guest B is created
    state.apply_event(
        {
            "event_id": 1,
            "type": "booking.created",
            "occurred_at": "07:00",
            "data": {
                "booking_id": "BA",
                "guest": "Guest Alpha",
                "room_type": "single",
                "comment": "Please put me next to Guest Beta",
                "arrival_time": "12:00",
            },
        }
    )
    state.pending_comment_bookings.clear()

    # Later Guest Beta is created -> BA gets re-queued for comment companion matching!
    state.apply_event(
        {
            "event_id": 2,
            "type": "booking.created",
            "occurred_at": "08:00",
            "data": {
                "booking_id": "BB",
                "guest": "Guest Beta",
                "room_type": "single",
                "arrival_time": "12:00",
            },
        }
    )
    assert "BA" in state.pending_comment_bookings

    # Also test away_from_guest_or_booking
    b_stay = BookingState(booking_id="B_NOISY", guest="Loud Band", room_type="single", status=NormalizedStatus.STAYING, room="201")
    state.rooms["201"].occupied_by = "B_NOISY"
    b_away = BookingState(
        booking_id="B_AWAY",
        guest="Quiet Guest",
        room_type="single",
        status=NormalizedStatus.ARRIVED_WAITING,
        arrived_at=600,
        comment_reqs=CommentRequirements(away_from_guest_or_booking=["B_NOISY"]),
    )
    state.bookings["B_NOISY"] = b_stay
    state.bookings["B_AWAY"] = b_away

    sched = HotelScheduler(Settings())
    actions = sched.plan_actions(state)
    assigned = {bid: rm for bid, rm, _ in actions.assignments}
    assert infer_floor_from_number(assigned["B_AWAY"]) != 2


def test_preassigned_room_rechecked_on_guest_arrived_if_broken() -> None:
    state = build_clean_hotel()
    b = BookingState(
        booking_id="B_PRE",
        guest="Pre Assigned",
        room_type="single",
        status=NormalizedStatus.CONFIRMED,
        room="201",
    )
    state.bookings["B_PRE"] = b
    state.rooms["201"].needs_repair = True

    state.apply_event({"event_id": 5, "type": "guest.arrived", "occurred_at": "10:00", "data": {"booking_id": "B_PRE"}})
    # Must enter ARRIVED_WAITING instead of silently checking into broken room 201!
    assert state.bookings["B_PRE"].status == NormalizedStatus.ARRIVED_WAITING

