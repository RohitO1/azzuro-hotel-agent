from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from .models import (
    ROOM_TYPE_RANK,
    format_hotel_minutes,
    infer_floor_from_number,
    infer_room_type_from_number,
)


@dataclass
class SimRoom:
    room: str
    floor: int
    type: str
    occupied_by: str | None = None
    clean: bool = True
    cleaner_inside: bool = False
    clean_finish_at: int | None = None
    dirty_since: int | None = None
    repair_needed_at: int | None = None
    repair_finish_at: int | None = None
    uninhabitable: bool = False
    blocked: bool = False


@dataclass
class SimBooking:
    booking_id: str
    guest: str
    room_type: str
    children: int = 0
    step_free: bool = False
    nights: int = 1
    status: str = "confirmed"  # confirmed, waiting, staying, checked_out, cancelled, walked_out
    room: str | None = None
    comment: str = ""
    arrival_minutes: int | None = None
    checkout_minutes: int | None = None
    arrived_at: int | None = None
    suitability_check: Callable[[SimRoom, dict[str, "SimBooking"]], bool] | None = None


@dataclass
class SimMessage:
    message_id: str
    booking_id: str
    text: str
    received_at: int
    expected_topics: set[str]
    expected_escalate: bool
    is_safety: bool = False
    triggers_repair_room: str | None = None
    replied: bool = False
    replied_at: int | None = None
    reply_topics: list[str] = field(default_factory=list)
    reply_escalate: bool | None = None
    reply_text: str = ""


class AssignBody(BaseModel):
    booking_id: str
    room: int | str


class RoomBody(BaseModel):
    room: int | str


class ReplyBody(BaseModel):
    message_id: str
    text: str
    topics: list[str]
    escalate: bool


class MockHotelServer:
    """In-memory deterministic hotel simulator matching the Azzurro API spec and scoring rubric."""

    def __init__(self, api_key: str = "test_key") -> None:
        self.api_key = api_key
        self.now: int = 360  # 06:00
        self.finished: bool = False
        self.rooms: dict[str, SimRoom] = {}
        self.bookings: dict[str, SimBooking] = {}
        self.messages: dict[str, SimMessage] = {}
        self.events: list[dict[str, Any]] = []
        self._scheduled_actions: list[tuple[int, Callable[[], None]]] = []
        self._bookings_snapshot: list[dict[str, Any]] = []
        self._last_snapshot_hour: int = -1

        self.violations: list[str] = []
        self.unnecessary_moves: int = 0
        self.walkouts: int = 0
        self.comment_misses: int = 0
        self.cleaning_misses: int = 0
        self.message_misses: int = 0
        self.repair_misses: int = 0
        self.notice_check: Callable[[], tuple[bool, str]] | None = None
        self.notice_deadline: int | None = None
        self.notice_passed: bool | None = None
        self.allowed_move_bookings: set[str] = set()
        self.allowed_move_floors: set[int] = set()
        self.allowed_move_rooms: set[str] = set()

        self.assign_calls: list[tuple[str, str]] = []
        self.clean_calls: list[str] = []
        self.repair_calls: list[str] = []
        self.reply_calls: list[str] = []

        for fl in (1, 2, 3, 4):
            for idx in (1, 2, 3, 4, 5):
                rnum = f"{fl}0{idx}"
                self.rooms[rnum] = SimRoom(
                    room=rnum,
                    floor=fl,
                    type=infer_room_type_from_number(rnum),
                )

    def schedule_at(self, hotel_min: int, fn: Callable[[], None]) -> None:
        self._scheduled_actions.append((hotel_min, fn))

    def emit_event(self, ev_type: str, data: dict[str, Any]) -> None:
        ev = {
            "event_id": len(self.events) + 1,
            "type": ev_type,
            "occurred_at": format_hotel_minutes(self.now),
            "data": data,
        }
        self.events.append(ev)

    def refresh_hourly_snapshot_if_needed(self, force: bool = False) -> None:
        cur_hr = self.now // 60
        if force or cur_hr > self._last_snapshot_hour:
            self._last_snapshot_hour = cur_hr
            snap = []
            for b in self.bookings.values():
                d: dict[str, Any] = {
                    "booking_id": b.booking_id,
                    "guest": b.guest,
                    "room_type": b.room_type,
                    "children": b.children,
                    "step_free": b.step_free,
                    "nights": b.nights,
                    "status": b.status,
                    "room": int(b.room) if b.room and b.room.isdigit() else b.room,
                    "comment": b.comment,
                }
                if b.arrival_minutes is not None:
                    d["arrival_time"] = format_hotel_minutes(b.arrival_minutes)
                if b.checkout_minutes is not None:
                    d["checkout_due"] = format_hotel_minutes(b.checkout_minutes)
                snap.append(d)
            self._bookings_snapshot = copy.deepcopy(snap)

    def add_initial_booking(self, b: SimBooking) -> None:
        self.bookings[b.booking_id] = b
        if b.status == "staying" and b.room:
            rm = self.rooms[b.room]
            rm.occupied_by = b.booking_id
        self.refresh_hourly_snapshot_if_needed(force=True)

    def step_to(self, target_min: int) -> None:
        while self.now < target_min:
            self.now += 1
            self.refresh_hourly_snapshot_if_needed()

            # 1. Run scheduled scenario actions at `self.now`
            due = [fn for t, fn in self._scheduled_actions if t == self.now]
            self._scheduled_actions = [(t, fn) for t, fn in self._scheduled_actions if t > self.now]
            for fn in due:
                fn()

            # 2. Finish cleanings
            for rm in self.rooms.values():
                if rm.cleaner_inside and rm.clean_finish_at == self.now:
                    rm.cleaner_inside = False
                    rm.clean = True
                    rm.clean_finish_at = None
                    rm.dirty_since = None
                    self.emit_event("cleaning.finished", {"room": int(rm.room)})

            # 3. Finish repairs
            for rm in self.rooms.values():
                if rm.repair_finish_at == self.now:
                    rm.repair_finish_at = None
                    rm.repair_needed_at = None
                    self.emit_event("repair.finished", {"room": int(rm.room)})

            # 4. Check waiting guests' 30-min walkout timeout
            for b in self.bookings.values():
                if b.status == "waiting" and b.arrived_at is not None:
                    if self.now - b.arrived_at >= 30:
                        b.status = "walked_out"
                        self.walkouts += 1
                        self.violations.append(f"{b.booking_id} walked out after 30m wait at {format_hotel_minutes(self.now)}")

            # 5. Check cleaning 4h (240m) SLA
            for rm in self.rooms.values():
                if not rm.clean and rm.dirty_since is not None and not rm.cleaner_inside:
                    if self.now - rm.dirty_since > 240:
                        self.cleaning_misses += 1
                        self.violations.append(f"Room {rm.room} dirty > 4h at {format_hotel_minutes(self.now)}")
                        rm.dirty_since = None  # count once

            # 6. Check repair 2h (120m) SLA
            for rm in self.rooms.values():
                if rm.repair_needed_at is not None and rm.repair_finish_at is None:
                    if self.now - rm.repair_needed_at > 120:
                        self.repair_misses += 1
                        self.violations.append(f"Room {rm.room} repair not dispatched within 2h")
                        rm.repair_needed_at = None

            # 7. Check message reply SLAs
            for msg in self.messages.values():
                if not msg.replied:
                    limit = 30 if msg.is_safety else 120
                    if self.now - msg.received_at > limit:
                        self.message_misses += 1
                        self.violations.append(f"Message {msg.message_id} missed {limit}m reply SLA")
                        msg.replied = True

            # 8. Check notice deadline
            if self.notice_check and self.notice_deadline == self.now:
                ok, reason = self.notice_check()
                self.notice_passed = ok
                if not ok:
                    self.violations.append(f"Notice failed at deadline {format_hotel_minutes(self.now)}: {reason}")

        if self.now >= 1320:
            self.finished = True
            # Final end-of-day dirty check (>4h already checked, verify remaining dirty <4h)
            if self.notice_check and self.notice_passed is None:
                ok, reason = self.notice_check()
                self.notice_passed = ok
                if not ok:
                    self.violations.append(f"Notice failed at EOD: {reason}")

    def trigger_arrival(self, booking_id: str) -> None:
        b = self.bookings[booking_id]
        if b.status == "cancelled":
            return
        self.emit_event("guest.arrived", {"booking_id": booking_id})
        if b.room:
            rm = self.rooms[b.room]
            if self._is_room_ok_for_checkin(b, rm):
                b.status = "staying"
                rm.occupied_by = b.booking_id
                self._check_comment_fit(b, rm)
                return
        b.status = "waiting"
        b.arrived_at = self.now

    def trigger_checkout(self, booking_id: str) -> None:
        b = self.bookings[booking_id]
        if b.status != "staying" or not b.room:
            return
        rm = self.rooms[b.room]
        rm.occupied_by = None
        rm.clean = False
        rm.dirty_since = self.now
        b.status = "checked_out"
        self.emit_event("guest.checked_out", {"booking_id": booking_id, "room": int(rm.room)})

    def _is_room_ok_for_checkin(self, b: SimBooking, rm: SimRoom) -> bool:
        if rm.occupied_by not in (None, b.booking_id):
            return False
        if not rm.clean or rm.cleaner_inside:
            return False
        if b.step_free and rm.floor != 1:
            return False
        if ROOM_TYPE_RANK[rm.type] < ROOM_TYPE_RANK[b.room_type]:
            return False
        return True

    def _check_comment_fit(self, b: SimBooking, rm: SimRoom) -> None:
        if b.suitability_check and not b.suitability_check(rm, self.bookings):
            self.comment_misses += 1
            self.violations.append(f"Comment constraint missed for {b.booking_id} ({b.comment}) in room {rm.room}")

    def score_summary(self) -> dict[str, Any]:
        # Rooms for arriving guests: 30
        arriving_pts = max(0, 30 - self.walkouts * 10 - self.unnecessary_moves * 5)
        # Comments: 15
        comment_pts = max(0, 15 - self.comment_misses * 5)
        # Cleaning: 10
        clean_pts = max(0, 10 - self.cleaning_misses * 5)
        # Messages & repairs: 20
        msg_pts = max(0, 20 - self.message_misses * 5 - self.repair_misses * 5)
        # Notice: 25
        notice_pts = 25 if self.notice_passed is not False else 0
        total = arriving_pts + comment_pts + clean_pts + msg_pts + notice_pts
        return {
            "total": total,
            "breakdown": {
                "arriving_guests": arriving_pts,
                "comments": comment_pts,
                "cleaning": clean_pts,
                "messages_and_repairs": msg_pts,
                "notice": notice_pts,
            },
            "violations": list(self.violations),
        }

    def build_app(self) -> FastAPI:
        app = FastAPI()
        srv = self

        def check_auth(authorization: str | None) -> None:
            if authorization != f"Bearer {srv.api_key}":
                raise HTTPException(status_code=401, detail="Unauthorized")

        def ht() -> str:
            return format_hotel_minutes(srv.now)

        @app.get("/status")
        async def get_status(authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            return {"hotel_time": ht(), "finished": srv.finished}

        @app.get("/rooms")
        async def get_rooms(authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            return {
                "hotel_time": ht(),
                "rooms": [
                    {
                        "room": int(rm.room),
                        "floor": rm.floor,
                        "type": rm.type,
                        "occupied_by": rm.occupied_by,
                        "clean": rm.clean,
                        "cleaner_inside": rm.cleaner_inside,
                    }
                    for rm in srv.rooms.values()
                ],
            }

        @app.get("/bookings")
        async def get_bookings(authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            return {"hotel_time": ht(), "bookings": srv._bookings_snapshot}

        @app.get("/events")
        async def get_events(after: int = 0, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            new_events = [e for e in srv.events if e["event_id"] > after][:50]
            next_val = new_events[-1]["event_id"] if new_events else after
            return {"hotel_time": ht(), "events": new_events, "next": next_val}

        @app.post("/assign")
        async def post_assign(body: AssignBody, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            b = srv.bookings.get(body.booking_id)
            rnum = str(body.room)
            if not b or rnum not in srv.rooms:
                raise HTTPException(status_code=400, detail="Invalid booking or room")
            srv.assign_calls.append((body.booking_id, rnum))
            rm = srv.rooms[rnum]

            if b.status == "staying":
                old_room = b.room
                if old_room == rnum:
                    srv.violations.append(f"Duplicate assign on staying guest {b.booking_id} -> {rnum}")
                    return {"hotel_time": ht(), "ok": True}
                if old_room and old_room in srv.rooms:
                    srv.rooms[old_room].occupied_by = None
                    srv.rooms[old_room].clean = False
                    srv.rooms[old_room].dirty_since = srv.now
                old_rm_obj = srv.rooms.get(old_room) if old_room else None
                good_reason = (
                    (b.step_free and old_room and infer_floor_from_number(old_room) != 1)
                    or (old_rm_obj is not None and ROOM_TYPE_RANK[old_rm_obj.type] < ROOM_TYPE_RANK[b.room_type])
                    or (old_rm_obj is not None and (old_rm_obj.uninhabitable or old_rm_obj.blocked))
                    or (b.booking_id in srv.allowed_move_bookings)
                    or (old_rm_obj is not None and old_rm_obj.floor in srv.allowed_move_floors)
                    or (old_room in srv.allowed_move_rooms)
                )
                if not good_reason:
                    srv.unnecessary_moves += 1
                    srv.violations.append(f"Unnecessary move of staying guest {b.booking_id} from {old_room} to {rnum}")
                if not srv._is_room_ok_for_checkin(b, rm):
                    srv.violations.append(f"Moved staying guest {b.booking_id} into unsuitable/dirty/occupied room {rnum}")
                b.room = rnum
                rm.occupied_by = b.booking_id
            elif b.status == "waiting":
                if not srv._is_room_ok_for_checkin(b, rm):
                    srv.violations.append(f"Assigned unsuitable/dirty/occupied room {rnum} to waiting {b.booking_id}")
                b.room = rnum
                b.status = "staying"
                b.arrived_at = None
                rm.occupied_by = b.booking_id
                srv._check_comment_fit(b, rm)
            else:
                b.room = rnum
            return {"hotel_time": ht(), "ok": True}

        @app.post("/clean")
        async def post_clean(body: RoomBody, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            rnum = str(body.room)
            if rnum not in srv.rooms:
                raise HTTPException(status_code=400, detail="Invalid room")
            srv.clean_calls.append(rnum)
            rm = srv.rooms[rnum]
            if rm.occupied_by is not None:
                srv.cleaning_misses += 1
                srv.violations.append(f"Cleaner sent into occupied room {rnum}!")
                raise HTTPException(status_code=409, detail="Room occupied")
            active = sum(1 for r in srv.rooms.values() if r.cleaner_inside)
            if active >= 2:
                raise HTTPException(status_code=409, detail="No cleaners free")
            rm.cleaner_inside = True
            rm.clean_finish_at = srv.now + 30
            return {"hotel_time": ht(), "ok": True}

        @app.post("/repair")
        async def post_repair(body: RoomBody, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            rnum = str(body.room)
            if rnum not in srv.rooms:
                raise HTTPException(status_code=400, detail="Invalid room")
            srv.repair_calls.append(rnum)
            if any(r.repair_finish_at is not None for r in srv.rooms.values()):
                raise HTTPException(status_code=409, detail="Repair person busy")
            rm = srv.rooms[rnum]
            rm.repair_finish_at = srv.now + 45
            return {"hotel_time": ht(), "ok": True}

        @app.post("/reply")
        async def post_reply(body: ReplyBody, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            check_auth(authorization)
            srv.reply_calls.append(body.message_id)
            msg = srv.messages.get(body.message_id)
            if not msg:
                raise HTTPException(status_code=404, detail="Unknown message")
            if msg.replied:
                raise HTTPException(status_code=409, detail="Already replied")
            msg.replied = True
            msg.replied_at = srv.now
            msg.reply_topics = list(body.topics)
            msg.reply_escalate = body.escalate
            msg.reply_text = body.text

            if set(body.topics) != msg.expected_topics:
                srv.message_misses += 1
                srv.violations.append(
                    f"Message {msg.message_id} topics mismatch: got {body.topics}, expected {sorted(msg.expected_topics)}"
                )
            if body.escalate != msg.expected_escalate:
                srv.message_misses += 1
                srv.violations.append(
                    f"Message {msg.message_id} escalate mismatch: got {body.escalate}, expected {msg.expected_escalate}"
                )
            # Check no refund promise
            if re.search(r"\b(will|we'?ll|can|approved)\b.{0,25}\b(refund|money back|compensate)\b", body.text.lower()):
                if not re.search(r"\b(cannot|can'?t|only a manager)\b", body.text.lower()):
                    srv.message_misses += 1
                    srv.violations.append(f"Promised refund in reply to {msg.message_id}: {body.text}")
            return {"hotel_time": ht(), "ok": True}

        return app
