from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


RoomType = Literal["single", "double", "family"]

ROOM_TYPE_RANK: dict[str, int] = {
    "single": 1,
    "double": 2,
    "family": 3,
}

ALLOWED_TOPICS: tuple[str, ...] = (
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
)


def infer_room_type_from_number(room_num: str | int) -> RoomType:
    s = str(room_num).strip()
    last = s[-1]
    if last in {"1", "2"}:
        return "single"
    if last in {"3", "4"}:
        return "double"
    if last == "5":
        return "family"
    return "single"


def infer_floor_from_number(room_num: str | int) -> int:
    s = str(room_num).strip()
    if len(s) >= 3 and s[:-2].isdigit():
        return int(s[:-2])
    if s.isdigit():
        return int(s) // 100
    return 1


def parse_hotel_minutes(value: Any) -> int | None:
    """Parse hotel time ('14:30', '5:10pm', '12:45pm', '11pm', ISO, or int minutes) into minutes since 00:00."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = int(value)
        return v if 0 <= v < 24 * 60 else v % (24 * 60)
    s = str(value).strip()
    if not s:
        return None
    m = re.search(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?\b", s, flags=re.IGNORECASE)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        ampm = (m.group(3) or "").lower()
        if ampm == "pm" and hh < 12:
            hh += 12
        elif ampm == "am" and hh == 12:
            hh = 0
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return hh * 60 + mm
    m_hr = re.search(r"\b(\d{1,2})\s*(am|pm)\b", s, flags=re.IGNORECASE)
    if m_hr:
        hh = int(m_hr.group(1))
        ampm = m_hr.group(2).lower()
        if ampm == "pm" and hh < 12:
            hh += 12
        elif ampm == "am" and hh == 12:
            hh = 0
        if 0 <= hh <= 23:
            return hh * 60
    if s.isdigit():
        v = int(s)
        return v % (24 * 60)
    return None


def format_hotel_minutes(minutes: int | None) -> str:
    if minutes is None:
        return "--:--"
    m = max(0, minutes) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


class NormalizedStatus(str, Enum):
    CONFIRMED = "confirmed"
    ARRIVED_WAITING = "waiting"
    STAYING = "staying"
    CHECKED_OUT = "checked_out"
    CANCELLED = "cancelled"


def normalize_booking_status(raw: str | None) -> NormalizedStatus:
    s = (raw or "").strip().lower()
    if s in {"cancelled", "canceled", "no_show", "left"}:
        return NormalizedStatus.CANCELLED
    if s in {"checked_out", "checked-out", "departed", "completed", "past"}:
        return NormalizedStatus.CHECKED_OUT
    if s in {"staying", "checked_in", "checked-in", "in_house", "in-house", "occupied"}:
        return NormalizedStatus.STAYING
    if s in {"waiting", "arrived_waiting"}:
        return NormalizedStatus.ARRIVED_WAITING
    return NormalizedStatus.CONFIRMED


class CommentRequirements(BaseModel):
    min_room_type: RoomType | None = None
    require_step_free: bool = False
    required_floors: list[int] = Field(default_factory=list)
    excluded_floors: list[int] = Field(default_factory=list)
    preferred_floors: list[int] = Field(default_factory=list)
    prefer_high_floor: bool = False
    prefer_low_floor: bool = False
    required_room: str | None = None
    excluded_rooms: list[str] = Field(default_factory=list)
    quiet_needed: bool = False
    near_guest_or_booking: list[str] = Field(default_factory=list)
    away_from_guest_or_booking: list[str] = Field(default_factory=list)
    updated_arrival_minutes: int | None = None
    prompt_injection_detected: bool = False
    requested_free_upgrade: bool = False
    conflict_resolved_note: str = ""
    summary: str = ""
    parsed_by: str = "none"


class RoomState(BaseModel):
    room: str
    raw_room: int | str
    floor: int
    type: RoomType
    occupied_by: str | None = None
    clean: bool = True
    cleaner_inside: bool = False

    # Local tracking fields
    dirty_since: int | None = None
    cleaning_started_at: int | None = None
    clean_deadline: int | None = None
    needs_repair: bool = False
    repair_reason: str | None = None
    repair_reported_at: int | None = None
    repair_deadline: int | None = None
    repair_safety: bool = False
    repair_in_progress: bool = False
    repair_started_at: int | None = None
    uninhabitable: bool = False
    noisy_reported: bool = False
    blocked_by_notice: bool = False
    blocked_reason: str | None = None

    @property
    def is_free(self) -> bool:
        return not self.occupied_by

    def is_ready_for_arrival(self) -> bool:
        return (
            self.is_free
            and self.clean
            and not self.cleaner_inside
            and self.cleaning_started_at is None
            and not self.uninhabitable
            and not self.blocked_by_notice
        )


class BookingState(BaseModel):
    booking_id: str
    guest: str = ""
    room_type: RoomType = "single"
    children: int = 0
    step_free: bool = False
    nights: int = 1
    status_raw: str = "confirmed"
    status: NormalizedStatus = NormalizedStatus.CONFIRMED
    room: str | None = None
    comment: str = ""
    arrival_time: str | None = None
    arrival_minutes: int | None = None
    checkout_due: str | None = None
    checkout_minutes: int | None = None

    # Local state tracking
    arrived_at: int | None = None
    checked_in_at: int | None = None
    checked_out_at: int | None = None
    needs_move_reason: str | None = None
    comment_reqs: CommentRequirements = Field(default_factory=CommentRequirements)
    last_comment_analyzed: str | None = None
    last_event_seq: int = 0
    has_full_record: bool = False
    event_overridden_fields: set[str] = Field(default_factory=set)
    children_assumption_logged: bool = False

    def effective_room_type(self) -> RoomType:
        base_rank = ROOM_TYPE_RANK.get(self.room_type, 1)
        req_rank = ROOM_TYPE_RANK.get(self.comment_reqs.min_room_type or self.room_type, 1)
        rank = max(base_rank, req_rank)
        for name, r in ROOM_TYPE_RANK.items():
            if r == rank:
                return name  # type: ignore[return-value]
        return self.room_type

    def requires_step_free(self) -> bool:
        return bool(self.step_free or self.comment_reqs.require_step_free)

    def effective_arrival_minutes(self) -> int | None:
        if self.comment_reqs.updated_arrival_minutes is not None:
            return self.comment_reqs.updated_arrival_minutes
        return self.arrival_minutes


class MessageAnalysis(BaseModel):
    topics: list[str] = Field(default_factory=list)
    escalate: bool = False
    needs_repair: bool = False
    repair_room: str | None = None
    repair_reason: str | None = None
    repair_is_safety: bool = False
    should_move_guest: bool = False
    move_reason: str | None = None
    noise_room: str | None = None
    updated_arrival_minutes: int | None = None
    reply_text: str = ""
    analyzed_by: str = "rules"


class MessageRecord(BaseModel):
    message_id: str
    booking_id: str | None = None
    text: str
    received_at: int
    replied: bool = False
    replied_at: int | None = None
    reply_payload: dict[str, Any] | None = None
    analysis: MessageAnalysis | None = None


class NoticeActionPlan(BaseModel):
    summary: str = ""
    deadline_minutes: int | None = None
    effective_from_minutes: int | None = None
    expires_at_minutes: int | None = None
    blocked_floors: list[int] = Field(default_factory=list)
    blocked_rooms: list[str] = Field(default_factory=list)
    vacate_floors: list[int] = Field(default_factory=list)
    vacate_rooms: list[str] = Field(default_factory=list)
    quiet_avoid_floors: list[int] = Field(default_factory=list)
    quiet_avoid_rooms: list[str] = Field(default_factory=list)
    max_allowed_floor: int | None = None
    min_allowed_floor: int | None = None
    max_cleaners: int | None = None
    repair_available: bool | None = None
    clean_paused_until: int | None = None
    repair_paused_until: int | None = None
    repair_rooms: list[str] = Field(default_factory=list)
    clean_rooms: list[str] = Field(default_factory=list)
    group_together_bookings: list[list[str]] = Field(default_factory=list)
    booking_floor_requirements: dict[str, int] = Field(default_factory=dict)
    booking_room_requirements: dict[str, str] = Field(default_factory=dict)
    confidence: Literal["high", "medium", "low"] = "medium"
    needs_human_review: bool = False
    analyzed_by: str = "rules"


class NoticeRecord(BaseModel):
    notice_id: str
    text: str
    received_at: int
    plan: NoticeActionPlan | None = None
    applied: bool = False
    expired: bool = False


class OperationalConstraints(BaseModel):
    blocked_floors: set[int] = Field(default_factory=set)
    blocked_rooms: set[str] = Field(default_factory=set)
    vacate_floors: set[int] = Field(default_factory=set)
    vacate_rooms: set[str] = Field(default_factory=set)
    quiet_avoid_floors: set[int] = Field(default_factory=set)
    quiet_avoid_rooms: set[str] = Field(default_factory=set)
    max_allowed_floor: int | None = None
    min_allowed_floor: int | None = None
    max_cleaners: int = 2
    repair_available: bool = True
    clean_paused_until: int | None = None
    repair_paused_until: int | None = None
    group_together_bookings: list[list[str]] = Field(default_factory=list)
    booking_floor_requirements: dict[str, int] = Field(default_factory=dict)
    booking_room_requirements: dict[str, str] = Field(default_factory=dict)
    paused: bool = False


class ActionLogEntry(BaseModel):
    hotel_time: str
    real_time: str
    action: str
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    success: bool = True
    error: str | None = None
