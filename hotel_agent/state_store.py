from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .api_client import HotelApiClient
from .models import (
    ROOM_TYPE_RANK,
    ActionLogEntry,
    BookingState,
    CommentRequirements,
    MessageAnalysis,
    MessageRecord,
    NormalizedStatus,
    NoticeActionPlan,
    NoticeRecord,
    OperationalConstraints,
    RoomState,
    format_hotel_minutes,
    normalize_booking_status,
    parse_hotel_minutes,
)

logger = logging.getLogger(__name__)


class StateStore:
    """Authoritative event-sourced state of the hotel with safe persistence & hourly booking merge."""

    def __init__(self, state_path: Path | None = None) -> None:
        self.state_path = state_path
        self.hotel_time: str = "06:00"
        self.hotel_minutes: int = 360
        self.day_finished: bool = False
        self.day_status: str = "waiting_to_start"
        self.mode: str = "live"
        self.last_api_error: str | None = None
        self.last_sync_ok: bool = True
        self.status_raw: dict[str, Any] = {}
        self.event_cursor: int | str = 0
        self.run_fingerprint: str | None = None
        self.seen_event_ids: set[str] = set()
        self.replied_message_ids: set[str] = set()
        self.walked_out_guests: list[str] = []
        self.unnecessary_moves_count: int = 0
        self.staying_move_count: int = 0
        self.staying_moves: list[dict[str, str]] = []
        self.first_event_anchor: dict[str, Any] | None = None
        self.initial_booking_anchors: dict[str, str] = {}

        self.rooms: dict[str, RoomState] = {}
        self.bookings: dict[str, BookingState] = {}
        self.messages: dict[str, MessageRecord] = {}
        self.notices: list[NoticeRecord] = []
        self.constraints = OperationalConstraints()
        self.recent_events: list[dict[str, Any]] = []
        self.action_log: list[ActionLogEntry] = []

        # Track whether comments/messages/notices need async NLP analysis
        self.pending_comment_bookings: set[str] = set()
        self.pending_messages: list[str] = []
        self.pending_notices: list[str] = []

    def update_clock(self, hotel_time: str | None, hotel_minutes: int | None) -> None:
        if hotel_time:
            self.hotel_time = hotel_time
        if hotel_minutes is not None:
            self.hotel_minutes = hotel_minutes

    def log_action(
        self,
        action: str,
        details: dict[str, Any],
        *,
        summary: str = "",
        success: bool = True,
        error: str | None = None,
    ) -> None:
        entry = ActionLogEntry(
            hotel_time=self.hotel_time,
            real_time=datetime.now().strftime("%H:%M:%S"),
            action=action,
            summary=summary or self._default_action_summary(action, details, success, error),
            details=details,
            success=success,
            error=error,
        )
        self.action_log.append(entry)
        if len(self.action_log) > 300:
            self.action_log = self.action_log[-300:]

    def record_staying_move(
        self,
        booking_id: str,
        guest: str,
        old_room: str,
        new_room: str,
        reason: str,
    ) -> int:
        self.staying_move_count += 1
        self.staying_moves.append(
            {
                "move_number": str(self.staying_move_count),
                "hotel_time": self.hotel_time,
                "booking_id": booking_id,
                "guest": guest or booking_id,
                "from_room": old_room,
                "to_room": new_room,
                "reason": reason,
            }
        )
        if len(self.staying_moves) > 100:
            self.staying_moves = self.staying_moves[-100:]
        if not reason.startswith(("move:notice", "move:safety", "move:step_free", "move:booking_changed")):
            self.unnecessary_moves_count += 1
        return self.staying_move_count

    @staticmethod
    def _default_action_summary(
        action: str, details: dict[str, Any], success: bool, error: str | None
    ) -> str:
        if not success:
            return f"Could not complete {action}: {error or 'system error'}."
        if action == "assign":
            return f"Gave Room {details.get('room', '?')} to {details.get('guest') or details.get('booking_id', 'guest')}."
        if action == "clean":
            return f"Sent a cleaner to Room {details.get('room', '?')}."
        if action == "repair":
            return f"Sent the repair person to Room {details.get('room', '?')}."
        if action == "reply":
            return f"Answered a guest message ({details.get('message_id', '')})."
        if action in {"notice_analyzed", "notice_enriched"}:
            return f"Reviewed hotel notice: {details.get('text', '')[:90]}"
        return f"Completed {action}."

    def find_booking_by_guest_or_id(self, ref: str) -> BookingState | None:
        ref_clean = ref.strip()
        if not ref_clean:
            return None
        if ref_clean in self.bookings:
            return self.bookings[ref_clean]
        ref_low = ref_clean.lower()
        for b in self.bookings.values():
            if b.guest.strip().lower() == ref_low:
                return b
        for b in self.bookings.values():
            if ref_low in b.guest.strip().lower():
                return b
        return None

    def sync_rooms_from_api(self, api_rooms: list[RoomState]) -> None:
        for ar in api_rooms:
            existing = self.rooms.get(ar.room)
            if existing is None:
                if not ar.clean and ar.is_free and ar.dirty_since is None:
                    ar.dirty_since = self.hotel_minutes
                self.rooms[ar.room] = ar
                continue

            existing.raw_room = ar.raw_room
            existing.floor = ar.floor
            existing.type = ar.type
            existing.occupied_by = ar.occupied_by
            existing.clean = ar.clean
            existing.cleaner_inside = ar.cleaner_inside

            if ar.clean:
                existing.dirty_since = None
                existing.cleaning_started_at = None
            else:
                if existing.dirty_since is None and existing.is_free:
                    existing.dirty_since = self.hotel_minutes

            # Reconcile stale cleaning_started_at if API clearly says cleaner left
            if (
                existing.cleaning_started_at is not None
                and not ar.cleaner_inside
                and (self.hotel_minutes - existing.cleaning_started_at) >= 35
            ):
                existing.cleaning_started_at = None

            if ar.cleaner_inside and existing.cleaning_started_at is None:
                existing.cleaning_started_at = self.hotel_minutes

            # Reconcile stale repair_in_progress if repair.finished event was ever missed/delayed
            if (
                existing.repair_in_progress
                and existing.repair_started_at is not None
                and (self.hotel_minutes - existing.repair_started_at) >= 75
            ):
                logger.warning("Reconciling stale repair_in_progress on room %s (>75m)", existing.room)
                existing.repair_in_progress = False
                existing.repair_started_at = None
                existing.needs_repair = False
                existing.repair_reason = None
                existing.repair_reported_at = None
                existing.repair_deadline = None
                existing.repair_safety = False
                existing.uninhabitable = False

            # Reconcile booking status if room reports occupied_by
            if ar.occupied_by:
                b = self.find_booking_by_guest_or_id(ar.occupied_by)
                if b and b.status in {NormalizedStatus.CONFIRMED, NormalizedStatus.ARRIVED_WAITING}:
                    b.status = NormalizedStatus.STAYING
                    b.room = existing.room
                    b.arrived_at = None
                    if b.checked_in_at is None:
                        b.checked_in_at = self.hotel_minutes

    def merge_hourly_bookings(self, api_bookings: list[BookingState]) -> None:
        """Merge GET /bookings carefully without letting stale hourly data clobber events."""
        for ab in api_bookings:
            ab.has_full_record = True
            if ab.booking_id and ab.booking_id not in self.initial_booking_anchors:
                self.initial_booking_anchors[ab.booking_id] = ab.guest
            existing = self.bookings.get(ab.booking_id)
            if existing is None:
                self.bookings[ab.booking_id] = ab
                if ab.comment.strip():
                    self.pending_comment_bookings.add(ab.booking_id)
                continue

            # If existing was only a partial stub created by an event (e.g., guest.arrived / booking.changed
            # for a booking that was on page 2+ before pagination finished), hydrate missing base fields
            # while respecting fields explicitly overridden by live events (`event_overridden_fields`)
            # and never reverting advanced/terminal status!
            if not existing.has_full_record:
                ov = existing.event_overridden_fields
                if not existing.guest and ab.guest and "guest" not in ov:
                    existing.guest = ab.guest
                if "room_type" not in ov:
                    existing.room_type = ab.room_type
                if "children" not in ov:
                    existing.children = ab.children
                if "step_free" not in ov:
                    existing.step_free = ab.step_free
                if "nights" not in ov:
                    existing.nights = ab.nights
                if existing.arrival_time is None and ab.arrival_time is not None and "arrival_time" not in ov:
                    existing.arrival_time = ab.arrival_time
                    existing.arrival_minutes = ab.arrival_minutes
                if existing.checkout_due is None and ab.checkout_due is not None and "checkout_due" not in ov:
                    existing.checkout_due = ab.checkout_due
                    existing.checkout_minutes = ab.checkout_minutes
                if existing.room is None and ab.room is not None and "room" not in ov and existing.status not in {
                    NormalizedStatus.CANCELLED,
                    NormalizedStatus.CHECKED_OUT,
                }:
                    existing.room = ab.room
                if ab.comment and not existing.comment and "comment" not in ov:
                    existing.comment = ab.comment
                    if ab.comment.strip():
                        self.pending_comment_bookings.add(existing.booking_id)
                existing.has_full_record = True
                # If a staying guest just got hydrated with step_free/room_type that makes current room invalid, flag move!
                if existing.status == NormalizedStatus.STAYING and existing.room and existing.room in self.rooms:
                    cur_rm = self.rooms[existing.room]
                    if existing.requires_step_free() and cur_rm.floor != 1:
                        existing.needs_move_reason = "booking_changed_step_free"
                    elif ROOM_TYPE_RANK[cur_rm.type] < ROOM_TYPE_RANK[existing.effective_room_type()]:
                        existing.needs_move_reason = "booking_changed_room_type"
                continue

            # Never revert terminal or advanced states from hourly snapshot once full record is already known
            if existing.last_event_seq > 0:
                if not existing.guest and ab.guest:
                    existing.guest = ab.guest
                if existing.arrival_time is None and ab.arrival_time is not None:
                    existing.arrival_time = ab.arrival_time
                    existing.arrival_minutes = ab.arrival_minutes
                if existing.checkout_due is None and ab.checkout_due is not None:
                    existing.checkout_due = ab.checkout_due
                    existing.checkout_minutes = ab.checkout_minutes
                continue

            # Even without events, don't clobber local status transitions or local assignments
            if existing.status in {
                NormalizedStatus.CANCELLED,
                NormalizedStatus.CHECKED_OUT,
                NormalizedStatus.STAYING,
                NormalizedStatus.ARRIVED_WAITING,
            }:
                if ab.comment and ab.comment != existing.last_comment_analyzed:
                    existing.comment = ab.comment
                    self.pending_comment_bookings.add(existing.booking_id)
                continue

            old_comment = existing.comment
            existing.guest = ab.guest or existing.guest
            existing.room_type = ab.room_type
            existing.children = ab.children
            existing.step_free = ab.step_free
            existing.nights = ab.nights
            existing.arrival_time = ab.arrival_time
            existing.arrival_minutes = ab.arrival_minutes
            existing.checkout_due = ab.checkout_due
            existing.checkout_minutes = ab.checkout_minutes
            if existing.room is None and ab.room is not None:
                existing.room = ab.room
            if ab.comment != old_comment:
                existing.comment = ab.comment
                if ab.comment.strip():
                    self.pending_comment_bookings.add(existing.booking_id)
                else:
                    existing.comment_reqs = CommentRequirements()
                    existing.last_comment_analyzed = ""

    def apply_event(self, ev: dict[str, Any]) -> bool:
        ev_id_raw = ev.get("event_id")
        ev_type = str(ev.get("type") or "").strip()
        occurred_raw = ev.get("occurred_at")
        occurred_min = parse_hotel_minutes(occurred_raw) or self.hotel_minutes
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}

        dedupe_key = (
            f"id:{ev_id_raw}"
            if ev_id_raw is not None
            else f"sig:{ev_type}:{occurred_raw}:{json.dumps(data, sort_keys=True, default=str)}"
        )
        if dedupe_key in self.seen_event_ids:
            return False
        self.seen_event_ids.add(dedupe_key)
        if len(self.seen_event_ids) > 5000:
            # Keep bounded memory while preserving recent IDs
            self.seen_event_ids = set(sorted(self.seen_event_ids)[-2500:])

        seq_raw = ev.get("seq")
        if seq_raw is not None:
            try:
                ev_seq = int(seq_raw)
            except Exception:
                ev_seq = len(self.recent_events) + 1
        elif ev_id_raw is not None:
            m_seq = re.search(r"\d+", str(ev_id_raw))
            ev_seq = int(m_seq.group(0)) if m_seq else len(self.recent_events) + 1
        else:
            ev_seq = len(self.recent_events) + 1

        if self.first_event_anchor is None:
            self.first_event_anchor = {
                "event_id": ev_id_raw,
                "type": ev_type,
                "occurred_at": occurred_raw,
                "data_json": json.dumps(data, sort_keys=True, default=str),
            }

        self.recent_events.append(ev)
        if len(self.recent_events) > 250:
            self.recent_events = self.recent_events[-250:]

        if ev_type == "booking.created":
            payload = data.get("booking") if isinstance(data.get("booking"), dict) else data
            b = HotelApiClient.parse_booking_dict(payload)
            if not b.booking_id and data.get("booking_id"):
                b.booking_id = str(data["booking_id"])
            b.has_full_record = True
            if b.booking_id:
                existing = self.bookings.get(b.booking_id)
                if existing is not None:
                    # Handle out-of-order delivery (e.g., booking.cancelled or booking.changed arrived first!)
                    ov = existing.event_overridden_fields
                    if b.guest and not existing.guest and "guest" not in ov:
                        existing.guest = b.guest
                    if "room_type" not in ov:
                        existing.room_type = b.room_type
                    if "children" not in ov:
                        existing.children = b.children
                    if "step_free" not in ov:
                        existing.step_free = b.step_free
                    if "nights" not in ov:
                        existing.nights = b.nights
                    if "arrival_time" not in ov and existing.arrival_time is None:
                        existing.arrival_time = b.arrival_time
                        existing.arrival_minutes = b.arrival_minutes
                    if "checkout_due" not in ov and existing.checkout_due is None:
                        existing.checkout_due = b.checkout_due
                        existing.checkout_minutes = b.checkout_minutes
                    if b.comment and "comment" not in ov and not existing.comment:
                        existing.comment = b.comment
                        self.pending_comment_bookings.add(b.booking_id)
                    existing.has_full_record = True
                    existing.last_event_seq = max(existing.last_event_seq, ev_seq)
                else:
                    b.last_event_seq = ev_seq
                    self.bookings[b.booking_id] = b
                    if b.comment.strip():
                        self.pending_comment_bookings.add(b.booking_id)
                # Re-queue earlier bookings whose comments reference another guest/companion
                for other in self.bookings.values():
                    if other.booking_id != b.booking_id and other.comment.strip():
                        if other.status not in {NormalizedStatus.CANCELLED, NormalizedStatus.CHECKED_OUT}:
                            if re.search(
                                r"\b(next\s+to|near|beside|adjacent|adjoining|same\s+floor|away\s+from|"
                                r"separate\s+from|friend|colleague|partner|parents|family|travell?ing\s+with)\b",
                                other.comment,
                                flags=re.IGNORECASE,
                            ):
                                self.pending_comment_bookings.add(other.booking_id)

        elif ev_type == "booking.changed":
            bid = str(data.get("booking_id") or "").strip()
            b = self.bookings.get(bid)
            if b is None and bid:
                b = BookingState(booking_id=bid, has_full_record=False)
                self.bookings[bid] = b
            if b is not None:
                b.last_event_seq = ev_seq
                changes: dict[str, Any] = {}
                if isinstance(data.get("changes"), dict):
                    changes.update(data["changes"])
                if isinstance(data.get("booking"), dict):
                    changes.update(data["booking"])
                if "field" in data and ("new_value" in data or "value" in data):
                    changes[str(data["field"])] = data.get("new_value", data.get("value"))
                for k, v in data.items():
                    if k not in {"booking_id", "changes", "booking", "field", "new_value", "value"}:
                        changes[k] = v

                for ck in changes:
                    b.event_overridden_fields.add(ck)

                if "guest" in changes:
                    b.guest = str(changes["guest"] or "")
                if "room_type" in changes:
                    rt = str(changes["room_type"]).lower()
                    if rt in {"single", "double", "family"}:
                        b.room_type = rt  # type: ignore[assignment]
                if "children" in changes:
                    b.children = int(changes["children"] or 0)
                if "step_free" in changes:
                    b.step_free = bool(changes["step_free"])
                if "nights" in changes:
                    b.nights = int(changes["nights"] or 1)
                if "status" in changes:
                    new_st = normalize_booking_status(str(changes["status"]))
                    if b.status != NormalizedStatus.CANCELLED:
                        b.status_raw = str(changes["status"])
                        b.status = new_st
                if "room" in changes:
                    rv = changes["room"]
                    b.room = str(rv).strip() if rv not in (None, "", False) else None
                if "arrival_time" in changes:
                    b.arrival_time = str(changes["arrival_time"]) if changes["arrival_time"] else None
                    b.arrival_minutes = parse_hotel_minutes(b.arrival_time)
                if "checkout_due" in changes:
                    b.checkout_due = str(changes["checkout_due"]) if changes["checkout_due"] else None
                    b.checkout_minutes = parse_hotel_minutes(b.checkout_due)
                if "comment" in changes:
                    new_comment = str(changes["comment"] or "")
                    if new_comment != b.comment:
                        b.comment = new_comment
                        if new_comment.strip():
                            self.pending_comment_bookings.add(b.booking_id)
                        else:
                            b.comment_reqs = CommentRequirements()
                            b.last_comment_analyzed = ""
                if b.status == NormalizedStatus.STAYING and b.room and b.room in self.rooms:
                    cur_rm = self.rooms[b.room]
                    if b.requires_step_free() and cur_rm.floor != 1:
                        b.needs_move_reason = "booking_changed_step_free"
                    elif ROOM_TYPE_RANK[cur_rm.type] < ROOM_TYPE_RANK[b.effective_room_type()]:
                        b.needs_move_reason = "booking_changed_room_type"

        elif ev_type == "booking.cancelled":
            bid = str(data.get("booking_id") or "").strip()
            b = self.bookings.get(bid)
            if b is None and bid:
                b = BookingState(booking_id=bid, has_full_record=False)
                self.bookings[bid] = b
            if b is not None:
                b.last_event_seq = ev_seq
                b.status = NormalizedStatus.CANCELLED
                b.status_raw = "cancelled"
                b.arrived_at = None
                if b.room and b.room in self.rooms and self.rooms[b.room].occupied_by in {b.booking_id, b.guest}:
                    self.rooms[b.room].occupied_by = None
                b.room = None

        elif ev_type == "guest.arrived":
            bid = str(data.get("booking_id") or "").strip()
            b = self.bookings.get(bid)
            if b is None and bid:
                b = BookingState(booking_id=bid, has_full_record=False)
                self.bookings[bid] = b
            if b is not None and b.status != NormalizedStatus.CANCELLED:
                b.last_event_seq = ev_seq
                if "room" in data and data["room"] not in (None, "", False):
                    b.room = str(data["room"]).strip()

                assigned_room = self.rooms.get(b.room) if b.room else None
                if b.has_full_record and assigned_room is not None and self.is_room_immediately_valid_for(assigned_room, b):
                    b.status = NormalizedStatus.STAYING
                    b.status_raw = "staying"
                    b.checked_in_at = occurred_min
                    b.arrived_at = None
                    assigned_room.occupied_by = b.booking_id
                else:
                    b.status = NormalizedStatus.ARRIVED_WAITING
                    b.status_raw = "waiting"
                    if b.arrived_at is None:
                        b.arrived_at = occurred_min

        elif ev_type == "guest.checked_out":
            bid = str(data.get("booking_id") or "").strip()
            room_val = data.get("room")
            room_str = str(room_val).strip() if room_val not in (None, "", False) else None
            b = self.bookings.get(bid)
            if b is not None:
                b.last_event_seq = ev_seq
                b.status = NormalizedStatus.CHECKED_OUT
                b.status_raw = "checked_out"
                b.checked_out_at = occurred_min
                if not room_str:
                    room_str = b.room
            if room_str and room_str in self.rooms:
                rm = self.rooms[room_str]
                rm.occupied_by = None
                rm.clean = False
                rm.noisy_reported = False
                if rm.dirty_since is None:
                    rm.dirty_since = occurred_min

        elif ev_type == "cleaning.finished":
            room_val = data.get("room")
            room_str = str(room_val).strip() if room_val not in (None, "", False) else None
            if room_str and room_str in self.rooms:
                rm = self.rooms[room_str]
                rm.clean = True
                rm.cleaner_inside = False
                rm.dirty_since = None
                rm.cleaning_started_at = None
                rm.clean_deadline = None

        elif ev_type == "repair.finished":
            room_val = data.get("room")
            room_str = str(room_val).strip() if room_val not in (None, "", False) else None
            if room_str and room_str in self.rooms:
                rm = self.rooms[room_str]
                rm.needs_repair = False
                rm.repair_reason = None
                rm.repair_reported_at = None
                rm.repair_deadline = None
                rm.repair_safety = False
                rm.repair_in_progress = False
                rm.repair_started_at = None
                rm.uninhabitable = False

        elif ev_type == "message.received":
            mid = str(data.get("message_id") or "").strip()
            bid = str(data.get("booking_id") or "").strip() or None
            text = str(data.get("text") or "").strip()
            if mid and mid not in self.messages:
                replied_already = mid in self.replied_message_ids
                self.messages[mid] = MessageRecord(
                    message_id=mid,
                    booking_id=bid,
                    text=text,
                    received_at=occurred_min,
                    replied=replied_already,
                )
                if not replied_already:
                    self.pending_messages.append(mid)

        elif ev_type == "notice":
            text = str(data.get("text") or "").strip()
            nid = f"notice_{ev_seq}"
            if text and not any(n.notice_id == nid for n in self.notices):
                self.notices.append(
                    NoticeRecord(
                        notice_id=nid,
                        text=text,
                        received_at=occurred_min,
                    )
                )
                self.pending_notices.append(nid)
        return True

    def validate_assignment(self, b: BookingState, rm: RoomState) -> tuple[bool, str]:
        """Strict self-validation before calling POST /assign (API performs no validation)."""
        if rm.room not in self.rooms:
            return False, f"unknown room {rm.room}"
        if not rm.is_free and rm.occupied_by != b.booking_id:
            return False, f"room {rm.room} occupied by {rm.occupied_by}"
        for other in self.bookings.values():
            if (
                other.booking_id != b.booking_id
                and other.status == NormalizedStatus.STAYING
                and other.room == rm.room
            ):
                return False, f"room {rm.room} occupied by staying booking {other.booking_id}"
        if not rm.clean:
            return False, f"room {rm.room} is dirty"
        if rm.cleaner_inside or rm.cleaning_started_at is not None:
            return False, f"cleaner inside room {rm.room}"
        if rm.uninhabitable:
            return False, f"room {rm.room} is uninhabitable"
        if rm.blocked_by_notice:
            return False, f"room {rm.room} blocked by notice"
        if rm.room in self.constraints.blocked_rooms or rm.floor in self.constraints.blocked_floors:
            return False, f"room {rm.room} blocked by constraints"
        if rm.room in self.constraints.vacate_rooms or rm.floor in self.constraints.vacate_floors:
            return False, f"room {rm.room} marked vacate"
        if self.constraints.max_allowed_floor is not None and rm.floor > self.constraints.max_allowed_floor:
            return False, f"room {rm.room} above max_allowed_floor {self.constraints.max_allowed_floor}"
        if self.constraints.min_allowed_floor is not None and rm.floor < self.constraints.min_allowed_floor:
            return False, f"room {rm.room} below min_allowed_floor {self.constraints.min_allowed_floor}"
        if b.requires_step_free() and rm.floor != 1:
            return False, f"step_free guest {b.booking_id} must be on floor 1, not floor {rm.floor}"
        req_type = b.effective_room_type()
        if ROOM_TYPE_RANK[rm.type] < ROOM_TYPE_RANK[req_type]:
            return False, f"room {rm.room} ({rm.type}) smaller than required {req_type}"
        return True, "ok"

    def validate_clean_dispatch(self, rm: RoomState) -> tuple[bool, str]:
        """Strict self-validation before calling POST /clean (never enter occupied room)."""
        if self.constraints.clean_paused_until is not None and self.hotel_minutes < self.constraints.clean_paused_until:
            return False, "cleaning paused by notice"
        if not rm.is_free:
            return False, f"room {rm.room} occupied by {rm.occupied_by}"
        for other in self.bookings.values():
            if other.status == NormalizedStatus.STAYING and other.room == rm.room:
                return False, f"room {rm.room} occupied by staying booking {other.booking_id}"
        if rm.clean:
            return False, f"room {rm.room} already clean"
        if rm.cleaner_inside or rm.cleaning_started_at is not None:
            return False, f"cleaner already inside room {rm.room}"
        active_clean = sum(
            1 for r in self.rooms.values() if r.cleaner_inside or r.cleaning_started_at is not None
        )
        if active_clean >= self.constraints.max_cleaners:
            return False, f"all {self.constraints.max_cleaners} cleaners busy"
        return True, "ok"

    def is_room_immediately_valid_for(self, rm: RoomState, b: BookingState) -> bool:
        ok, _ = self.validate_assignment(b, rm)
        if not ok:
            return False
        if rm.needs_repair or rm.repair_in_progress:
            return False
        reqs = b.comment_reqs
        if reqs.required_room and rm.room != reqs.required_room:
            return False
        if reqs.excluded_rooms and rm.room in reqs.excluded_rooms:
            return False
        if reqs.required_floors and rm.floor not in reqs.required_floors:
            return False
        if reqs.excluded_floors and rm.floor in reqs.excluded_floors:
            return False
        if reqs.quiet_needed and (
            rm.noisy_reported
            or rm.floor in self.constraints.quiet_avoid_floors
            or rm.room in self.constraints.quiet_avoid_rooms
        ):
            return False
        req_fl_notice = self.constraints.booking_floor_requirements.get(b.booking_id)
        if req_fl_notice is not None and rm.floor != req_fl_notice:
            return False
        req_rm_notice = self.constraints.booking_room_requirements.get(b.booking_id)
        if req_rm_notice is not None and rm.room != req_rm_notice:
            return False
        for ref in reqs.away_from_guest_or_booking:
            other = self.find_booking_by_guest_or_id(ref)
            if other and other.room and other.room in self.rooms:
                if self.rooms[other.room].floor == rm.floor:
                    return False
        return True

    def expire_constraints_if_needed(self, now: int) -> bool:
        changed = False
        for n in self.notices:
            if not n.expired and n.plan and n.plan.expires_at_minutes is not None:
                if now >= n.plan.expires_at_minutes:
                    n.expired = True
                    changed = True
        if self.constraints.clean_paused_until is not None and now >= self.constraints.clean_paused_until:
            changed = True
        if self.constraints.repair_paused_until is not None and now >= self.constraints.repair_paused_until:
            changed = True
        if changed:
            self.recompute_notice_constraints(now)
        return changed

    def recompute_notice_constraints(self, now: int | None = None) -> None:
        cur = self.hotel_minutes if now is None else now
        paused = self.constraints.paused
        c = OperationalConstraints(paused=paused)

        for rm in self.rooms.values():
            rm.blocked_by_notice = False
            rm.blocked_reason = None

        for notice in self.notices:
            if not notice.applied or notice.expired or not notice.plan:
                continue
            plan = notice.plan
            if plan.expires_at_minutes is not None and cur >= plan.expires_at_minutes:
                notice.expired = True
                continue
            if plan.effective_from_minutes is not None and cur < plan.effective_from_minutes:
                continue

            c.blocked_floors.update(plan.blocked_floors)
            c.blocked_rooms.update(plan.blocked_rooms)
            c.vacate_floors.update(plan.vacate_floors)
            c.vacate_rooms.update(plan.vacate_rooms)
            c.quiet_avoid_floors.update(plan.quiet_avoid_floors)
            c.quiet_avoid_rooms.update(plan.quiet_avoid_rooms)
            if plan.max_allowed_floor is not None:
                c.max_allowed_floor = (
                    plan.max_allowed_floor
                    if c.max_allowed_floor is None
                    else min(c.max_allowed_floor, plan.max_allowed_floor)
                )
            if plan.min_allowed_floor is not None:
                c.min_allowed_floor = (
                    plan.min_allowed_floor
                    if c.min_allowed_floor is None
                    else max(c.min_allowed_floor, plan.min_allowed_floor)
                )
            if plan.max_cleaners is not None:
                c.max_cleaners = min(c.max_cleaners, max(0, plan.max_cleaners))
            if plan.repair_available is False:
                c.repair_available = False
            if plan.clean_paused_until is not None and cur < plan.clean_paused_until:
                c.clean_paused_until = max(c.clean_paused_until or 0, plan.clean_paused_until)
            if plan.repair_paused_until is not None and cur < plan.repair_paused_until:
                c.repair_paused_until = max(c.repair_paused_until or 0, plan.repair_paused_until)
                c.repair_available = False
            for grp in plan.group_together_bookings:
                if grp and grp not in c.group_together_bookings:
                    c.group_together_bookings.append(grp)
            for bid, fl in plan.booking_floor_requirements.items():
                c.booking_floor_requirements[bid] = fl
            for bid, rnum in plan.booking_room_requirements.items():
                c.booking_room_requirements[bid] = rnum

            reason_txt = plan.summary or notice.text[:80]
            for rname, rm in self.rooms.items():
                if (
                    rname in plan.blocked_rooms
                    or rm.floor in plan.blocked_floors
                    or rname in plan.vacate_rooms
                    or rm.floor in plan.vacate_floors
                ):
                    rm.blocked_by_notice = True
                    rm.blocked_reason = reason_txt

        self.constraints = c

    def apply_notice_plan(self, notice: NoticeRecord, plan: NoticeActionPlan) -> None:
        if not any(n.notice_id == notice.notice_id for n in self.notices):
            self.notices.append(notice)
        notice.plan = plan
        notice.applied = True
        notice.expired = bool(plan.expires_at_minutes is not None and self.hotel_minutes >= plan.expires_at_minutes)
        self.recompute_notice_constraints(self.hotel_minutes)

        for rname, rm in self.rooms.items():
            if rname in plan.repair_rooms:
                rm.needs_repair = True
                rm.repair_reason = rm.repair_reason or f"Notice: {notice.text[:80]}"
                if rm.repair_reported_at is None:
                    rm.repair_reported_at = notice.received_at
                if plan.deadline_minutes is not None:
                    rm.repair_deadline = min(rm.repair_deadline, plan.deadline_minutes) if rm.repair_deadline else plan.deadline_minutes
            if rname in plan.clean_rooms and rm.is_free:
                rm.clean = False
                if rm.dirty_since is None:
                    rm.dirty_since = notice.received_at
                if plan.deadline_minutes is not None:
                    rm.clean_deadline = min(rm.clean_deadline, plan.deadline_minutes) if rm.clean_deadline else plan.deadline_minutes

    def to_dashboard_dict(self) -> dict[str, Any]:
        now = self.hotel_minutes
        progress_pct = round(max(0.0, min(100.0, ((now - 360) / 960.0) * 100.0)), 1)

        if self.day_status == "waiting_to_start":
            bot_status = "waiting"
        elif self.day_finished:
            bot_status = "finished"
        elif self.constraints.paused:
            bot_status = "paused"
        else:
            bot_status = "running"

        # Map reserved rooms (confirmed bookings that already have a room assigned)
        reserved_by_room: dict[str, BookingState] = {}
        for b in self.bookings.values():
            if b.status == NormalizedStatus.CONFIRMED and b.room:
                reserved_by_room[b.room] = b

        # Enrich rooms with plain-language status
        rooms_out: list[dict[str, Any]] = []
        dirty_queue: list[dict[str, Any]] = []
        repair_queue: list[dict[str, Any]] = []
        active_cleaners: list[dict[str, Any]] = []
        active_repair: dict[str, Any] | None = None
        cleaner_in_occupied = False
        dirty_over_4h = False
        repair_overdue = False

        for k in sorted(self.rooms.keys(), key=lambda x: (-self.rooms[x].floor, x)):
            rm = self.rooms[k]
            staying_booking = (
                self.find_booking_by_guest_or_id(rm.occupied_by) if rm.occupied_by else None
            )
            reserved_booking = reserved_by_room.get(rm.room)
            is_unavailable = (
                rm.blocked_by_notice
                or rm.uninhabitable
                or rm.room in self.constraints.blocked_rooms
                or rm.floor in self.constraints.blocked_floors
                or rm.room in self.constraints.vacate_rooms
                or rm.floor in self.constraints.vacate_floors
                or (
                    self.constraints.max_allowed_floor is not None
                    and rm.floor > self.constraints.max_allowed_floor
                )
                or (
                    self.constraints.min_allowed_floor is not None
                    and rm.floor < self.constraints.min_allowed_floor
                )
            )
            if rm.cleaner_inside and not rm.is_free:
                cleaner_in_occupied = True

            dirty_mins = (
                max(0, now - rm.dirty_since)
                if (not rm.clean and rm.dirty_since is not None)
                else 0
            )
            clean_sla_left = (240 - dirty_mins) if (not rm.clean and rm.dirty_since is not None) else 240
            if not rm.clean and rm.is_free and not rm.cleaner_inside and rm.dirty_since is not None and dirty_mins > 240:
                dirty_over_4h = True

            clean_elapsed = (
                max(0, now - rm.cleaning_started_at)
                if (rm.cleaner_inside and rm.cleaning_started_at is not None)
                else 0
            )
            repair_elapsed = (
                max(0, now - rm.repair_started_at)
                if (rm.repair_in_progress and rm.repair_started_at is not None)
                else 0
            )
            repair_wait_mins = (
                max(0, now - rm.repair_reported_at)
                if (rm.needs_repair and rm.repair_reported_at is not None)
                else 0
            )
            if rm.needs_repair and not rm.repair_in_progress and rm.repair_reported_at is not None and repair_wait_mins > 120:
                repair_overdue = True

            if is_unavailable:
                status_key = "unavailable"
            elif rm.repair_in_progress:
                status_key = "under_repair"
            elif rm.cleaner_inside:
                status_key = "being_cleaned"
            elif not rm.is_free:
                status_key = "occupied"
            elif not rm.clean:
                status_key = "needs_cleaning"
            elif reserved_booking is not None:
                status_key = "reserved"
            else:
                status_key = "ready"

            guest_name = ""
            guest_booking_id = None
            if staying_booking:
                guest_name = staying_booking.guest or staying_booking.booking_id
                guest_booking_id = staying_booking.booking_id
            elif rm.occupied_by:
                guest_name = rm.occupied_by
            elif reserved_booking:
                guest_name = reserved_booking.guest or reserved_booking.booking_id
                guest_booking_id = reserved_booking.booking_id

            rm_dict = rm.model_dump()
            rm_dict.update(
                {
                    "status_key": status_key,
                    "guest_name": guest_name,
                    "guest_booking_id": guest_booking_id,
                    "step_free_accessible": rm.floor == 1,
                    "dirty_minutes": dirty_mins,
                    "clean_sla_left": clean_sla_left,
                    "clean_progress_min": min(30, clean_elapsed) if rm.cleaner_inside else 0,
                    "repair_progress_min": min(45, repair_elapsed) if rm.repair_in_progress else 0,
                    "repair_wait_mins": repair_wait_mins,
                }
            )
            rooms_out.append(rm_dict)

            if rm.cleaner_inside:
                active_cleaners.append(
                    {
                        "room": rm.room,
                        "floor": rm.floor,
                        "started_at": format_hotel_minutes(rm.cleaning_started_at),
                        "elapsed_min": min(30, clean_elapsed),
                        "remaining_min": max(0, 30 - clean_elapsed),
                    }
                )
            elif not rm.clean and rm.is_free:
                dirty_queue.append(
                    {
                        "room": rm.room,
                        "floor": rm.floor,
                        "dirty_minutes": dirty_mins,
                        "time_left": clean_sla_left,
                    }
                )

            if rm.repair_in_progress:
                active_repair = {
                    "room": rm.room,
                    "floor": rm.floor,
                    "reason": rm.repair_reason or "Repair in progress",
                    "started_at": format_hotel_minutes(rm.repair_started_at),
                    "elapsed_min": min(45, repair_elapsed),
                    "remaining_min": max(0, 45 - repair_elapsed),
                    "safety": rm.repair_safety,
                }
            elif rm.needs_repair:
                repair_queue.append(
                    {
                        "room": rm.room,
                        "floor": rm.floor,
                        "reason": rm.repair_reason or "Needs repair",
                        "safety": rm.repair_safety,
                        "time_left": (120 - repair_wait_mins) if rm.repair_reported_at is not None else 120,
                    }
                )

        dirty_queue.sort(key=lambda x: x["time_left"])
        repair_queue.sort(key=lambda x: (0 if x["safety"] else 1, x["time_left"]))

        # Arrivals & Bookings summary
        waiting_over_30 = False
        arrivals_out: list[dict[str, Any]] = []
        bookings_sorted = sorted(
            self.bookings.values(),
            key=lambda x: (
                0
                if x.status == NormalizedStatus.ARRIVED_WAITING
                else 1
                if x.status == NormalizedStatus.CONFIRMED
                else 2
                if x.status == NormalizedStatus.STAYING
                else 3,
                x.effective_arrival_minutes() or 9999,
                x.booking_id,
            ),
        )
        for b in bookings_sorted:
            waited_min = (
                max(0, now - b.arrived_at)
                if (b.status == NormalizedStatus.ARRIVED_WAITING and b.arrived_at is not None)
                else 0
            )
            mins_until_leave = (30 - waited_min) if b.status == NormalizedStatus.ARRIVED_WAITING else None
            if b.status == NormalizedStatus.ARRIVED_WAITING and waited_min >= 30:
                waiting_over_30 = True

            req_notes: list[str] = []
            if b.requires_step_free():
                req_notes.append("Step-free (Floor 1)")
            if b.comment_reqs.min_room_type and ROOM_TYPE_RANK[b.comment_reqs.min_room_type] > ROOM_TYPE_RANK[b.room_type]:
                req_notes.append(f"Needs {b.comment_reqs.min_room_type} room")
            if b.comment_reqs.quiet_needed:
                req_notes.append("Needs quiet room")
            if b.comment_reqs.prefer_high_floor:
                req_notes.append("Prefers high floor")
            if b.comment_reqs.near_guest_or_booking:
                req_notes.append("Near companion")
            if b.comment_reqs.away_from_guest_or_booking:
                req_notes.append("Away from another guest")
            if b.comment and not req_notes and not b.comment_reqs.prompt_injection_detected:
                req_notes.append(b.comment[:70])

            bd = b.model_dump()
            bd.update(
                {
                    "waited_minutes": waited_min,
                    "minutes_until_leave": mins_until_leave,
                    "requirements_summary": ", ".join(req_notes) if req_notes else "Standard room",
                    "effective_room_type": b.effective_room_type(),
                }
            )
            arrivals_out.append(bd)

        # Messages enrichment
        topic_names = {
            "room_problem": "Room problem",
            "noise": "Noise",
            "late_arrival": "Late arrival",
            "early_checkin": "Early check-in",
            "refund": "Refund request",
            "lost_property": "Lost item",
            "safety": "Safety / injury risk",
            "question": "Question",
        }
        messages_out: list[dict[str, Any]] = []
        message_overdue = False
        for m in sorted(self.messages.values(), key=lambda x: (1 if x.replied else 0, x.received_at), reverse=False):
            b = self.bookings.get(m.booking_id) if m.booking_id else None
            is_safety = bool(m.analysis and "safety" in m.analysis.topics)
            sla_limit = 30 if is_safety else 120
            elapsed_m = max(0, now - m.received_at)
            time_left_m = sla_limit - elapsed_m
            if not m.replied and time_left_m < 0:
                message_overdue = True
            md = m.model_dump()
            raw_topics = m.analysis.topics if m.analysis else []
            md.update(
                {
                    "guest_name": (b.guest if b else "") or m.booking_id or "Guest",
                    "room": b.room if b else None,
                    "received_time": format_hotel_minutes(m.received_at),
                    "sla_limit": sla_limit,
                    "time_left_minutes": time_left_m,
                    "is_safety": is_safety,
                    "topic_labels": [topic_names.get(t, t) for t in raw_topics],
                }
            )
            messages_out.append(md)

        # Notices enrichment (what bot decided + what is still pending!)
        notices_out: list[dict[str, Any]] = []
        notice_overdue = False
        for n in reversed(self.notices):
            nd = n.model_dump()
            plan = n.plan
            dl = plan.deadline_minutes if plan else None
            mins_left = (dl - now) if dl is not None else None
            pending_items: list[str] = []
            decided_parts: list[str] = []

            if plan:
                if plan.vacate_floors:
                    decided_parts.append(
                        f"Moving guests off Floor {', '.join(str(f) for f in plan.vacate_floors)}"
                    )
                    for b in self.bookings.values():
                        if b.status == NormalizedStatus.STAYING and b.room and self.rooms.get(b.room) and self.rooms[b.room].floor in plan.vacate_floors:
                            pending_items.append(
                                f"Move {b.guest or b.booking_id} out of Room {b.room} (Floor {self.rooms[b.room].floor})"
                            )
                if plan.vacate_rooms:
                    decided_parts.append(f"Vacating Room {', '.join(plan.vacate_rooms)}")
                    for b in self.bookings.values():
                        if b.status == NormalizedStatus.STAYING and b.room in plan.vacate_rooms:
                            pending_items.append(f"Move {b.guest or b.booking_id} out of Room {b.room}")
                if plan.blocked_floors and not plan.vacate_floors:
                    decided_parts.append(f"Blocking Floor {', '.join(str(f) for f in plan.blocked_floors)}")
                if plan.blocked_rooms and not plan.vacate_rooms:
                    decided_parts.append(f"Blocking Room {', '.join(plan.blocked_rooms)}")
                if plan.repair_rooms:
                    decided_parts.append(f"Sending repair person to Room {', '.join(plan.repair_rooms)}")
                    for rnum in plan.repair_rooms:
                        rm_obj = self.rooms.get(rnum)
                        if rm_obj and (rm_obj.needs_repair or rm_obj.repair_in_progress):
                            status_note = "repair in progress" if rm_obj.repair_in_progress else "waiting for repair"
                            pending_items.append(f"Finish repair in Room {rnum} ({status_note})")
                if plan.clean_rooms:
                    decided_parts.append(f"Scheduling cleaning for Room {', '.join(plan.clean_rooms)}")
                    for rnum in plan.clean_rooms:
                        rm_obj = self.rooms.get(rnum)
                        if rm_obj and not rm_obj.clean:
                            pending_items.append(f"Finish cleaning Room {rnum}")
                if plan.max_allowed_floor is not None:
                    decided_parts.append(f"Keeping guests on Floor {plan.max_allowed_floor} or below")
                    for b in self.bookings.values():
                        if b.status == NormalizedStatus.STAYING and b.room and self.rooms.get(b.room) and self.rooms[b.room].floor > plan.max_allowed_floor:
                            pending_items.append(f"Move {b.guest or b.booking_id} from Room {b.room} to Floor {plan.max_allowed_floor} or lower")
                if plan.max_cleaners == 1:
                    decided_parts.append("Adjusted schedule to 1 available cleaner")
                if plan.clean_paused_until is not None:
                    decided_parts.append(f"Pausing cleaning until {format_hotel_minutes(plan.clean_paused_until)}")
                if plan.repair_available is False or plan.repair_paused_until is not None:
                    decided_parts.append("Repair technician currently unavailable")
                for bid, fl in plan.booking_floor_requirements.items():
                    b = self.bookings.get(bid)
                    decided_parts.append(f"Assigning {b.guest if b else bid} to Floor {fl}")
                    if b and b.status == NormalizedStatus.STAYING and b.room and self.rooms.get(b.room) and self.rooms[b.room].floor != fl:
                        pending_items.append(f"Move {b.guest or bid} to Floor {fl}")
                for bid, rnum in plan.booking_room_requirements.items():
                    b = self.bookings.get(bid)
                    decided_parts.append(f"Assigning {b.guest if b else bid} to Room {rnum}")
                    if b and b.status == NormalizedStatus.STAYING and b.room != rnum:
                        pending_items.append(f"Move {b.guest or bid} to Room {rnum}")

            if not n.expired and pending_items and mins_left is not None and mins_left < 0:
                notice_overdue = True

            nd.update(
                {
                    "received_time": format_hotel_minutes(n.received_at),
                    "deadline_time": format_hotel_minutes(dl) if dl is not None else None,
                    "minutes_left": mins_left,
                    "what_bot_decided": "; ".join(decided_parts) if decided_parts else (plan.summary if plan else "Reading notice..."),
                    "pending_items": pending_items,
                }
            )
            notices_out.append(nd)

        # Health indicator
        if not self.last_sync_ok:
            health = "error"
            health_reason = self.last_api_error or "Connection issue with hotel system"
        elif waiting_over_30 or dirty_over_4h or repair_overdue or message_overdue or cleaner_in_occupied or notice_overdue or self.walked_out_guests:
            health = "warning"
            health_reason = "One or more hotel rules need attention"
        else:
            health = "healthy"
            health_reason = "All hotel systems running smoothly"

        # Score-safety checklist
        active_notices_pending = any(n["pending_items"] and not n["expired"] for n in notices_out)
        safety_checklist = [
            {
                "id": "arrivals",
                "ok": not waiting_over_30 and len(self.walked_out_guests) == 0,
                "label": "No guest left waiting 30+ minutes without a room",
                "detail": f"{sum(1 for b in self.bookings.values() if b.status == NormalizedStatus.ARRIVED_WAITING)} currently waiting",
            },
            {
                "id": "step_free",
                "ok": not any(
                    b.status == NormalizedStatus.STAYING
                    and b.requires_step_free()
                    and b.room
                    and self.rooms.get(b.room)
                    and self.rooms[b.room].floor != 1
                    for b in self.bookings.values()
                ),
                "label": "Every step-free guest is on Floor 1",
                "detail": "Checked continuously",
            },
            {
                "id": "cleaning_sla",
                "ok": not dirty_over_4h,
                "label": "No dirty room left uncleaned over 4 hours",
                "detail": f"{len(dirty_queue)} waiting to be cleaned",
            },
            {
                "id": "cleaner_safety",
                "ok": not cleaner_in_occupied,
                "label": "No cleaner inside a guest's room",
                "detail": "Strictly blocked before every dispatch",
            },
            {
                "id": "messages_sla",
                "ok": not message_overdue,
                "label": "Every guest message answered on time (30m safety / 2h normal)",
                "detail": f"{sum(1 for m in self.messages.values() if not m.replied)} awaiting reply",
            },
            {
                "id": "repair_sla",
                "ok": not repair_overdue,
                "label": "Broken rooms repaired within 2 hours",
                "detail": f"{len(repair_queue)} waiting for repair",
            },
            {
                "id": "notice_sla",
                "ok": not notice_overdue,
                "label": "Mid-day notice handled before deadline",
                "detail": "Pending actions remain" if active_notices_pending else ("No active notice" if not notices_out else "All notice steps done"),
            },
        ]

        return {
            "hotel_time": self.hotel_time,
            "hotel_minutes": now,
            "day_progress_pct": progress_pct,
            "day_finished": self.day_finished,
            "day_status": self.day_status,
            "bot_status": bot_status,
            "mode": self.mode,
            "health": health,
            "health_reason": health_reason,
            "rooms": rooms_out,
            "bookings": arrivals_out,
            "messages": messages_out,
            "notices": notices_out,
            "staff": {
                "max_cleaners": self.constraints.max_cleaners,
                "clean_paused_until": format_hotel_minutes(self.constraints.clean_paused_until)
                if self.constraints.clean_paused_until is not None and now < self.constraints.clean_paused_until
                else None,
                "repair_available": self.constraints.repair_available
                and not (self.constraints.repair_paused_until is not None and now < self.constraints.repair_paused_until),
                "active_cleaners": active_cleaners,
                "clean_queue": dirty_queue,
                "active_repair": active_repair,
                "repair_queue": repair_queue,
            },
            "safety_checklist": safety_checklist,
            "constraints": {
                "blocked_floors": sorted(self.constraints.blocked_floors),
                "blocked_rooms": sorted(self.constraints.blocked_rooms),
                "vacate_floors": sorted(self.constraints.vacate_floors),
                "vacate_rooms": sorted(self.constraints.vacate_rooms),
                "quiet_avoid_floors": sorted(self.constraints.quiet_avoid_floors),
                "quiet_avoid_rooms": sorted(self.constraints.quiet_avoid_rooms),
                "max_allowed_floor": self.constraints.max_allowed_floor,
                "min_allowed_floor": self.constraints.min_allowed_floor,
                "max_cleaners": self.constraints.max_cleaners,
                "repair_available": self.constraints.repair_available,
                "clean_paused_until": self.constraints.clean_paused_until,
                "repair_paused_until": self.constraints.repair_paused_until,
                "paused": self.constraints.paused,
            },
            "metrics": {
                "staying_move_count": self.staying_move_count,
                "unnecessary_moves_count": self.unnecessary_moves_count,
                "staying_moves": list(self.staying_moves[-20:]),
            },
            "action_log": [a.model_dump() for a in reversed(self.action_log[-60:])],
        }

    def save_snapshot(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "hotel_time": self.hotel_time,
                "hotel_minutes": self.hotel_minutes,
                "day_finished": self.day_finished,
                "event_cursor": self.event_cursor,
                "run_fingerprint": self.run_fingerprint,
                "first_event_anchor": self.first_event_anchor,
                "initial_booking_anchors": self.initial_booking_anchors,
                "seen_event_ids": sorted(self.seen_event_ids),
                "replied_message_ids": sorted(self.replied_message_ids),
                "staying_move_count": self.staying_move_count,
                "unnecessary_moves_count": self.unnecessary_moves_count,
                "staying_moves": list(self.staying_moves[-100:]),
                "rooms": {k: v.model_dump(mode="json") for k, v in self.rooms.items()},
                "bookings": {k: v.model_dump(mode="json") for k, v in self.bookings.items()},
                "messages": {k: v.model_dump(mode="json") for k, v in self.messages.items()},
                "notices": [n.model_dump(mode="json") for n in self.notices],
                "constraints": self.constraints.model_dump(mode="json"),
                "pending_comment_bookings": sorted(self.pending_comment_bookings),
                "pending_messages": list(self.pending_messages),
                "pending_notices": list(self.pending_notices),
                "action_log": [a.model_dump(mode="json") for a in self.action_log[-80:]],
            }
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.state_path)
        except Exception as exc:
            logger.warning("Failed saving state snapshot: %s", exc)

    def try_restore_snapshot(
        self,
        fingerprint: str,
        current_minutes: int | None,
        *,
        first_events: list[dict[str, Any]] | None = None,
        current_bookings: list[BookingState] | None = None,
    ) -> bool:
        if not self.state_path or not self.state_path.exists():
            return False
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            saved_min = data.get("hotel_minutes")
            if current_minutes is not None and saved_min is not None and current_minutes + 30 < saved_min:
                return False

            saved_ev_anchor = data.get("first_event_anchor")
            saved_bk_anchors = data.get("initial_booking_anchors") or {}
            if saved_ev_anchor is not None:
                if not first_events:
                    return False
                e0 = first_events[0]
                e0_data_json = json.dumps(e0.get("data") if isinstance(e0.get("data"), dict) else {}, sort_keys=True, default=str)
                if (
                    e0.get("event_id") != saved_ev_anchor.get("event_id")
                    or str(e0.get("type") or "").strip() != saved_ev_anchor.get("type")
                    or e0.get("occurred_at") != saved_ev_anchor.get("occurred_at")
                    or e0_data_json != saved_ev_anchor.get("data_json")
                ):
                    return False
            elif saved_bk_anchors and current_bookings is not None:
                cur_pairs = {(b.booking_id, b.guest) for b in current_bookings}
                saved_pairs = set(saved_bk_anchors.items())
                if not (cur_pairs & saved_pairs):
                    return False
            elif data.get("run_fingerprint") != fingerprint:
                return False

            self.hotel_time = data.get("hotel_time", self.hotel_time)
            self.hotel_minutes = int(data.get("hotel_minutes", self.hotel_minutes))
            self.day_finished = bool(data.get("day_finished", False))
            self.event_cursor = data.get("event_cursor", 0)
            self.run_fingerprint = fingerprint
            self.first_event_anchor = saved_ev_anchor
            self.initial_booking_anchors = dict(saved_bk_anchors)
            self.seen_event_ids = set(data.get("seen_event_ids", []))
            self.replied_message_ids = set(data.get("replied_message_ids", []))
            self.staying_move_count = int(data.get("staying_move_count", 0))
            self.unnecessary_moves_count = int(data.get("unnecessary_moves_count", 0))
            self.staying_moves = list(data.get("staying_moves", []))
            self.rooms = {k: RoomState(**v) for k, v in data.get("rooms", {}).items()}
            self.bookings = {k: BookingState(**v) for k, v in data.get("bookings", {}).items()}
            self.messages = {k: MessageRecord(**v) for k, v in data.get("messages", {}).items()}
            for m in self.messages.values():
                if m.replied:
                    self.replied_message_ids.add(m.message_id)
            self.notices = [NoticeRecord(**n) for n in data.get("notices", [])]
            self.constraints = OperationalConstraints(**data.get("constraints", {}))
            self.pending_comment_bookings = set(data.get("pending_comment_bookings", []))
            self.pending_messages = list(data.get("pending_messages", []))
            self.pending_notices = list(data.get("pending_notices", []))
            self.action_log = [ActionLogEntry(**a) for a in data.get("action_log", [])]
            logger.info("Restored persisted hotel state at cursor=%s (%s)", self.event_cursor, format_hotel_minutes(self.hotel_minutes))
            return True
        except Exception as exc:
            logger.warning("Failed restoring state snapshot, starting fresh: %s", exc)
            return False
