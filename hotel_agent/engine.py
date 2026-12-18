from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .api_client import DayNotRunningError, HotelApiClient, HotelApiError
from .config import Settings
from .models import (
    NormalizedStatus,
    NoticeActionPlan,
    format_hotel_minutes,
    parse_hotel_minutes,
)
from .nlp import HotelNLP, is_urgent_safety_text
from .scheduler import HotelScheduler
from .state_store import StateStore

logger = logging.getLogger(__name__)


class HotelEngine:
    """Async real-time control loop coordinating API polling, NLP, scheduling, and overrides."""

    def __init__(
        self,
        settings: Settings,
        api: HotelApiClient,
        nlp: HotelNLP,
        state: StateStore | None = None,
        scheduler: HotelScheduler | None = None,
        *,
        enable_desktop_notify: bool = True,
    ) -> None:
        self.settings = settings
        self.api = api
        self.nlp = nlp
        self.state = state or StateStore(settings.state_dir / "current_state.json")
        self.scheduler = scheduler or HotelScheduler(settings)
        self.enable_desktop_notify = enable_desktop_notify

        self.overrides_path: Path = settings.state_dir / "overrides.json"
        self._last_overrides_mtime: float = 0.0
        self._stop_event = asyncio.Event()
        self._force_rooms_refresh = False
        self._last_bookings_refresh_mono: float = 0.0
        self._state_dirty = False

        # Non-blocking background AI tasks & deduplication guards
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._in_flight_comments: set[str] = set()
        self._in_flight_notices: set[str] = set()
        self._in_flight_messages: set[str] = set()
        self._reply_lock = asyncio.Lock()

        # Cooldowns (monotonic timestamp) to avoid hammering 409/busy endpoints
        self._assign_cooldown: dict[str, float] = {}
        self._clean_cooldown: dict[str, float] = {}
        self._repair_cooldown: dict[str, float] = {}
        self._reply_retry_after: dict[str, float] = {}
        self._reply_failures: dict[str, int] = {}

    def stop(self) -> None:
        self._stop_event.set()

    def _track_bg_task(self, coro: Any) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def drain_background_tasks(self, timeout: float = 10.0) -> None:
        if not self._bg_tasks:
            return
        pending = list(self._bg_tasks)
        await asyncio.wait(pending, timeout=timeout)

    @staticmethod
    def _is_day_finished(status_data: dict[str, Any]) -> bool:
        if status_data.get("finished") is True or status_data.get("day_finished") is True:
            return True
        st = str(status_data.get("status") or "").strip().lower()
        return st in {"finished", "completed", "ended", "closed"}

    def _compute_run_fingerprint(self, bookings: list[Any], first_events: list[dict[str, Any]]) -> str:
        booking_sigs = sorted(
            (b.booking_id, b.guest, b.room_type, b.arrival_time, b.comment)
            for b in bookings[:20]
        )
        ev_sig = [
            (e.get("event_id"), e.get("type"), e.get("occurred_at"), e.get("data"))
            for e in first_events[:5]
        ]
        raw = json.dumps({"bookings": booking_sigs, "events": ev_sig}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    async def initialize(self, *, wait_for_day: bool = False, fresh: bool = False) -> None:
        rooms: list[Any] = []
        bookings: list[Any] = []
        first_events: list[dict[str, Any]] = []
        next_cursor: int | str = 0

        while not self._stop_event.is_set():
            try:
                status_data = await self.api.get_status()
                self.state.last_sync_ok = True
                self.state.last_api_error = None
                self.state.status_raw = status_data
                self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
                is_fin = self._is_day_finished(status_data)
                if is_fin and wait_for_day:
                    self.state.day_status = "waiting_to_start"
                    logger.info("Previous hotel day finished — waiting for a new hotel day to start on the interview page...")
                    await asyncio.sleep(4.0)
                    continue
                self.state.day_finished = is_fin
                self.state.day_status = "finished" if is_fin else "running"
                rooms = await self.api.get_rooms()
                bookings = await self.api.get_bookings()
                first_events, next_cursor = await self.api.get_events(after=0)
                self.state.last_sync_ok = True
                self.state.last_api_error = None
                break
            except DayNotRunningError:
                self.state.last_sync_ok = True
                self.state.last_api_error = None
                self.state.day_status = "waiting_to_start"
                if not wait_for_day:
                    raise
                logger.info("Waiting for hotel day to start on the interview page...")
                await asyncio.sleep(4.0)
            except HotelApiError as exc:
                if not wait_for_day or exc.status_code in {401, 403}:
                    raise
                self.state.last_sync_ok = False
                self.state.last_api_error = str(exc)
                logger.warning("Transient API error while waiting for hotel day to start (%s); retrying in 4s", exc)
                await asyncio.sleep(4.0)

        if self._stop_event.is_set():
            return

        fingerprint = self._compute_run_fingerprint(bookings, first_events)

        restored = (
            False
            if fresh
            else self.state.try_restore_snapshot(
                fingerprint,
                self.api.last_hotel_minutes,
                first_events=first_events,
                current_bookings=bookings,
            )
        )
        if not restored:
            self.state.run_fingerprint = fingerprint
            self.state.sync_rooms_from_api(rooms)
            self.state.merge_hourly_bookings(bookings)
            for ev in first_events:
                self.state.apply_event(ev)
            self.state.event_cursor = next_cursor
            # Drain remaining historical events if >50 happened before start
            while first_events and next_cursor != 0 and not self._stop_event.is_set():
                prev_cursor = next_cursor
                batch, next_cursor = await self.api.get_events(after=prev_cursor)
                if not batch or next_cursor == prev_cursor:
                    break
                for ev in batch:
                    self.state.apply_event(ev)
                self.state.event_cursor = next_cursor
                first_events = batch
        else:
            self.state.sync_rooms_from_api(rooms)
            self.state.merge_hourly_bookings(bookings)
            await self._poll_events()

        self._last_bookings_refresh_mono = time.monotonic()

        self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
        self.state.expire_constraints_if_needed(self.state.hotel_minutes)
        self._dispatch_pending_nlp()
        self.state.save_snapshot()
        logger.info(
            "Initialized engine at hotel_time=%s (%s rooms, %s bookings, cursor=%s)",
            self.state.hotel_time,
            len(self.state.rooms),
            len(self.state.bookings),
            self.state.event_cursor,
        )

    async def run(self, *, wait_for_day: bool = False, fresh: bool = False) -> None:
        await self.initialize(wait_for_day=wait_for_day, fresh=fresh)

        last_events_poll = 0.0
        last_rooms_poll = time.monotonic()
        last_bookings_poll = time.monotonic()
        last_status_poll = time.monotonic()
        last_snapshot_save = time.monotonic()

        while not self._stop_event.is_set() and not self.state.day_finished:
            now_mono = time.monotonic()

            try:
                # 1. Hot-reload manual overrides if file modified
                await self._check_overrides_file()

                # 2. Poll /events frequently
                if now_mono - last_events_poll >= self.settings.event_poll_interval_sec:
                    await self._poll_events()
                    last_events_poll = time.monotonic()

                # 3. Poll /rooms periodically or right after moves
                if self._force_rooms_refresh or (
                    now_mono - last_rooms_poll >= self.settings.rooms_poll_interval_sec
                ):
                    rooms = await self.api.get_rooms()
                    self.state.sync_rooms_from_api(rooms)
                    self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
                    self._force_rooms_refresh = False
                    last_rooms_poll = time.monotonic()

                # 4. Poll /bookings sparingly (hourly snapshot on server)
                if now_mono - last_bookings_poll >= self.settings.bookings_poll_interval_sec:
                    bookings = await self.api.get_bookings()
                    self.state.merge_hourly_bookings(bookings)
                    self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
                    last_bookings_poll = time.monotonic()

                # 5. Poll /status to detect end of day
                status_interval = (
                    4.0
                    if self.state.hotel_minutes >= 21 * 60 + 35
                    else self.settings.status_poll_interval_sec
                )
                if now_mono - last_status_poll >= status_interval:
                    status_data = await self.api.get_status()
                    self.state.status_raw = status_data
                    self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
                    self.state.day_finished = self._is_day_finished(status_data)
                    last_status_poll = time.monotonic()

                # 6. Expire any temporary notice windows
                if self.state.expire_constraints_if_needed(self.state.hotel_minutes):
                    self._state_dirty = True

                # 7. Dispatch pending comments, notices, and guest messages WITHOUT blocking the fast loop
                self._dispatch_pending_nlp()

                # 8. Run deterministic scheduler and execute hotel API mutations
                await self.step_schedule()

                self.state.last_sync_ok = True
                self.state.last_api_error = None

                # 9. Persist state on mutation or periodically
                if self._state_dirty or (time.monotonic() - last_snapshot_save >= 4.0):
                    self.state.save_snapshot()
                    self._state_dirty = False
                    last_snapshot_save = time.monotonic()

            except DayNotRunningError:
                logger.info("Hotel day ended or is no longer running (409/410).")
                self.state.day_finished = True
                self.state.day_status = "finished"
                self.state.last_sync_ok = True
                self.state.last_api_error = None
                break
            except Exception as exc:
                self.state.last_sync_ok = False
                self.state.last_api_error = str(exc)
                logger.exception("Error in engine tick: %s", exc)

            await asyncio.sleep(0.25)

        await self.drain_background_tasks(timeout=3.0)
        if self.state.day_finished:
            self.state.day_status = "finished"
        self.state.save_snapshot()
        logger.info("HotelEngine stopped (day_finished=%s, hotel_time=%s)", self.state.day_finished, self.state.hotel_time)

    async def run_single_tick(self) -> None:
        """Deterministic tick used by tests: poll -> dispatch NLP -> drain AI -> schedule."""
        await self._poll_events()
        rooms = await self.api.get_rooms()
        self.state.sync_rooms_from_api(rooms)
        self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
        self.state.expire_constraints_if_needed(self.state.hotel_minutes)
        self._dispatch_pending_nlp()
        await self.drain_background_tasks()
        await self.step_schedule()
        status_data = await self.api.get_status()
        self.state.status_raw = status_data
        self.state.day_finished = self._is_day_finished(status_data)
        self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
        self.state.save_snapshot()

    async def _poll_events(self) -> None:
        while not self._stop_event.is_set():
            prev = self.state.event_cursor
            events, next_cursor = await self.api.get_events(after=prev)
            self.state.update_clock(self.api.last_hotel_time, self.api.last_hotel_minutes)
            if not events:
                if next_cursor != prev:
                    self.state.event_cursor = next_cursor
                break
            for ev in events:
                applied = self.state.apply_event(ev)
                if applied:
                    logger.info(
                        "[%s] Event #%s %s: %s",
                        self.state.hotel_time,
                        ev.get("event_id"),
                        ev.get("type"),
                        ev.get("data"),
                    )
                else:
                    logger.debug(
                        "[%s] Ignored duplicate Event #%s %s",
                        self.state.hotel_time,
                        ev.get("event_id"),
                        ev.get("type"),
                    )
            self.state.event_cursor = next_cursor
            self._state_dirty = True
            if len(events) < 50 or next_cursor == prev:
                break

    def _dispatch_pending_nlp(self) -> None:
        # Rule A11: Log explicit assumption for any active booking carrying children (> 0)
        for b in self.state.bookings.values():
            if (
                b.children > 0
                and not b.children_assumption_logged
                and b.status not in {NormalizedStatus.CANCELLED, NormalizedStatus.CHECKED_OUT}
            ):
                b.children_assumption_logged = True
                logger.info(
                    "[%s] Booking %s (%s) children=%d: assumption=follow booked room_type=%s%s without guessing beyond stated rules.",
                    self.state.hotel_time,
                    b.booking_id,
                    b.guest,
                    b.children,
                    b.room_type,
                    f" and comment({b.comment!r})" if b.comment else "",
                )

        # 1. Comments: apply deterministic rule constraints in 0ms; optionally refine with LLM in background
        while self.state.pending_comment_bookings:
            bid = self.state.pending_comment_bookings.pop()
            b = self.state.bookings.get(bid)
            if not b:
                continue
            reqs = self.nlp.analyze_comment_rules(b, self.state.bookings)
            b.comment_reqs = reqs
            b.last_comment_analyzed = b.comment
            self._state_dirty = True
            logger.info(
                "[%s] Parsed comment for %s (%s): %s",
                self.state.hotel_time,
                b.booking_id,
                reqs.parsed_by,
                reqs.model_dump(exclude_none=True),
            )
            if self.nlp.llm.enabled and b.comment.strip() and bid not in self._in_flight_comments:
                self._in_flight_comments.add(bid)
                self._track_bg_task(self._bg_enrich_comment(bid, b.comment))

        # 2. Notices (URGENT - 25 pts): alert & apply rule plan in 0ms, enrich with LLM in background
        while self.state.pending_notices:
            nid = self.state.pending_notices.pop(0)
            notice = next((n for n in self.state.notices if n.notice_id == nid), None)
            if not notice or notice.applied:
                continue
            self._alert_notice(notice.text)
            rule_plan = self.nlp.analyze_notice_rules(notice, self.state)
            self.state.apply_notice_plan(notice, rule_plan)
            self._state_dirty = True
            self.state.log_action(
                "notice_analyzed",
                {
                    "notice_id": nid,
                    "text": notice.text,
                    "plan": rule_plan.model_dump(),
                },
                summary=f"Received urgent hotel notice and planned response: {rule_plan.summary}",
            )
            logger.warning(
                "APPLIED NOTICE PLAN (%s): %s",
                rule_plan.analyzed_by,
                rule_plan.model_dump(exclude_none=True),
            )
            if self.nlp.llm.enabled and nid not in self._in_flight_notices:
                self._in_flight_notices.add(nid)
                self._track_bg_task(self._bg_enrich_notice(nid))

        # 3. Guest Messages: prioritize safety messages first, apply immediate repair/move side effects in 0ms,
        #    and send replies in background tasks so the time-critical loop never stalls on LLM calls!
        if self.state.pending_messages:
            now_mono = time.monotonic()
            remaining: list[str] = []
            ready_to_launch: list[tuple[int, int, str]] = []

            for mid in self.state.pending_messages:
                msg = self.state.messages.get(mid)
                if not msg or msg.replied or mid in self.state.replied_message_ids:
                    continue
                if mid in self._in_flight_messages:
                    remaining.append(mid)
                    continue
                retry_at = self._reply_retry_after.get(mid, 0.0)
                if retry_at > now_mono:
                    remaining.append(mid)
                    continue
                urgent = 0 if is_urgent_safety_text(msg.text) else 1
                ready_to_launch.append((urgent, msg.received_at, mid))

            self.state.pending_messages = remaining
            ready_to_launch.sort()

            for _, _, mid in ready_to_launch:
                msg = self.state.messages.get(mid)
                if not msg:
                    continue
                booking = self.state.bookings.get(msg.booking_id) if msg.booking_id else None
                room = self.state.rooms.get(booking.room) if (booking and booking.room) else None
                rule_analysis = self.nlp.analyze_message_rules(msg, booking, room, self.state)
                if msg.analysis is None:
                    msg.analysis = rule_analysis
                self._apply_message_side_effects(msg, rule_analysis, booking, room)

                self._in_flight_messages.add(mid)
                self._track_bg_task(self._bg_handle_message(mid))

    def _apply_message_side_effects(
        self,
        msg: Any,
        analysis: Any,
        booking: Any,
        room: Any,
    ) -> None:
        if analysis.updated_arrival_minutes is not None and booking:
            booking.comment_reqs.updated_arrival_minutes = analysis.updated_arrival_minutes

        if analysis.noise_room and analysis.noise_room in self.state.rooms:
            self.state.rooms[analysis.noise_room].noisy_reported = True

        if analysis.needs_repair and analysis.repair_room and analysis.repair_room in self.state.rooms:
            rm = self.state.rooms[analysis.repair_room]
            rm.needs_repair = True
            rm.repair_reason = analysis.repair_reason or "guest_reported_broken"
            if rm.repair_reported_at is None:
                rm.repair_reported_at = msg.received_at
            if analysis.repair_is_safety:
                rm.repair_safety = True

        if analysis.should_move_guest and booking and booking.status == NormalizedStatus.STAYING:
            if room:
                room.uninhabitable = True
            booking.needs_move_reason = analysis.move_reason or "safety_or_uninhabitable"

    async def _bg_enrich_comment(self, bid: str, original_comment: str) -> None:
        try:
            b = self.state.bookings.get(bid)
            if not b or b.comment != original_comment:
                return
            reqs = await self.nlp.analyze_comment(b, self.state.bookings)
            if reqs.parsed_by == "rules":
                logger.info(
                    "[%s] Comment fallback (rules) active for %s; assumption=%s",
                    self.state.hotel_time,
                    bid,
                    reqs.conflict_resolved_note or "keyword_rules_fallback",
                )
            if b.comment == original_comment:
                b.comment_reqs = reqs
                b.last_comment_analyzed = b.comment
                self._state_dirty = True
                logger.info("[%s] Enriched comment for %s (%s)", self.state.hotel_time, bid, reqs.parsed_by)
        except Exception as exc:
            logger.warning("Background comment enrichment failed for %s: %s", bid, exc)
        finally:
            self._in_flight_comments.discard(bid)

    async def _bg_enrich_notice(self, nid: str) -> None:
        try:
            notice = next((n for n in self.state.notices if n.notice_id == nid), None)
            if not notice or notice.expired:
                return
            plan = await self.nlp.analyze_notice(notice, self.state)
            if plan.analyzed_by == "rules":
                logger.info(
                    "[%s] Notice %s using keyword-rule fallback (LLM unavailable/slow); needs_human_review=%s",
                    self.state.hotel_time,
                    nid,
                    plan.needs_human_review,
                )
            self.state.apply_notice_plan(notice, plan)
            self._state_dirty = True
            self.state.log_action(
                "notice_enriched",
                {"notice_id": nid, "plan": plan.model_dump()},
                summary=f"Updated notice plan: {plan.summary}",
            )
            logger.warning(
                "ENRICHED NOTICE PLAN (%s): %s",
                plan.analyzed_by,
                plan.model_dump(exclude_none=True),
            )
        except Exception as exc:
            logger.warning("Background notice enrichment failed for %s: %s", nid, exc)
        finally:
            self._in_flight_notices.discard(nid)

    async def _bg_handle_message(self, mid: str) -> None:
        try:
            msg = self.state.messages.get(mid)
            if not msg or msg.replied or mid in self.state.replied_message_ids:
                return
            booking = self.state.bookings.get(msg.booking_id) if msg.booking_id else None
            room = self.state.rooms.get(booking.room) if (booking and booking.room) else None

            analysis = await self.nlp.analyze_message(msg, booking, room, self.state)
            if analysis.analyzed_by == "rules":
                logger.info(
                    "[%s] Message %s using keyword-rule fallback (LLM unavailable/slow).",
                    self.state.hotel_time,
                    mid,
                )
            msg.analysis = analysis
            self._apply_message_side_effects(msg, analysis, booking, room)

            async with self._reply_lock:
                if msg.replied or mid in self.state.replied_message_ids:
                    return
                try:
                    await self.api.reply_message(
                        msg.message_id,
                        analysis.reply_text,
                        analysis.topics,
                        analysis.escalate,
                    )
                    msg.replied = True
                    msg.replied_at = self.state.hotel_minutes
                    self.state.replied_message_ids.add(mid)
                    msg.reply_payload = {
                        "text": analysis.reply_text,
                        "topics": analysis.topics,
                        "escalate": analysis.escalate,
                    }
                    self._state_dirty = True
                    self.state.save_snapshot()
                    guest_label = (booking.guest if booking and booking.guest else msg.booking_id) or "Guest"
                    esc_note = " — marked Manager needed" if analysis.escalate else ""
                    topic_str = ", ".join(t.replace("_", " ") for t in analysis.topics)
                    self.state.log_action(
                        "reply",
                        {
                            "message_id": msg.message_id,
                            "booking_id": msg.booking_id,
                            "topics": analysis.topics,
                            "escalate": analysis.escalate,
                            "text": analysis.reply_text,
                        },
                        summary=f"Answered message from {guest_label} ({topic_str}){esc_note}.",
                    )
                    logger.info(
                        "[%s] Replied %s (topics=%s, escalate=%s): %s",
                        self.state.hotel_time,
                        msg.message_id,
                        analysis.topics,
                        analysis.escalate,
                        analysis.reply_text,
                    )
                except HotelApiError as exc:
                    if exc.status_code in {404, 409}:
                        # 409 = already replied (e.g. attempt 1 succeeded before a 504 gateway timeout); never duplicate /reply
                        msg.replied = True
                        msg.replied_at = msg.replied_at or self.state.hotel_minutes
                        self.state.replied_message_ids.add(mid)
                        if msg.reply_payload is None:
                            msg.reply_payload = {
                                "text": analysis.reply_text,
                                "topics": analysis.topics,
                                "escalate": analysis.escalate,
                            }
                        self._state_dirty = True
                        self.state.save_snapshot()
                        guest_label = (booking.guest if booking and booking.guest else msg.booking_id) or "Guest"
                        logger.info(
                            "[%s] Reply to %s (%s) already recorded on server (%s).",
                            self.state.hotel_time,
                            msg.message_id,
                            guest_label,
                            exc.message,
                        )
                        self.state.log_action(
                            "reply",
                            {
                                "message_id": msg.message_id,
                                "booking_id": msg.booking_id,
                                "topics": analysis.topics,
                                "escalate": analysis.escalate,
                                "text": analysis.reply_text,
                            },
                            summary=f"Reply to {guest_label} confirmed on hotel system.",
                        )
                    else:
                        fails = self._reply_failures.get(mid, 0) + 1
                        self._reply_failures[mid] = fails
                        if fails < 5 and mid not in self.state.pending_messages:
                            self._reply_retry_after[mid] = time.monotonic() + min(2.0 * fails, 10.0)
                            self.state.pending_messages.append(mid)
                        self.state.log_action(
                            "reply",
                            {"message_id": msg.message_id},
                            success=False,
                            error=str(exc),
                        )
                        logger.error("Failed replying to %s: %s", msg.message_id, exc)
        finally:
            self._in_flight_messages.discard(mid)

    @staticmethod
    def _explain_assignment(b: Any, rm: Any, old_room: str | None, reason: str, was_staying: bool) -> str:
        guest = b.guest or b.booking_id
        why_parts: list[str] = []
        if b.requires_step_free():
            why_parts.append("they need step-free access on Floor 1")
        if b.comment_reqs.min_room_type and b.comment_reqs.min_room_type != b.room_type:
            why_parts.append(f"their comment requested a {b.comment_reqs.min_room_type} room")
        if b.comment_reqs.prefer_high_floor and rm.floor >= 3:
            why_parts.append("they asked for a high floor")
        if b.comment_reqs.quiet_needed:
            why_parts.append("they asked for a quiet room")
        if b.comment_reqs.near_guest_or_booking:
            why_parts.append("they asked to stay near their companion")

        if reason.startswith("move:notice"):
            return f"Moved {guest} from Room {old_room} to Room {rm.room} because of the hotel notice."
        if reason.startswith("move:safety"):
            return f"Moved {guest} from Room {old_room} to Room {rm.room} because of a safety issue."
        if reason.startswith("move:step_free") or reason.startswith("move:booking_changed_step_free"):
            return f"Moved {guest} from Room {old_room} to Room {rm.room} because they need step-free access on Floor 1."
        if reason.startswith("move:"):
            return f"Moved {guest} from Room {old_room} to Room {rm.room} ({reason.replace('move:', '').replace('_', ' ')})."
        if was_staying and old_room and old_room != rm.room:
            return f"Moved {guest} from Room {old_room} to Room {rm.room}."

        why_text = " and ".join(why_parts) if why_parts else f"it matches their {b.room_type} booking"
        if reason.startswith("preassign"):
            return f"Reserved Room {rm.room} for arriving guest {guest} because {why_text}."
        if reason == "swap_free_needed_room":
            return f"Swapped unarrived booking {guest} to Room {rm.room} to free a Floor 1 room for a waiting guest."
        return f"Gave Room {rm.room} to {guest} because {why_text}."

    async def _hydrate_missing_bookings_if_needed(self) -> None:
        """If any arriving/waiting/imminent booking is only an unhydrated event stub, fetch all /bookings pages first."""
        now_mono = time.monotonic()
        if now_mono - self._last_bookings_refresh_mono < 4.0:
            return
        now = self.state.hotel_minutes
        needs_hydration = any(
            not b.has_full_record
            and (
                b.status == NormalizedStatus.ARRIVED_WAITING
                or (
                    b.status == NormalizedStatus.CONFIRMED
                    and (b.effective_arrival_minutes() is None or (b.effective_arrival_minutes() or 0) <= now + self.settings.preassign_lead_minutes + 15)
                )
            )
            for b in self.state.bookings.values()
        )
        if not needs_hydration:
            return
        self._last_bookings_refresh_mono = now_mono
        try:
            bookings = await self.api.get_bookings()
            self.state.merge_hourly_bookings(bookings)
            self._dispatch_pending_nlp()
            self._state_dirty = True
            logger.info("Hydrated missing booking metadata from GET /bookings (%d total)", len(bookings))
        except Exception as exc:
            logger.debug("On-demand booking hydration skipped/failed: %s", exc)

    async def step_schedule(self) -> None:
        await self._hydrate_missing_bookings_if_needed()
        actions = self.scheduler.plan_actions(self.state)
        now_mono = time.monotonic()

        for booking_id, room_str, reason in actions.assignments:
            b = self.state.bookings.get(booking_id)
            rm = self.state.rooms.get(room_str)
            if not b or not rm:
                continue
            if self._assign_cooldown.get(booking_id, 0.0) > now_mono:
                continue
            if b.status == NormalizedStatus.CONFIRMED and b.room == room_str:
                continue
            ok, val_err = self.state.validate_assignment(b, rm)
            if not ok:
                logger.warning("Blocked invalid assignment %s -> %s: %s", booking_id, room_str, val_err)
                continue
            try:
                await self.api.assign_room(booking_id, room_str)
                old_room = b.room
                was_staying = b.status == NormalizedStatus.STAYING
                move_num: int | None = None
                if was_staying and old_room and old_room != room_str:
                    move_num = self.state.record_staying_move(
                        booking_id, b.guest, old_room, room_str, reason
                    )
                    if old_room in self.state.rooms:
                        self.state.rooms[old_room].occupied_by = None
                        self.state.rooms[old_room].clean = False
                        if self.state.rooms[old_room].dirty_since is None:
                            self.state.rooms[old_room].dirty_since = self.state.hotel_minutes
                    self._force_rooms_refresh = True

                b.room = room_str
                b.needs_move_reason = None
                if b.status == NormalizedStatus.ARRIVED_WAITING:
                    b.status = NormalizedStatus.STAYING
                    b.status_raw = "staying"
                    b.checked_in_at = self.state.hotel_minutes
                    b.arrived_at = None
                    rm.occupied_by = b.booking_id
                elif b.status == NormalizedStatus.STAYING:
                    rm.occupied_by = b.booking_id

                summary = self._explain_assignment(b, rm, old_room, reason, was_staying)
                if move_num is not None:
                    summary = f"[Move #{move_num}] {summary}"
                self._state_dirty = True
                self.state.log_action(
                    "assign",
                    {
                        "booking_id": booking_id,
                        "guest": b.guest,
                        "room": room_str,
                        "old_room": old_room,
                        "reason": reason,
                        "move_number": move_num,
                    },
                    summary=summary,
                )
                if move_num is not None:
                    logger.warning(
                        "[%s] STAYING MOVE #%d: %s (%s) %s -> %s (reason=%s)",
                        self.state.hotel_time,
                        move_num,
                        booking_id,
                        b.guest,
                        old_room,
                        room_str,
                        reason,
                    )
                else:
                    logger.info(
                        "[%s] Assigned %s (%s) -> room %s (%s)",
                        self.state.hotel_time,
                        booking_id,
                        b.guest,
                        room_str,
                        reason,
                    )
            except HotelApiError as exc:
                self._assign_cooldown[booking_id] = time.monotonic() + 2.0
                self.state.log_action(
                    "assign",
                    {"booking_id": booking_id, "room": room_str, "reason": reason},
                    summary=f"Failed to assign Room {room_str} to {b.guest or booking_id}: {exc.message}",
                    success=False,
                    error=str(exc),
                )
                logger.error("Failed assigning %s -> %s: %s", booking_id, room_str, exc)

        for room_str, reason in actions.repairs:
            rm = self.state.rooms.get(room_str)
            if not rm or rm.repair_in_progress:
                continue
            if self._repair_cooldown.get(room_str, 0.0) > now_mono:
                continue
            if any(r.repair_in_progress for r in self.state.rooms.values()):
                continue
            try:
                await self.api.repair_room(room_str)
                rm.repair_in_progress = True
                rm.repair_started_at = self.state.hotel_minutes
                self._state_dirty = True
                safety_txt = "urgently (safety risk) " if rm.repair_safety else ""
                self.state.log_action(
                    "repair",
                    {"room": room_str, "reason": reason},
                    summary=f"Sent repair person {safety_txt}to Room {room_str} because of reported issue ({reason[:55]}).",
                )
                logger.info("[%s] Dispatched repair -> room %s (%s)", self.state.hotel_time, room_str, reason)
            except HotelApiError as exc:
                self._repair_cooldown[room_str] = time.monotonic() + 2.5
                if exc.status_code == 409:
                    self._force_rooms_refresh = True
                    logger.warning("[%s] Repair dispatch skipped/already active for %s: %s", self.state.hotel_time, room_str, exc.message)
                else:
                    self.state.log_action("repair", {"room": room_str, "reason": reason}, success=False, error=str(exc))
                    logger.error("Failed dispatching repair to %s: %s", room_str, exc)

        for room_str, reason in actions.cleans:
            rm = self.state.rooms.get(room_str)
            if not rm:
                continue
            if self._clean_cooldown.get(room_str, 0.0) > now_mono:
                continue
            ok, val_err = self.state.validate_clean_dispatch(rm)
            if not ok:
                logger.debug("Skipped clean %s: %s", room_str, val_err)
                continue
            try:
                await self.api.clean_room(room_str)
                rm.cleaner_inside = True
                rm.cleaning_started_at = self.state.hotel_minutes
                self._state_dirty = True
                dirty_m = max(0, self.state.hotel_minutes - (rm.dirty_since or self.state.hotel_minutes))
                clean_why = f"it has needed cleaning for {dirty_m} minutes" if dirty_m > 0 else "to prepare it for arriving guests"
                self.state.log_action(
                    "clean",
                    {"room": room_str, "reason": reason},
                    summary=f"Sent a cleaner to Room {room_str} because {clean_why}.",
                )
                logger.info("[%s] Dispatched cleaner -> room %s (%s)", self.state.hotel_time, room_str, reason)
            except HotelApiError as exc:
                self._clean_cooldown[room_str] = time.monotonic() + 2.5
                if exc.status_code == 409:
                    self._force_rooms_refresh = True
                    if "already" in exc.message.lower() and "cleaner" in exc.message.lower():
                        rm.cleaner_inside = True
                        if rm.cleaning_started_at is None:
                            rm.cleaning_started_at = self.state.hotel_minutes
                    logger.warning("[%s] Cleaner dispatch conflict/already inside %s: %s", self.state.hotel_time, room_str, exc.message)
                else:
                    self.state.log_action("clean", {"room": room_str, "reason": reason}, success=False, error=str(exc))
                    logger.error("Failed dispatching cleaner to %s: %s", room_str, exc)

    def _alert_notice(self, text: str) -> None:
        banner = (
            "\n" + "=" * 72 + "\n"
            f"URGENT HOTEL NOTICE AT {self.state.hotel_time}:\n{text}\n"
            + "=" * 72 + "\n"
        )
        print(banner, flush=True)
        try:
            notice_log = self.settings.log_dir / "notices.log"
            notice_log.parent.mkdir(parents=True, exist_ok=True)
            with notice_log.open("a", encoding="utf-8") as f:
                f.write(f"[{self.state.hotel_time}] {text}\n")
        except Exception:
            pass

        if self.enable_desktop_notify and sys.platform == "darwin":
            try:
                safe_txt = text.replace('"', "'")[:180]
                subprocess.Popen(
                    [
                        "osascript",
                        "-e",
                        f'display notification "{safe_txt}" with title "Hotel Notice ({self.state.hotel_time})" sound name "Glass"',
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass

    async def _check_overrides_file(self) -> None:
        if not self.overrides_path.exists():
            return
        try:
            mtime = self.overrides_path.stat().st_mtime
            if mtime <= self._last_overrides_mtime:
                return
            self._last_overrides_mtime = mtime
            data = json.loads(self.overrides_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed reading overrides.json: %s", exc)
            return

        if not isinstance(data, dict):
            return

        c = self.state.constraints
        if "paused" in data:
            c.paused = bool(data["paused"])
        if data.get("clear_constraints"):
            c.blocked_floors.clear()
            c.blocked_rooms.clear()
            c.vacate_floors.clear()
            c.vacate_rooms.clear()
            c.quiet_avoid_floors.clear()
            c.quiet_avoid_rooms.clear()
            c.max_allowed_floor = None
            c.min_allowed_floor = None
            c.max_cleaners = 2
            c.repair_available = True
            for rm in self.state.rooms.values():
                rm.blocked_by_notice = False
                rm.blocked_reason = None

        for key, attr in (
            ("blocked_floors", "blocked_floors"),
            ("vacate_floors", "vacate_floors"),
            ("quiet_avoid_floors", "quiet_avoid_floors"),
        ):
            if isinstance(data.get(key), list):
                setattr(c, attr, {int(x) for x in data[key] if 1 <= int(x) <= 4})

        for key, attr in (
            ("blocked_rooms", "blocked_rooms"),
            ("vacate_rooms", "vacate_rooms"),
            ("quiet_avoid_rooms", "quiet_avoid_rooms"),
        ):
            if isinstance(data.get(key), list):
                setattr(c, attr, {str(x) for x in data[key]})

        if "max_cleaners" in data and data["max_cleaners"] is not None:
            c.max_cleaners = int(data["max_cleaners"])
        if "max_allowed_floor" in data:
            c.max_allowed_floor = data["max_allowed_floor"]

        for rm in self.state.rooms.values():
            if rm.room in c.blocked_rooms or rm.floor in c.blocked_floors or rm.room in c.vacate_rooms or rm.floor in c.vacate_floors:
                rm.blocked_by_notice = True
                rm.blocked_reason = "manual_override"

        # Execute one-off manual commands if present and clear them
        cmds = data.pop("commands", None)
        if isinstance(cmds, list) and cmds:
            for cmd in cmds:
                await self._execute_manual_command(cmd)
            self.overrides_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    async def _execute_manual_command(self, cmd: dict[str, Any], *, raise_on_error: bool = False) -> None:
        action = str(cmd.get("action") or "").lower()
        try:
            if action == "assign":
                bid = str(cmd["booking_id"])
                room = str(cmd["room"])
                await self.api.assign_room(bid, room)
                b = self.state.bookings.get(bid)
                guest = b.guest if b and b.guest else bid
                if b:
                    old_room = b.room
                    if b.status == NormalizedStatus.STAYING and old_room and old_room != room:
                        self.state.record_staying_move(bid, guest, old_room, room, "manual_move")
                        if old_room in self.state.rooms:
                            self.state.rooms[old_room].occupied_by = None
                            self.state.rooms[old_room].clean = False
                            self.state.rooms[old_room].dirty_since = self.state.hotel_minutes
                    b.room = room
                    if b.status == NormalizedStatus.ARRIVED_WAITING:
                        b.status = NormalizedStatus.STAYING
                        b.arrived_at = None
                self._force_rooms_refresh = True
                self.state.log_action(
                    "manual_assign",
                    {"booking_id": bid, "room": room},
                    summary=f"Staff manually gave Room {room} to {guest}.",
                )
            elif action == "clean":
                room = str(cmd["room"])
                await self.api.clean_room(room)
                if room in self.state.rooms:
                    self.state.rooms[room].cleaner_inside = True
                    self.state.rooms[room].cleaning_started_at = self.state.hotel_minutes
                self.state.log_action(
                    "manual_clean",
                    {"room": room},
                    summary=f"Staff manually sent a cleaner to Room {room}.",
                )
            elif action == "repair":
                room = str(cmd["room"])
                await self.api.repair_room(room)
                if room in self.state.rooms:
                    self.state.rooms[room].repair_in_progress = True
                    self.state.rooms[room].repair_started_at = self.state.hotel_minutes
                self.state.log_action(
                    "manual_repair",
                    {"room": room},
                    summary=f"Staff manually sent the repair person to Room {room}.",
                )
            elif action == "reply":
                mid = str(cmd["message_id"])
                async with self._reply_lock:
                    if mid in self.state.replied_message_ids:
                        raise RuntimeError(f"Message {mid} already replied")
                    await self.api.reply_message(
                        mid,
                        str(cmd["text"]),
                        list(cmd.get("topics", ["question"])),
                        bool(cmd.get("escalate", False)),
                    )
                    self.state.replied_message_ids.add(mid)
                    if mid in self.state.messages:
                        self.state.messages[mid].replied = True
                        self.state.messages[mid].replied_at = self.state.hotel_minutes
                        self.state.messages[mid].reply_payload = {
                            "text": str(cmd["text"]),
                            "topics": list(cmd.get("topics", ["question"])),
                            "escalate": bool(cmd.get("escalate", False)),
                        }
                self.state.log_action(
                    "manual_reply",
                    {"message_id": mid},
                    summary=f"Staff manually replied to message {mid}.",
                )
            else:
                raise ValueError(f"Unknown manual action: {action}")
            self.state.save_snapshot()
        except Exception as exc:
            self.state.log_action(
                f"manual_{action}",
                cmd,
                summary=f"Manual action ({action}) failed: {exc}",
                success=False,
                error=str(exc),
            )
            logger.error("Manual command %s failed: %s", cmd, exc)
            if raise_on_error:
                raise
