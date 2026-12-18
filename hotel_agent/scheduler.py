from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Settings
from .models import (
    ROOM_TYPE_RANK,
    BookingState,
    NormalizedStatus,
    RoomState,
)
from .state_store import StateStore

INFEASIBLE_COST = 1e9


@dataclass
class ScheduledActions:
    assignments: list[tuple[str, str, str]] = field(default_factory=list)  # (booking_id, room, reason)
    cleans: list[tuple[str, str]] = field(default_factory=list)  # (room, reason)
    repairs: list[tuple[str, str]] = field(default_factory=list)  # (room, reason)


class HotelScheduler:
    """Constraint-aware global room matcher, cleaner dispatcher, and repair dispatcher."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def plan_actions(self, state: StateStore) -> ScheduledActions:
        actions = ScheduledActions()
        if state.constraints.paused or not state.rooms:
            return actions

        now = state.hotel_minutes

        # 1. Identify staying guests who have a valid GOOD REASON to move
        staying_movers: list[tuple[BookingState, str]] = []
        occupied_by_staying: dict[str, BookingState] = {}
        for b in state.bookings.values():
            if b.status == NormalizedStatus.STAYING and b.room and b.room in state.rooms:
                occupied_by_staying[b.room] = b
                reason = self._staying_move_reason(b, state.rooms[b.room], state)
                if reason:
                    staying_movers.append((b, reason))

        # 2. Identify non-staying bookings needing room evaluation:
        #    - ARRIVED_WAITING: must get a clean, free, suitable room ASAP (<30m)
        #    - CONFIRMED within preassign window (<=15m) or having an invalid pre-assignment
        #    - CONFIRMED future bookings (lookahead reserve only)
        waiting_bookings: list[BookingState] = []
        imminent_bookings: list[BookingState] = []
        future_bookings: list[BookingState] = []
        locked_preassigned_rooms: set[str] = set()

        for b in state.bookings.values():
            if b.status == NormalizedStatus.ARRIVED_WAITING:
                waiting_bookings.append(b)
            elif b.status == NormalizedStatus.CONFIRMED:
                arr_min = b.effective_arrival_minutes()
                has_valid_preassign = bool(
                    b.room
                    and b.room in state.rooms
                    and self._is_preassigned_room_still_good(b, state.rooms[b.room], state)
                )
                if has_valid_preassign and b.room:
                    locked_preassigned_rooms.add(b.room)
                    continue

                if arr_min is not None and arr_min <= now + self.settings.preassign_lead_minutes:
                    imminent_bookings.append(b)
                else:
                    future_bookings.append(b)

        waiting_bookings.sort(key=lambda b: (b.arrived_at or now, b.booking_id))
        imminent_bookings.sort(key=lambda b: (b.effective_arrival_minutes() or now, b.booking_id))
        future_bookings.sort(key=lambda b: (b.effective_arrival_minutes() or 9999, b.booking_id))

        # Build candidate room pools
        moving_out_rooms = {b.room for b, _ in staying_movers if b.room}
        ready_rooms = [
            rm
            for rm in state.rooms.values()
            if rm.is_ready_for_arrival()
            and rm.room not in locked_preassigned_rooms
            and rm.room not in occupied_by_staying
            and not self._is_blocked_by_constraints(rm, state)
        ]

        # Future-available rooms (for lookahead reservations of Group D only)
        future_rooms = [
            rm
            for rm in state.rooms.values()
            if rm not in ready_rooms
            and rm.room not in locked_preassigned_rooms
            and not rm.uninhabitable
            and not self._is_blocked_by_constraints(rm, state)
            and (
                rm.is_free
                or (
                    rm.occupied_by is not None
                    and rm.room in occupied_by_staying
                    and self._will_checkout_before(occupied_by_staying[rm.room], future_bookings)
                )
            )
        ]

        # Handle staying movers + waiting + imminent jointly with future lookahead!
        active_need: list[tuple[BookingState, str, int]] = []
        for b in waiting_bookings:
            waited = now - (b.arrived_at or now)
            active_need.append((b, "waiting_arrival", 200_000 + waited * 1000))
        for b, reason in staying_movers:
            urgency = 150_000
            if reason.startswith("notice"):
                urgency = 240_000
                min_dl = min(
                    (
                        n.plan.deadline_minutes
                        for n in state.notices
                        if not n.expired and n.plan and n.plan.deadline_minutes is not None
                    ),
                    default=None,
                )
                if min_dl is not None:
                    urgency += max(0, 180 - max(0, min_dl - now)) * 500
            active_need.append((b, f"move:{reason}", urgency))
        for b in imminent_bookings:
            active_need.append((b, "preassign_imminent", 80_000))

        assigned_rooms_this_tick: set[str] = set()
        if active_need:
            matched = self._solve_joint_assignment(
                active_need=active_need,
                future_bookings=future_bookings,
                ready_rooms=ready_rooms,
                future_rooms=future_rooms,
                state=state,
                now=now,
            )

            for b, kind, _ in active_need:
                chosen_room = matched.get(b.booking_id)
                if not chosen_room or chosen_room in assigned_rooms_this_tick:
                    continue

                # Avoid duplicate /assign if booking is already confirmed on that exact valid room
                if b.status == NormalizedStatus.CONFIRMED and b.room == chosen_room:
                    continue

                rm = state.rooms[chosen_room]
                # Guard: if non-step-free guest wants to take the LAST Floor 1 room while an active cleaner
                # is inside a non-Floor-1 suitable room finishing soon, wait briefly unless urgent!
                if (
                    kind in {"waiting_arrival", "preassign_imminent"}
                    and not b.requires_step_free()
                    and 1 not in b.comment_reqs.required_floors
                    and 1 not in b.comment_reqs.preferred_floors
                    and rm.floor == 1
                    and self._should_hold_off_floor1(b, state, future_bookings, now, kind)
                ):
                    continue

                valid, _ = state.validate_assignment(b, rm)
                if not valid or rm.room in occupied_by_staying:
                    continue

                assigned_rooms_this_tick.add(chosen_room)
                actions.assignments.append((b.booking_id, chosen_room, kind))

        # Check if any waiting guest or staying mover STILL had no suitable room because a CONFIRMED (not arrived)
        # booking holds a pre-assignment that can be swapped to another ready room
        unmatched_urgent = [
            b
            for b in waiting_bookings + [mb for mb, _ in staying_movers]
            if not any(bid == b.booking_id for bid, _, _ in actions.assignments)
        ]
        if unmatched_urgent and locked_preassigned_rooms:
            for wb in unmatched_urgent:
                swap = self._try_find_preassigned_swap(
                    wb, state, locked_preassigned_rooms, assigned_rooms_this_tick, occupied_by_staying
                )
                if swap:
                    holder_bid, holder_new_room, freed_room = swap
                    locked_preassigned_rooms.discard(freed_room)
                    assigned_rooms_this_tick.add(holder_new_room)
                    assigned_rooms_this_tick.add(freed_room)
                    actions.assignments.append((holder_bid, holder_new_room, "swap_free_needed_room"))
                    actions.assignments.append((wb.booking_id, freed_room, "urgent_after_swap"))

        # 3. Schedule Repairs (max 1 concurrent, 45m each, 2h SLA)
        self._schedule_repairs(state, actions, now)

        # 4. Schedule Cleaners (max 2 concurrent by default, 30m each, 4h SLA, NEVER in occupied rooms)
        newly_occupied = {r for _, r, _ in actions.assignments}
        self._schedule_cleaners(state, actions, now, newly_occupied, moving_out_rooms)

        return actions

    def _is_blocked_by_constraints(self, rm: RoomState, state: StateStore) -> bool:
        c = state.constraints
        if rm.blocked_by_notice:
            return True
        if rm.room in c.blocked_rooms or rm.floor in c.blocked_floors:
            return True
        if rm.room in c.vacate_rooms or rm.floor in c.vacate_floors:
            return True
        if c.max_allowed_floor is not None and rm.floor > c.max_allowed_floor:
            return True
        if c.min_allowed_floor is not None and rm.floor < c.min_allowed_floor:
            return True
        return False

    def _staying_move_reason(self, b: BookingState, rm: RoomState, state: StateStore) -> str | None:
        c = state.constraints
        if b.needs_move_reason:
            return b.needs_move_reason
        if rm.uninhabitable:
            return "room_uninhabitable"
        if rm.room in c.vacate_rooms or rm.floor in c.vacate_floors or rm.blocked_by_notice:
            return "notice_vacate"
        if c.max_allowed_floor is not None and rm.floor > c.max_allowed_floor:
            return "notice_max_floor"
        if c.min_allowed_floor is not None and rm.floor < c.min_allowed_floor:
            return "notice_min_floor"
        req_notice_rm = c.booking_room_requirements.get(b.booking_id)
        if req_notice_rm and rm.room != req_notice_rm:
            return "notice_booking_room"
        req_notice_fl = c.booking_floor_requirements.get(b.booking_id)
        if req_notice_fl is not None and rm.floor != req_notice_fl:
            return "notice_booking_floor"
        if b.requires_step_free() and rm.floor != 1:
            return "step_free_requires_floor_1"
        if ROOM_TYPE_RANK[rm.type] < ROOM_TYPE_RANK[b.effective_room_type()]:
            return "room_too_small"
        if b.comment_reqs.quiet_needed and (
            rm.floor in c.quiet_avoid_floors or rm.room in c.quiet_avoid_rooms
        ):
            return "notice_noise_quiet_guest"
        return None

    def _is_preassigned_room_still_good(self, b: BookingState, rm: RoomState, state: StateStore) -> bool:
        if not state.is_room_immediately_valid_for(rm, b):
            return False
        if b.comment_reqs.prefer_high_floor and rm.floor < 3:
            # Better high floor might be available if not already assigned cleanly
            return False
        return True

    @staticmethod
    def _will_checkout_before(staying_b: BookingState, future_bookings: list[BookingState]) -> bool:
        if staying_b.checkout_minutes is None:
            return False
        if not future_bookings:
            return True
        max_future = max((fb.effective_arrival_minutes() or 0) for fb in future_bookings)
        return staying_b.checkout_minutes + 40 <= max_future

    def _should_hold_off_floor1(
        self,
        b: BookingState,
        state: StateStore,
        future_bookings: list[BookingState],
        now: int,
        kind: str,
    ) -> bool:
        # Check if there is an upcoming step-free booking or unknown demand risk, AND
        # a cleaner is currently inside a suitable Floors 2-4 room that will finish shortly
        has_future_step_free = any(fb.requires_step_free() for fb in future_bookings)
        if kind == "waiting_arrival":
            waited = now - (b.arrived_at or now)
            if waited >= 16:
                return False  # Never risk 30-min walkout!

        min_req_rank = ROOM_TYPE_RANK[b.effective_room_type()]
        for rm in state.rooms.values():
            if rm.floor == 1 or self._is_blocked_by_constraints(rm, state) or rm.uninhabitable:
                continue
            if ROOM_TYPE_RANK[rm.type] < min_req_rank:
                continue
            if rm.cleaner_inside or rm.cleaning_started_at is not None:
                started = rm.cleaning_started_at or now
                eta = started + self.settings.cleaning_duration_minutes
                if kind == "preassign_imminent":
                    arr = b.effective_arrival_minutes() or now
                    if eta <= arr + 12:
                        return True
                elif kind == "waiting_arrival":
                    waited = now - (b.arrived_at or now)
                    if (eta - now) <= max(5, 22 - waited):
                        return True
        if kind == "preassign_imminent" and has_future_step_free:
            # Wait until guest actually arrives before consuming Floor 1 if any non-Floor-1 dirty room can be cleaned
            for rm in state.rooms.values():
                if rm.floor != 1 and rm.is_free and not rm.clean and ROOM_TYPE_RANK[rm.type] >= min_req_rank:
                    if not self._is_blocked_by_constraints(rm, state) and not rm.uninhabitable:
                        arr = b.effective_arrival_minutes() or now
                        if arr > now + 2:
                            return True
        return False

    def _resolve_companion_bookings(self, b: BookingState, state: StateStore) -> list[BookingState]:
        targets: list[BookingState] = []
        seen: set[str] = {b.booking_id}
        for ref in b.comment_reqs.near_guest_or_booking:
            other = state.find_booking_by_guest_or_id(ref)
            if other and other.booking_id not in seen and other.status not in {
                NormalizedStatus.CANCELLED,
                NormalizedStatus.CHECKED_OUT,
            }:
                seen.add(other.booking_id)
                targets.append(other)
        for grp in state.constraints.group_together_bookings:
            if b.booking_id in grp:
                for bid in grp:
                    other = state.bookings.get(bid)
                    if other and other.booking_id not in seen and other.status not in {
                        NormalizedStatus.CANCELLED,
                        NormalizedStatus.CHECKED_OUT,
                    }:
                        seen.add(other.booking_id)
                        targets.append(other)
        return targets

    def _is_hard_feasible(self, b: BookingState, rm: RoomState, state: StateStore) -> bool:
        if rm.uninhabitable or self._is_blocked_by_constraints(rm, state):
            return False
        if b.requires_step_free() and rm.floor != 1:
            return False
        if ROOM_TYPE_RANK[rm.type] < ROOM_TYPE_RANK[b.effective_room_type()]:
            return False
        return True

    def _pair_cost(
        self,
        b: BookingState,
        rm: RoomState,
        state: StateStore,
        all_candidate_rooms: list[RoomState],
        is_future_room: bool,
    ) -> float:
        if not self._is_hard_feasible(b, rm, state):
            return INFEASIBLE_COST

        cost = 0.0
        reqs = b.comment_reqs

        # 1. Room size upgrade preservation
        rank_diff = ROOM_TYPE_RANK[rm.type] - ROOM_TYPE_RANK[b.effective_room_type()]
        if rank_diff == 1:
            cost += 1200.0
        elif rank_diff >= 2:
            cost += 3500.0

        # 2. Floor 1 scarcity preservation (protect step_free inventory & 105!)
        wants_floor_1 = (
            b.requires_step_free()
            or (1 in reqs.required_floors)
            or (1 in reqs.preferred_floors)
            or (reqs.required_room is not None and reqs.required_room.startswith("1"))
        )
        if rm.floor == 1 and not wants_floor_1:
            cost += 4000.0
            if rm.room == "105":
                cost += 6000.0

        # 3. Comment hard/soft preferences
        if reqs.required_room:
            if rm.room == reqs.required_room:
                cost -= 50000.0
            else:
                cost += 15000.0

        if reqs.excluded_rooms and rm.room in reqs.excluded_rooms:
            cost += 25000.0

        if reqs.required_floors:
            if rm.floor in reqs.required_floors:
                cost -= 10000.0
            else:
                cost += 18000.0

        if reqs.excluded_floors and rm.floor in reqs.excluded_floors:
            cost += 25000.0

        if reqs.preferred_floors:
            if rm.floor in reqs.preferred_floors:
                cost -= 2500.0
            else:
                cost += 1500.0

        if reqs.prefer_high_floor:
            cost += (4 - rm.floor) * 450.0
        elif reqs.prefer_low_floor and not b.requires_step_free():
            # Floor 2 preferred for non-step-free low floor to keep Floor 1 free unless explicitly asked for floor 1
            cost += abs(rm.floor - 2) * 350.0

        if reqs.quiet_needed:
            if (
                rm.noisy_reported
                or rm.floor in state.constraints.quiet_avoid_floors
                or rm.room in state.constraints.quiet_avoid_rooms
            ):
                cost += 20000.0
            if rm.needs_repair or rm.repair_in_progress:
                cost += 10000.0
            cost += (4 - rm.floor) * 90.0

        # 4. Companion / adjacent / same-floor & away-from bookings + notice booking requirements
        req_notice_rm = state.constraints.booking_room_requirements.get(b.booking_id)
        if req_notice_rm:
            if rm.room == req_notice_rm:
                cost -= 60000.0
            else:
                cost += 30000.0
        req_notice_fl = state.constraints.booking_floor_requirements.get(b.booking_id)
        if req_notice_fl is not None:
            if rm.floor == req_notice_fl:
                cost -= 40000.0
            else:
                cost += 25000.0

        for ref in reqs.away_from_guest_or_booking:
            other = state.find_booking_by_guest_or_id(ref)
            if other and other.room and other.room in state.rooms:
                other_rm = state.rooms[other.room]
                if rm.floor == other_rm.floor:
                    cost += 12000.0
                    try:
                        if abs(int(rm.room) - int(other_rm.room)) <= 1:
                            cost += 6000.0
                    except ValueError:
                        pass

        companions = self._resolve_companion_bookings(b, state)
        for other in companions:
            if other.room and other.room in state.rooms:
                other_rm = state.rooms[other.room]
                if rm.floor == other_rm.floor:
                    cost -= 8000.0
                    try:
                        if abs(int(rm.room) - int(other_rm.room)) == 1:
                            cost -= 4000.0
                    except ValueError:
                        pass
                else:
                    cost += 5000.0
            else:
                # Check if same floor has at least one other feasible candidate room for companion
                same_floor_feas = [
                    r2
                    for r2 in all_candidate_rooms
                    if r2.room != rm.room
                    and r2.floor == rm.floor
                    and self._is_hard_feasible(other, r2, state)
                ]
                if same_floor_feas:
                    cost -= 6000.0
                    try:
                        if any(abs(int(rm.room) - int(r2.room)) == 1 for r2 in same_floor_feas):
                            cost -= 3500.0
                    except ValueError:
                        pass
                else:
                    cost += 4000.0

        # 5. Prefer working (non-broken) rooms
        if rm.needs_repair or rm.repair_in_progress:
            cost += 12000.0

        # 6. Slight preference against dirty/future rooms for lookahead stability
        if is_future_room:
            cost += 80.0

        # 7. Stickiness for already pre-assigned room
        if b.room == rm.room:
            cost -= 250.0

        # 8. Deterministic tie-breaker
        try:
            cost += int(rm.room) * 0.01
        except ValueError:
            pass

        return cost

    def _solve_joint_assignment(
        self,
        *,
        active_need: list[tuple[BookingState, str, int]],
        future_bookings: list[BookingState],
        ready_rooms: list[RoomState],
        future_rooms: list[RoomState],
        state: StateStore,
        now: int,
    ) -> dict[str, str]:
        all_bookings: list[tuple[BookingState, bool, int]] = []
        for b, _, dummy_cost in active_need:
            all_bookings.append((b, True, dummy_cost))
        for fb in future_bookings:
            all_bookings.append((fb, False, 40_000))

        all_rooms = [(rm, False) for rm in ready_rooms] + [(rm, True) for rm in future_rooms]
        candidate_room_objs = [rm for rm, _ in all_rooms]

        n_b = len(all_bookings)
        n_r = len(all_rooms)
        if n_b == 0 or n_r == 0:
            return {}

        # Matrix size: n_b rows x (n_r + n_b) cols; last n_b cols are per-booking unassigned dummy columns
        cost_matrix = np.full((n_b, n_r + n_b), INFEASIBLE_COST, dtype=float)

        for i, (b, is_active, dummy_cost) in enumerate(all_bookings):
            cost_matrix[i, n_r + i] = float(dummy_cost)
            for j, (rm, is_future_rm) in enumerate(all_rooms):
                if is_active and is_future_rm:
                    continue  # Active assignments MUST use currently ready rooms!
                c = self._pair_cost(b, rm, state, candidate_room_objs, is_future_rm)
                if c < INFEASIBLE_COST:
                    # Ensure active bookings strongly outrank future bookings on the same ready room
                    if is_active:
                        c -= 20_000.0
                    cost_matrix[i, j] = c

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        result: dict[str, str] = {}
        for i, j in zip(row_ind, col_ind):
            if j < n_r and cost_matrix[i, j] < INFEASIBLE_COST * 0.5:
                b, is_active, _ = all_bookings[i]
                rm, is_future_rm = all_rooms[j]
                if is_active and not is_future_rm:
                    result[b.booking_id] = rm.room
        return result

    def _try_find_preassigned_swap(
        self,
        waiting_b: BookingState,
        state: StateStore,
        locked_preassigned_rooms: set[str],
        assigned_rooms_this_tick: set[str],
        occupied_by_staying: dict[str, BookingState],
    ) -> tuple[str, str, str] | None:
        # Find a CONFIRMED booking holding a room suitable for waiting_b that can move to another ready room
        free_ready = [
            rm
            for rm in state.rooms.values()
            if rm.is_ready_for_arrival()
            and rm.room not in locked_preassigned_rooms
            and rm.room not in assigned_rooms_this_tick
            and rm.room not in occupied_by_staying
            and not self._is_blocked_by_constraints(rm, state)
        ]
        if not free_ready:
            return None

        for holder in state.bookings.values():
            if holder.status != NormalizedStatus.CONFIRMED or not holder.room:
                continue
            if holder.room not in locked_preassigned_rooms or holder.room in assigned_rooms_this_tick:
                continue
            held_rm = state.rooms.get(holder.room)
            if not held_rm:
                continue
            ok_wait, _ = state.validate_assignment(waiting_b, held_rm)
            if not ok_wait:
                continue
            # Find another ready room for holder
            candidates = [
                rm
                for rm in free_ready
                if state.validate_assignment(holder, rm)[0] and not rm.needs_repair
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda rm: self._pair_cost(holder, rm, state, free_ready, False))
            return holder.booking_id, candidates[0].room, held_rm.room
        return None

    def _schedule_repairs(self, state: StateStore, actions: ScheduledActions, now: int) -> None:
        if not state.constraints.repair_available:
            return
        if state.constraints.repair_paused_until is not None and now < state.constraints.repair_paused_until:
            return
        if any(rm.repair_in_progress for rm in state.rooms.values()):
            return

        candidates = [
            rm
            for rm in state.rooms.values()
            if rm.needs_repair and not rm.repair_in_progress
        ]
        if not candidates:
            return

        def repair_priority(rm: RoomState) -> tuple[int, int, int, int, int, str]:
            reported = rm.repair_reported_at if rm.repair_reported_at is not None else now
            deadline_rank = rm.repair_deadline if rm.repair_deadline is not None else 99999
            cleaner_penalty = 1 if (rm.cleaner_inside and not rm.repair_safety and (now - reported) < 60) else 0
            return (
                0 if rm.repair_safety else 1,
                0 if rm.repair_deadline is not None else 1,
                deadline_rank,
                cleaner_penalty,
                reported,
                rm.room,
            )

        candidates.sort(key=repair_priority)
        chosen = candidates[0]
        actions.repairs.append((chosen.room, chosen.repair_reason or "room_broken"))

    def _schedule_cleaners(
        self,
        state: StateStore,
        actions: ScheduledActions,
        now: int,
        newly_occupied: set[str],
        moving_out_rooms: set[str],
    ) -> None:
        active_clean = sum(
            1 for rm in state.rooms.values() if rm.cleaner_inside or rm.cleaning_started_at is not None
        )
        slots = max(0, state.constraints.max_cleaners - active_clean)
        if slots <= 0:
            return

        staying_rooms = {
            b.room
            for b in state.bookings.values()
            if b.status == NormalizedStatus.STAYING and b.room
        } - moving_out_rooms

        waiting_guests = [b for b in state.bookings.values() if b.status == NormalizedStatus.ARRIVED_WAITING]
        upcoming_arrivals = [
            b
            for b in state.bookings.values()
            if b.status == NormalizedStatus.CONFIRMED and not b.room
        ]

        # Count unreserved clean free supply per (floor_is_1, room_type)
        reserved_rooms = {
            b.room
            for b in state.bookings.values()
            if b.status == NormalizedStatus.CONFIRMED and b.room
        } | newly_occupied
        clean_supply: dict[tuple[bool, str], int] = {}
        for rm in state.rooms.values():
            if (
                rm.is_ready_for_arrival()
                and rm.room not in reserved_rooms
                and not self._is_blocked_by_constraints(rm, state)
            ):
                key = (rm.floor == 1, rm.type)
                clean_supply[key] = clean_supply.get(key, 0) + 1

        dirty_candidates: list[RoomState] = []
        for rm in state.rooms.values():
            ok, _ = state.validate_clean_dispatch(rm)
            if not ok or rm.room in staying_rooms or rm.room in newly_occupied:
                continue
            dirty_candidates.append(rm)

        if not dirty_candidates:
            return

        def clean_score(rm: RoomState) -> tuple[float, str]:
            score = 0.0
            dirty_start = rm.dirty_since if rm.dirty_since is not None else now
            sla_deadline = dirty_start + self.settings.cleaning_deadline_minutes
            effective_deadline = sla_deadline
            if rm.clean_deadline is not None:
                effective_deadline = min(effective_deadline, rm.clean_deadline)

            # Avoid starting blocked rooms when unblocked rooms exist
            blocked = self._is_blocked_by_constraints(rm, state)
            if blocked:
                score -= 200_000.0

            # Tier 1: Needed right now by a waiting guest (30m walkout risk)
            waiting_priority = 0.0
            for wb in waiting_guests:
                if self._is_hard_feasible(wb, rm, state):
                    waited = now - (wb.arrived_at or now)
                    waiting_priority = max(waiting_priority, 2_000_000.0 + waited * 1000.0)
            score += waiting_priority

            # Tier 2: Upcoming arrivals without a room where unreserved clean supply is insufficient
            scarce_bonus = 0.0
            for ub in upcoming_arrivals:
                arr = ub.effective_arrival_minutes()
                if arr is None or not self._is_hard_feasible(ub, rm, state):
                    continue
                need_f1 = ub.requires_step_free()
                req_type = ub.effective_room_type()
                avail_ge = sum(
                    cnt
                    for (is_f1, rtype), cnt in clean_supply.items()
                    if (not need_f1 or is_f1) and ROOM_TYPE_RANK[rtype] >= ROOM_TYPE_RANK[req_type]
                )
                demand_ge = sum(
                    1
                    for x in upcoming_arrivals
                    if (x.effective_arrival_minutes() or 10_000) <= arr
                    and (not need_f1 or x.requires_step_free())
                    and ROOM_TYPE_RANK[x.effective_room_type()] >= ROOM_TYPE_RANK[req_type]
                )
                if avail_ge < demand_ge or avail_ge == 0:
                    effective_deadline = min(effective_deadline, arr)
                    scarce_bonus = 200.0

            # Rule C4: Earliest Deadline First — min(checkout + 4h, notice_deadline, next needed arrival)
            rem_to_deadline = effective_deadline - now
            score += 1_000_000.0 - rem_to_deadline * 1000.0 + scarce_bonus

            # Small tie-breakers (< 500 so they never invert a >=1m deadline difference)
            if rm.floor == 1:
                score += 120.0
            if rm.room == "105":
                score += 60.0
            if rm.type == "family":
                score += 40.0
            elif rm.type == "double":
                score += 20.0

            return (score, rm.room)

        dirty_candidates.sort(key=lambda r: clean_score(r), reverse=True)
        for chosen in dirty_candidates[:slots]:
            age = max(0, now - (chosen.dirty_since if chosen.dirty_since is not None else now))
            actions.cleans.append((chosen.room, f"dirty_age_{age}m"))
