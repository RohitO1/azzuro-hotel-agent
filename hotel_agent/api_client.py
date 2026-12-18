from __future__ import annotations

import asyncio
import json
import logging
import random
from pathlib import Path
from typing import Any

import httpx

from .models import (
    BookingState,
    RoomState,
    infer_floor_from_number,
    infer_room_type_from_number,
    normalize_booking_status,
    parse_hotel_minutes,
)
from .rate_limiter import GLOBAL_HOTEL_RATE_LIMITER, SlidingWindowRateLimiter

logger = logging.getLogger(__name__)


class HotelApiError(RuntimeError):
    def __init__(self, status_code: int, message: str, body: Any = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.body = body


class DayNotRunningError(HotelApiError):
    pass


class HotelApiClient:
    """Async HTTP client for the Azzurro Hotel v1 API with strict rate limiting & retries."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sample_log_path: Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        if rate_limiter is not None:
            self.rate_limiter = rate_limiter
        elif transport is None:
            self.rate_limiter = GLOBAL_HOTEL_RATE_LIMITER
        else:
            self.rate_limiter = SlidingWindowRateLimiter()
        self.sample_log_path = sample_log_path
        self._seen_sample_keys: set[str] = set()
        self._room_raw_types: dict[str, type] = {}
        self.last_hotel_time: str | None = None
        self.last_hotel_minutes: int | None = None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(12.0, connect=6.0),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    def reset_run_state(self) -> None:
        self._seen_sample_keys.clear()
        self._room_raw_types.clear()

    def _record_sample(self, key: str, payload: Any) -> None:
        if not self.sample_log_path or key in self._seen_sample_keys:
            return
        self._seen_sample_keys.add(key)
        try:
            self.sample_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.sample_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"sample": key, "payload": payload}, default=str) + "\n")
        except Exception as exc:
            logger.debug("Failed writing sample log: %s", exc)

    def _update_hotel_time(self, data: Any) -> None:
        if isinstance(data, dict) and data.get("hotel_time") is not None:
            raw_ht = str(data["hotel_time"])
            self.last_hotel_time = raw_ht
            parsed = parse_hotel_minutes(raw_ht)
            if parsed is not None:
                self.last_hotel_minutes = parsed

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        max_retries: int = 4,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            await self.rate_limiter.acquire()
            try:
                resp = await self._client.request(method, path, params=params, json=json_body)
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt < max_retries:
                    delay = min(0.5 * (2**attempt), 5.0) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "Retryable network/timeout error on %s %s (attempt %s/%s): %s",
                        method,
                        path,
                        attempt + 1,
                        max_retries,
                        exc,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise HotelApiError(0, f"Network error calling {method} {path}: {exc}") from exc

            try:
                data = resp.json() if resp.content else {}
            except Exception:
                data = {"raw": resp.text}

            if resp.status_code < 400:
                self._update_hotel_time(data)
                if isinstance(data, dict):
                    return data
                return {"data": data}

            msg = ""
            if isinstance(data, dict):
                msg = str(data.get("error") or data.get("message") or resp.text)
            else:
                msg = resp.text

            if resp.status_code == 410 or (
                resp.status_code == 409
                and any(
                    tok in msg.lower()
                    for tok in ("no hotel day is running", "hotel day is over", "day is over", "day has finished", "day ended")
                )
            ):
                raise DayNotRunningError(resp.status_code, msg, data)

            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = float(retry_after)
                else:
                    delay = min(0.6 * (2**attempt), 6.0) + random.uniform(0.0, 0.25)
                logger.warning(
                    "Retryable HTTP %s on %s %s (attempt %s/%s): %s",
                    resp.status_code,
                    method,
                    path,
                    attempt + 1,
                    max_retries,
                    msg,
                )
                await asyncio.sleep(delay)
                continue

            raise HotelApiError(resp.status_code, msg, data)

        raise HotelApiError(0, f"Exhausted retries on {method} {path}: {last_exc}")

    def format_room_for_api(self, room: str | int) -> int | str:
        s = str(room).strip()
        expected = self._room_raw_types.get(s)
        if expected is int and s.isdigit():
            return int(s)
        if expected is str:
            return s
        # Default to int if all observed rooms are ints or if numeric
        if any(t is int for t in self._room_raw_types.values()) and s.isdigit():
            return int(s)
        if s.isdigit() and not self._room_raw_types:
            return int(s)
        return s

    async def get_status(self) -> dict[str, Any]:
        data = await self._request("GET", "/status")
        self._record_sample("status", data)
        return data

    async def get_rooms(self) -> list[RoomState]:
        data = await self._request("GET", "/rooms")
        self._record_sample("rooms", data)
        raw_list = data.get("rooms") if isinstance(data, dict) else data
        if not isinstance(raw_list, list):
            raw_list = []

        rooms: list[RoomState] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            raw_room = item.get("room")
            room_str = str(raw_room).strip()
            if isinstance(raw_room, int):
                self._room_raw_types[room_str] = int
            elif isinstance(raw_room, str):
                self._room_raw_types[room_str] = str

            floor = int(item.get("floor") or infer_floor_from_number(room_str))
            rtype = str(item.get("type") or infer_room_type_from_number(room_str)).lower()
            if rtype not in {"single", "double", "family"}:
                rtype = infer_room_type_from_number(room_str)

            occ = item.get("occupied_by")
            occ_str = str(occ).strip() if occ not in (None, "", False) else None
            rooms.append(
                RoomState(
                    room=room_str,
                    raw_room=raw_room if raw_room is not None else room_str,
                    floor=floor,
                    type=rtype,  # type: ignore[arg-type]
                    occupied_by=occ_str,
                    clean=bool(item.get("clean", True)),
                    cleaner_inside=bool(item.get("cleaner_inside", False)),
                )
            )
        return rooms

    @staticmethod
    def parse_booking_dict(item: dict[str, Any]) -> BookingState:
        bid = str(item.get("booking_id") or item.get("id") or "").strip()
        rtype = str(item.get("room_type") or "single").lower()
        if rtype not in {"single", "double", "family"}:
            rtype = "single"
        room_val = item.get("room")
        room_str = str(room_val).strip() if room_val not in (None, "", False) else None
        status_raw = str(item.get("status") or "confirmed")
        arrival_raw = item.get("arrival_time")
        checkout_raw = item.get("checkout_due")
        return BookingState(
            booking_id=bid,
            guest=str(item.get("guest") or ""),
            room_type=rtype,  # type: ignore[arg-type]
            children=int(item.get("children") or 0),
            step_free=bool(item.get("step_free", False)),
            nights=int(item.get("nights") or 1),
            status_raw=status_raw,
            status=normalize_booking_status(status_raw),
            room=room_str,
            comment=str(item.get("comment") or ""),
            arrival_time=str(arrival_raw) if arrival_raw is not None else None,
            arrival_minutes=parse_hotel_minutes(arrival_raw),
            checkout_due=str(checkout_raw) if checkout_raw is not None else None,
            checkout_minutes=parse_hotel_minutes(checkout_raw),
        )

    async def get_bookings(self) -> list[BookingState]:
        first_data = await self._request("GET", "/bookings")
        self._record_sample("bookings", first_data)

        def _extract_list(payload: Any) -> list[Any]:
            raw = payload.get("bookings") if isinstance(payload, dict) else payload
            return raw if isinstance(raw, list) else []

        all_items: list[dict[str, Any]] = [
            it for it in _extract_list(first_data) if isinstance(it, dict)
        ]

        if isinstance(first_data, dict):
            try:
                cur_page = int(first_data.get("page") or 1)
                total_pages = int(first_data.get("pages") or first_data.get("total_pages") or 1)
            except (TypeError, ValueError):
                cur_page, total_pages = 1, 1

            seen_ids = {
                str(it.get("booking_id") or it.get("id") or "").strip()
                for it in all_items
                if it.get("booking_id") or it.get("id")
            }
            next_page = cur_page + 1
            while next_page <= total_pages and next_page <= 50:
                page_data = await self._request("GET", "/bookings", params={"page": next_page})
                if isinstance(page_data, dict):
                    try:
                        reported_page = int(page_data.get("page") or next_page)
                        reported_total = int(page_data.get("pages") or page_data.get("total_pages") or total_pages)
                        total_pages = max(total_pages, reported_total)
                    except (TypeError, ValueError):
                        reported_page = next_page
                    if reported_page < next_page:
                        # Server ignored `?page=` param; stop to avoid duplicate loop
                        logger.warning("GET /bookings?page=%s returned page=%s; stopping pagination", next_page, reported_page)
                        break

                page_items = [it for it in _extract_list(page_data) if isinstance(it, dict)]
                if not page_items:
                    break
                added_any = False
                for it in page_items:
                    bid = str(it.get("booking_id") or it.get("id") or "").strip()
                    if not bid or bid not in seen_ids:
                        all_items.append(it)
                        if bid:
                            seen_ids.add(bid)
                        added_any = True
                if not added_any:
                    break
                next_page += 1

        parsed: list[BookingState] = []
        for item in all_items:
            bk = self.parse_booking_dict(item)
            bk.has_full_record = True
            parsed.append(bk)
        return parsed

    async def get_events(self, after: int | str = 0) -> tuple[list[dict[str, Any]], int | str]:
        data = await self._request("GET", "/events", params={"after": after})
        events = data.get("events") if isinstance(data, dict) else []
        if not isinstance(events, list):
            events = []
        if events:
            self._record_sample("events_batch", {"next": data.get("next"), "first": events[0]})
            for ev in events:
                etype = ev.get("type")
                if etype:
                    self._record_sample(f"event_{etype}", ev)
        next_cursor = data.get("next", after)
        return events, next_cursor

    async def assign_room(self, booking_id: str, room: str | int) -> dict[str, Any]:
        payload = {"booking_id": booking_id, "room": self.format_room_for_api(room)}
        return await self._request("POST", "/assign", json_body=payload)

    async def clean_room(self, room: str | int) -> dict[str, Any]:
        payload = {"room": self.format_room_for_api(room)}
        return await self._request("POST", "/clean", json_body=payload)

    async def repair_room(self, room: str | int) -> dict[str, Any]:
        payload = {"room": self.format_room_for_api(room)}
        return await self._request("POST", "/repair", json_body=payload)

    async def reply_message(
        self,
        message_id: str,
        text: str,
        topics: list[str],
        escalate: bool,
    ) -> dict[str, Any]:
        payload = {
            "message_id": message_id,
            "text": text,
            "topics": topics,
            "escalate": bool(escalate),
        }
        return await self._request("POST", "/reply", json_body=payload)
