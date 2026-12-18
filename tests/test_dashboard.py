from __future__ import annotations

import httpx
import pytest

from hotel_agent.api_client import HotelApiClient
from hotel_agent.config import Settings
from hotel_agent.dashboard import create_dashboard_app
from hotel_agent.engine import HotelEngine
from hotel_agent.llm_client import UnifiedLLMClient
from hotel_agent.mock_server import MockHotelServer
from hotel_agent.nlp import HotelNLP


@pytest.mark.asyncio
async def test_dashboard_routes_work(tmp_path) -> None:
    srv = MockHotelServer(api_key="test_key")
    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    api = HotelApiClient("http://mock", "test_key", transport=httpx.ASGITransport(app=srv.build_app()))
    llm = UnifiedLLMClient(settings)
    engine = HotelEngine(settings, api, HotelNLP(llm), enable_desktop_notify=False)

    try:
        await engine.initialize()
        dash_app = create_dashboard_app(engine)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=dash_app), base_url="http://dash") as c:
            r_home = await c.get("/")
            assert r_home.status_code == 200
            assert "Azzurro Hotel Helper" in r_home.text
            assert "हिंदी" in r_home.text

            r_state = await c.get("/api/state")
            assert r_state.status_code == 200
            st = r_state.json()
            assert len(st["rooms"]) == 20
            assert st["bot_status"] == "running"
            assert st["health"] == "healthy"
            assert len(st["safety_checklist"]) == 7
            assert "staff" in st

            r_ovr = await c.post("/api/override", json={"add_vacate_floor": 4})
            assert r_ovr.status_code == 200
            assert 4 in engine.state.constraints.vacate_floors

            r_bad = await c.post("/api/command", json={"action": "clean", "room": "999"})
            assert r_bad.status_code == 400
    finally:
        await api.close()
        await llm.close()


@pytest.mark.asyncio
async def test_demo_controller_runs_full_day_cleanly(tmp_path) -> None:
    from hotel_agent.demo import DemoController

    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    demo = DemoController(settings, speed=4.0, use_llm=False)
    engine = demo.build_engine()
    dash_app = create_dashboard_app(engine, demo_controller=demo)
    try:
        await engine.initialize(fresh=True)
        while not demo.srv.finished:
            demo.srv.step_to(min(1320, demo.srv.now + 5))
            await engine.run_single_tick()

        summary = demo.srv.score_summary()
        assert summary["violations"] == []
        assert summary["total"] == 100

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=dash_app), base_url="http://dash") as c:
            r_state = await c.get("/api/state")
            assert r_state.status_code == 200
            data = r_state.json()
            assert data["demo"]["enabled"] is True
            assert data["demo"]["score"]["total"] == 100
            assert any("Gave Room" in a["summary"] or "Moved" in a["summary"] for a in data["action_log"])
            assert len(data["notices"]) >= 1
            assert data["notices"][0]["pending_items"] == []

            r_ctl = await c.post("/api/demo", json={"action": "speed", "speed": 2.0})
            assert r_ctl.status_code == 200
            assert r_ctl.json()["demo"]["speed"] == 2.0
    finally:
        await demo.close()


@pytest.mark.asyncio
async def test_overrides_file_and_manual_commands(tmp_path) -> None:
    import json
    from hotel_agent.mock_server import SimBooking, SimMessage

    srv = MockHotelServer(api_key="test_key")
    srv.add_initial_booking(SimBooking(booking_id="B1", guest="Guest One", room_type="single"))
    srv.rooms["201"].clean = False
    srv.messages["M1"] = SimMessage(
        message_id="M1",
        booking_id="B1",
        text="What time is checkout?",
        received_at=400,
        expected_topics={"question"},
        expected_escalate=False,
    )
    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    api = HotelApiClient("http://mock", "test_key", transport=httpx.ASGITransport(app=srv.build_app()))
    llm = UnifiedLLMClient(settings)
    engine = HotelEngine(settings, api, HotelNLP(llm), enable_desktop_notify=False)
    try:
        await engine.initialize()
        engine.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        engine.overrides_path.write_text(
            json.dumps(
                {
                    "blocked_floors": [3],
                    "max_cleaners": 1,
                    "commands": [
                        {"action": "assign", "booking_id": "B1", "room": "101"},
                        {"action": "clean", "room": "201"},
                        {"action": "repair", "room": "302"},
                        {"action": "reply", "message_id": "M1", "text": "Checkout is 11:00.", "topics": ["question"], "escalate": False},
                    ],
                }
            ),
            encoding="utf-8",
        )
        await engine._check_overrides_file()
        assert 3 in engine.state.constraints.blocked_floors
        assert engine.state.constraints.max_cleaners == 1
        assert srv.bookings["B1"].room == "101"
        assert srv.rooms["201"].cleaner_inside is True
        assert srv.rooms["302"].repair_finish_at is not None
        assert srv.messages["M1"].replied is True
        # Duplicate manual reply must fail locally without hitting server twice
        await engine._execute_manual_command({"action": "reply", "message_id": "M1", "text": "Dup", "topics": ["question"], "escalate": False})
        assert srv.reply_calls.count("M1") == 1
    finally:
        await api.close()
        await llm.close()


@pytest.mark.asyncio
async def test_dashboard_frontend_js_renders_without_errors(tmp_path) -> None:
    import json
    import shutil
    import subprocess
    from hotel_agent.demo import DemoController

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for JS execution test")

    settings = Settings(llm_provider="none", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    demo = DemoController(settings, speed=4.0, use_llm=False)
    engine = demo.build_engine()
    dash_app = create_dashboard_app(engine, demo_controller=demo)
    try:
        waiting_state = engine.state.to_dashboard_dict()
        await engine.initialize(fresh=True)
        demo.srv.step_to(13 * 60)
        await engine.run_single_tick()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=dash_app), base_url="http://dash") as c:
            html = (await c.get("/")).text
            active_state = (await c.get("/api/state")).json()
    finally:
        await demo.close()

    js_code = html.split("<script>")[1].split("</script>")[0]
    harness = f"""
const vm = require("vm");
const elements = new Map();
function makeEl(id) {{
  if (!elements.has(id)) {{
    elements.set(id, {{
      id,
      textContent: "",
      innerHTML: "",
      value: "",
      title: "",
      checked: false,
      style: {{}},
      dataset: {{}},
      className: "",
      classList: {{ toggle: () => {{}} }},
      onclick: null,
    }});
  }}
  return elements.get(id);
}}
const context = {{
  console,
  Map,
  Set,
  Array,
  Object,
  JSON,
  String,
  Math,
  Boolean,
  parseInt,
  Error,
  setInterval: () => 0,
  fetch: async () => ({{ ok: true, json: async () => ({json.dumps(waiting_state)}) }}),
  document: {{
    getElementById: (id) => makeEl(id),
    querySelectorAll: () => [],
  }},
}};
vm.runInNewContext({json.dumps(js_code)}, context);
context.renderState({json.dumps(waiting_state)});
if (makeEl("hotelClock").textContent !== "06:00 (Wait)") {{
  throw new Error("Unexpected waiting clock: " + makeEl("hotelClock").textContent);
}}
if (!makeEl("attTitle").textContent.includes("Waiting")) {{
  throw new Error("Unexpected waiting banner: " + makeEl("attTitle").textContent);
}}
context.renderState({json.dumps(active_state)});
if (!makeEl("roomsMap").innerHTML.includes("room-card")) {{
  throw new Error("Rooms failed to render in active state");
}}
context.toggleLang();
if (makeEl("langBtn").textContent !== "English") {{
  throw new Error("Language toggle failed");
}}
console.log("JS_RENDER_OK", makeEl("hotelClock").textContent, makeEl("attTitle").textContent);
"""
    res = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"JS runtime error:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "JS_RENDER_OK" in res.stdout
