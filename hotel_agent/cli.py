from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
from pathlib import Path

import uvicorn

from .api_client import DayNotRunningError, HotelApiClient
from .config import load_settings
from .dashboard import create_dashboard_app
from .engine import HotelEngine
from .llm_client import UnifiedLLMClient
from .nlp import HotelNLP


def _setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "hotel_agent.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    # Keep httpx INFO logs quieter
    logging.getLogger("httpx").setLevel(logging.WARNING)


class _DashboardServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        # Engine manages SIGINT/SIGTERM so Ctrl+C shuts down both engine and dashboard cleanly.
        return


async def _run_agent(args: argparse.Namespace) -> int:
    settings = load_settings(args.env)
    _setup_logging(settings.log_dir)
    logger = logging.getLogger("hotel_agent.cli")

    if not settings.hotel_api_key:
        logger.error("HOTEL_API_KEY is not set in environment or .env")
        return 1

    llm = UnifiedLLMClient(settings)
    logger.info("LLM provider resolved to: %s", llm.provider)

    api = HotelApiClient(
        base_url=settings.hotel_base_url,
        api_key=settings.hotel_api_key,
        sample_log_path=settings.log_dir / "api_samples.jsonl",
    )
    nlp = HotelNLP(llm)
    engine = HotelEngine(settings=settings, api=api, nlp=nlp)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, engine.stop)
        except NotImplementedError:
            pass

    server: uvicorn.Server | None = None
    dash_task: asyncio.Task[None] | None = None
    port = args.port or settings.dashboard_port
    if not args.no_dashboard:
        app = create_dashboard_app(engine)
        config = uvicorn.Config(
            app,
            host=settings.dashboard_host,
            port=port,
            log_level="warning",
        )
        server = _DashboardServer(config)
        dash_task = asyncio.create_task(server.serve())
        logger.info(
            "Live dashboard running at http://%s:%s",
            settings.dashboard_host,
            port,
        )

    wait_for_day = not args.no_wait
    try:
        while not engine._stop_event.is_set():
            await engine.run(wait_for_day=wait_for_day, fresh=args.fresh)
            if args.exit_on_finish or engine._stop_event.is_set():
                break
            logger.info("Day finished; dashboard remains active at http://%s:%s. Waiting for next day or Ctrl+C...", settings.dashboard_host, settings.dashboard_port)
            # Wait until a new (non-finished) hotel day starts before resetting state
            while not engine._stop_event.is_set():
                await asyncio.sleep(4.0)
                try:
                    st = await api.get_status()
                    if not engine._is_day_finished(st):
                        from .state_store import StateStore
                        api.reset_run_state()
                        engine.state = StateStore(settings.state_dir / "current_state.json")
                        args.fresh = True
                        break
                except DayNotRunningError:
                    pass
                except Exception:
                    pass
        return 0
    except DayNotRunningError as exc:
        logger.error("%s (Run without --no-wait to wait for a day to start.)", exc.message)
        return 2
    finally:
        if server is not None:
            server.should_exit = True
        if dash_task is not None:
            try:
                await asyncio.wait_for(dash_task, timeout=2.0)
            except Exception:
                dash_task.cancel()
        await api.close()
        await llm.close()


async def _run_demo(args: argparse.Namespace) -> int:
    from .demo import DemoController

    settings = load_settings(args.env)
    _setup_logging(settings.log_dir)
    logger = logging.getLogger("hotel_agent.cli")

    demo = DemoController(settings, speed=args.speed, use_llm=args.use_llm)
    engine = demo.build_engine()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, demo.stop)
        except NotImplementedError:
            pass

    port = args.port or settings.dashboard_port
    app = create_dashboard_app(engine, demo_controller=demo)
    config = uvicorn.Config(app, host=settings.dashboard_host, port=port, log_level="warning")
    server = _DashboardServer(config)
    dash_task = asyncio.create_task(server.serve())
    logger.info("Offline DEMO dashboard running at http://%s:%s", settings.dashboard_host, port)

    try:
        await demo.run_loop()
        return 0
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(dash_task, timeout=2.0)
        except Exception:
            dash_task.cancel()
        await demo.close()


async def _run_manual_cmd(args: argparse.Namespace) -> int:
    settings = load_settings(args.env)
    api = HotelApiClient(base_url=settings.hotel_base_url, api_key=settings.hotel_api_key)
    try:
        if args.cmd == "status":
            st = await api.get_status()
            rooms = await api.get_rooms()
            print(json.dumps({"status": st, "rooms_count": len(rooms), "dirty": [r.room for r in rooms if not r.clean]}, indent=2))
        elif args.cmd == "assign":
            res = await api.assign_room(args.booking_id, args.room)
            print(json.dumps(res, indent=2))
        elif args.cmd == "clean":
            res = await api.clean_room(args.room)
            print(json.dumps(res, indent=2))
        elif args.cmd == "repair":
            res = await api.repair_room(args.room)
            print(json.dumps(res, indent=2))
        elif args.cmd == "reply":
            res = await api.reply_message(args.message_id, args.text, args.topics, args.escalate)
            print(json.dumps(res, indent=2))
        return 0
    finally:
        await api.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hotel-agent", description="Autonomous Azzurro Hotel Operations Agent")
    parser.add_argument("--env", default=None, help="Optional path to .env file")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run the autonomous hotel manager + live dashboard")
    p_run.add_argument("--wait", action="store_true", help="Wait until a hotel day starts (default behavior)")
    p_run.add_argument("--no-wait", action="store_true", help="Exit immediately if no hotel day is running")
    p_run.add_argument("--exit-on-finish", action="store_true", help="Exit immediately once the hotel day ends")
    p_run.add_argument("--no-dashboard", action="store_true", help="Disable local web dashboard")
    p_run.add_argument("--fresh", action="store_true", help="Ignore any saved local snapshot and start fresh")
    p_run.add_argument("--port", type=int, default=None, help="Dashboard port (default from .env, e.g. 8765 or 3000)")

    p_demo = sub.add_parser("demo", help="Run offline demo/replay against the mock hotel server + dashboard")
    p_demo.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 0.5, 1.0, 2.0)")
    p_demo.add_argument("--use-llm", action="store_true", help="Also call configured AI provider during demo")
    p_demo.add_argument("--port", type=int, default=None, help="Dashboard port (default from .env, e.g. 8765 or 3000)")

    sub.add_parser("status", help="Fetch current /status and room summary")

    p_assign = sub.add_parser("assign", help="Manually call POST /assign")
    p_assign.add_argument("booking_id")
    p_assign.add_argument("room")

    p_clean = sub.add_parser("clean", help="Manually call POST /clean")
    p_clean.add_argument("room")

    p_repair = sub.add_parser("repair", help="Manually call POST /repair")
    p_repair.add_argument("room")

    p_reply = sub.add_parser("reply", help="Manually call POST /reply")
    p_reply.add_argument("message_id")
    p_reply.add_argument("text")
    p_reply.add_argument("--topics", nargs="+", required=True)
    p_reply.add_argument("--escalate", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        return asyncio.run(_run_agent(args))
    if args.cmd == "demo":
        return asyncio.run(_run_demo(args))
    return asyncio.run(_run_manual_cmd(args))
