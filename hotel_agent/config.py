from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field


def load_settings(env_path: str | Path | None = None) -> "Settings":
    if env_path is not None:
        load_dotenv(env_path, override=True)
    else:
        load_dotenv(override=False)

    return Settings(
        hotel_api_key=os.getenv("HOTEL_API_KEY", "").strip(),
        hotel_base_url=os.getenv(
            "HOTEL_BASE_URL", "https://ai-interview.azzurrohotels.com/api/hotel/v1"
        ).rstrip("/"),
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest").strip(),
        dashboard_host=os.getenv("DASHBOARD_HOST", "127.0.0.1").strip(),
        dashboard_port=int(os.getenv("DASHBOARD_PORT", "8765")),
        state_dir=Path(os.getenv("HOTEL_STATE_DIR", "state")),
        log_dir=Path(os.getenv("HOTEL_LOG_DIR", "logs")),
    )


class Settings(BaseModel):
    hotel_api_key: str = ""
    hotel_base_url: str = "https://ai-interview.azzurrohotels.com/api/hotel/v1"
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765
    state_dir: Path = Field(default_factory=lambda: Path("state"))
    log_dir: Path = Field(default_factory=lambda: Path("logs"))

    # Hotel operational constants
    max_requests_per_sec: float = 3.0
    llm_timeout_sec: float = 5.5
    event_poll_interval_sec: float = 1.2
    rooms_poll_interval_sec: float = 3.5
    bookings_poll_interval_sec: float = 30.0
    status_poll_interval_sec: float = 10.0
    preassign_lead_minutes: int = 15
    cleaning_duration_minutes: int = 30
    cleaning_deadline_minutes: int = 240
    repair_duration_minutes: int = 45
    repair_deadline_minutes: int = 120
    arrival_wait_minutes: int = 30

    def resolved_llm_provider(self) -> str:
        if self.llm_provider == "none":
            return "none"
        if self.llm_provider in {"gemini", "openai", "anthropic"}:
            return self.llm_provider
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key:
            return "anthropic"
        return "none"
