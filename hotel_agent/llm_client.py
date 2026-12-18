from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from .config import Settings

logger = logging.getLogger(__name__)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        # Try finding outermost braces
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class UnifiedLLMClient:
    """Async REST LLM client supporting Gemini, OpenAI, and Anthropic without extra SDK lock-in."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.provider = settings.resolved_llm_provider()
        timeout = max(2.0, float(getattr(settings, "llm_timeout_sec", 5.5)))
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(3.5, timeout)),
            transport=transport,
        )

    @property
    def enabled(self) -> bool:
        return self.provider != "none"

    async def close(self) -> None:
        await self._client.aclose()

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        timeout = max(2.0, float(getattr(self.settings, "llm_timeout_sec", 5.5)))
        try:
            import asyncio

            return await asyncio.wait_for(self._dispatch_provider(system_prompt, user_prompt), timeout=timeout + 0.5)
        except Exception as exc:
            logger.warning("LLM call (%s) failed or timed out, falling back to rules: %s", self.provider, exc)
            return None

    async def _dispatch_provider(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if self.provider == "gemini":
            return await self._call_gemini(system_prompt, user_prompt)
        if self.provider == "openai":
            return await self._call_openai(system_prompt, user_prompt)
        if self.provider == "anthropic":
            return await self._call_anthropic(system_prompt, user_prompt)
        return None

    async def _call_gemini(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        models_to_try = [self.settings.gemini_model]
        for fallback in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        headers = {"x-goog-api-key": self.settings.gemini_api_key}
        last_err: Exception | None = None
        for model in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent"
            )
            try:
                resp = await self._client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    return None
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(str(p.get("text", "")) for p in parts if not p.get("thought"))
                return _extract_json_object(text)
            except httpx.HTTPStatusError as exc:
                last_err = exc
                if exc.response.status_code in {404, 429, 500, 503}:
                    logger.warning("Gemini model %s returned %s, trying fallback if available", model, exc.response.status_code)
                    continue
                raise
        if last_err is not None:
            raise last_err
        return None

    async def _call_openai(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        payload = {
            "model": self.settings.openai_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = await self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return _extract_json_object(str(text))

    async def _call_anthropic(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.settings.anthropic_model,
            "max_tokens": 1024,
            "temperature": 0.1,
            "system": system_prompt + "\nReturn ONLY a valid JSON object with no surrounding prose.",
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = await self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        return _extract_json_object(text)
