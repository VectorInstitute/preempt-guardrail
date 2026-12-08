"""OpenAI-compatible chat client for the teacher model.

Adapted from ``pii-bench/llm/clients.py`` so this package has no import-time
dependency on the benchmark.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, cast

import requests
from json_repair import repair_json


logger = logging.getLogger(__name__)

_FENCED_JSON = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
DEFAULT_BASE_URL = "https://proxy.vectorinstitute.ai/v1"


def extract_json_text(raw: str) -> str:
    """Pull a JSON object string out of prose or markdown-fenced model output."""
    text = raw.strip()
    match = _FENCED_JSON.search(text)
    if match:
        return match.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return text
    return text[start : end + 1]


@dataclass(frozen=True)
class LLMSettings:
    """Connection settings for an OpenAI-compatible chat API."""

    api_key: str
    model: str
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: int = 180

    @classmethod
    def from_env(cls, default_model: str) -> LLMSettings:
        """Read ``VP_API_KEY``, ``TEACHER_MODEL``, and ``LLM_API_BASE_URL``."""
        api_key = os.getenv("VP_API_KEY", "")
        if not api_key:
            raise ValueError("Missing API key. Set VP_API_KEY in pii-train/.env (see .env.example).")
        return cls(
            api_key=api_key,
            model=os.getenv("TEACHER_MODEL", default_model),
            base_url=os.getenv("LLM_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
        )


class TeacherClient:
    """Thin wrapper around a chat completions endpoint."""

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings

    def complete(
        self,
        prompt: str,
        *,
        system: str,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Return the assistant text, retrying transient failures."""
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            body["response_format"] = response_format

        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            try:
                response = requests.post(
                    f"{self.settings.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.api_key}"},
                    json=body,
                    timeout=self.settings.timeout_seconds,
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"].get("content")
                if content is None:
                    raise ValueError(f"{self.settings.model} returned null content")
                return str(content)
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                # Response.__bool__ is False for 4xx/5xx, so compare to None.
                response_obj = exc.response if isinstance(exc, requests.HTTPError) else None
                status = response_obj.status_code if response_obj is not None else None
                retryable = status is None or status in _RETRYABLE_STATUSES
                if not retryable or attempt == max_attempts:
                    raise
                wait = min(2**attempt, 60)
                logger.warning("teacher request failed (%s), retry %d in %ds", status, attempt, wait)
                time.sleep(wait)
        raise RuntimeError(f"request to {self.settings.model} exhausted retries")

    def complete_json(self, prompt: str, *, system: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        """Request a JSON object and parse it, repairing minor syntax errors."""
        system = f"{system}\nRespond with a single JSON object only. No markdown fences or extra text."
        try:
            raw = self.complete(
                prompt,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code not in {400, 422}:
                raise
            raw = self.complete(prompt, system=system, temperature=temperature, max_tokens=max_tokens)

        parsed = json.loads(repair_json(extract_json_text(raw)))
        if not isinstance(parsed, dict):
            raise ValueError(f"teacher did not return a JSON object: {raw[:300]!r}")
        return cast(dict[str, Any], parsed)
