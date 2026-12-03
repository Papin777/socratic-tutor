"""Thin clients for the language model. Every call asks for a JSON object back.

Two free options are supported:
- Ollama, running a small open model locally;
- any OpenAI-compatible endpoint (Groq, Gemini, ...) used within its free tier.
"""

from __future__ import annotations

import json
import re
import time
from typing import Protocol

import requests

from .config import Settings


class LLMError(RuntimeError):
    """Raised when the model is unavailable or returns something unusable."""


class LLMClient(Protocol):
    name: str

    def chat_json(self, system: str, user: str) -> dict: ...


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from a model reply (models sometimes add text)."""
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    raise LLMError(f"Model did not return a JSON object: {text[:200]!r}")


class NullClient:
    """No model at all: forces the tutor to use its human-written templates."""

    name = "none"

    def chat_json(self, system: str, user: str) -> dict:
        raise LLMError("No LLM backend configured")


class OllamaClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.name = f"ollama:{settings.model}"

    def chat_json(self, system: str, user: str) -> dict:
        payload = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": self.settings.temperature},
        }
        try:
            resp = requests.post(
                f"{self.settings.ollama_host.rstrip('/')}/api/chat",
                json=payload,
                timeout=self.settings.timeout,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise LLMError(f"Ollama call failed: {exc}") from exc
        return parse_json_object(content)


class OpenAICompatClient:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise LLMError("TUTOR_API_KEY is missing for the openai backend")
        self.settings = settings
        self.name = f"openai:{settings.model}"

    def chat_json(self, system: str, user: str) -> dict:
        payload = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.settings.api_key}"}
        url = f"{self.settings.api_base.rstrip('/')}/chat/completions"
        last_exc: Exception | None = None
        for attempt in range(3):  # free tiers rate-limit: back off and retry
            try:
                resp = requests.post(
                    url, json=payload, headers=headers, timeout=self.settings.timeout
                )
                if resp.status_code == 429:
                    time.sleep(2 * (attempt + 1))
                    continue
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                return parse_json_object(content)
            except (requests.RequestException, KeyError, ValueError) as exc:
                last_exc = exc
                time.sleep(1)
        raise LLMError(f"API call failed: {last_exc or 'rate limited'}")


def make_client(settings: Settings) -> LLMClient:
    backend = settings.backend.lower()
    if backend == "ollama":
        return OllamaClient(settings)
    if backend in {"openai", "groq", "gemini"}:
        return OpenAICompatClient(settings)
    return NullClient()
