"""Runtime settings, read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
EXERCISES_PATH = DATA_DIR / "exercises.json"
REFERENCE_DIR = DATA_DIR / "reference"


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # "ollama" (local, free), "openai" (any OpenAI-compatible API: Groq, Gemini...),
    # or "none" (no LLM: the tutor only uses the human-written templates).
    backend: str = "ollama"
    model: str = "qwen2.5:7b-instruct"
    ollama_host: str = "http://localhost:11434"
    api_base: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    temperature: float = 0.2
    timeout: float = 60.0
    # Below this confidence the tutor neither confirms an answer nor gives an LLM hint.
    confidence_threshold: float = 0.6
    # Post-check that blocks any message revealing an answer too early.
    leak_guard: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            backend=os.getenv("TUTOR_BACKEND", cls.backend),
            model=os.getenv("TUTOR_MODEL", cls.model),
            ollama_host=os.getenv("OLLAMA_HOST", cls.ollama_host),
            api_base=os.getenv("TUTOR_API_BASE", cls.api_base),
            api_key=os.getenv("TUTOR_API_KEY", ""),
            temperature=float(os.getenv("TUTOR_TEMPERATURE", cls.temperature)),
            timeout=float(os.getenv("TUTOR_TIMEOUT", cls.timeout)),
            confidence_threshold=float(
                os.getenv("TUTOR_CONFIDENCE_THRESHOLD", cls.confidence_threshold)
            ),
            leak_guard=_bool(os.getenv("TUTOR_LEAK_GUARD"), cls.leak_guard),
        )
