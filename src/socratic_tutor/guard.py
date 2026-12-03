"""Leak guard: blocks any tutor message that reveals an answer too early.

Language models are trained to be helpful, so even with a strict prompt they tend
to "just give the answer". This check runs on every generated message, independently
of the prompt, and reports which forbidden answers the message contains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .tools import close, extract_numbers


@dataclass(frozen=True)
class Forbidden:
    step_id: str
    kind: str  # "numeric" | "choice"
    value: float | None = None
    tolerance: float = 0.01
    letter: str | None = None
    option_text: str | None = None


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .«»\"'")


def find_leaks(message: str, forbidden: list[Forbidden]) -> list[str]:
    """Return the step ids whose answer appears in the message."""
    leaks: list[str] = []
    numbers = extract_numbers(message)
    for f in forbidden:
        if f.kind == "numeric" and f.value is not None:
            for n in numbers:
                # A bare "40" (e.g. 40 true positives) is not read as 0.40;
                # only an explicit "40 %" is.
                if close(n.value, f.value, f.tolerance) or (
                    n.percent and close(n.value / 100, f.value, f.tolerance)
                ):
                    leaks.append(f.step_id)
                    break
        elif f.kind == "choice" and f.letter:
            # The option letter on its own, e.g. "la réponse B" or "B)".
            letter_re = rf"(?<![A-Za-zÀ-ÿ'’]){re.escape(f.letter)}(?![A-Za-zÀ-ÿ'’])"
            if re.search(letter_re, message):
                leaks.append(f.step_id)
            elif f.option_text and _normalise(f.option_text) in _normalise(message):
                leaks.append(f.step_id)
    return leaks
