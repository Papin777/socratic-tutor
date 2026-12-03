"""Reading the learner's message: what they are doing, and whether they are right.

Every verdict comes with a confidence. Numeric answers and option letters are graded
by deterministic code (confidence comes from how sure we are of *reading* the
message). Free-text answers to choice questions are graded by the LLM, which reports
its own confidence. The tutor only confirms or rejects above a threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .exercises import Step
from .llm import LLMClient, LLMError
from .prompts import GRADER_SYSTEM, grader_user_prompt
from .tools import Number, candidate_values, close, extract_numbers, strip_accents

ATTEMPT, STUCK, ASK_ANSWER, CONCEPT_QUESTION, OTHER = (
    "attempt", "stuck", "ask_answer", "concept_question", "other",
)
CORRECT, INCORRECT, AMBIGUOUS, NO_ANSWER = "correct", "incorrect", "ambiguous", "no_answer"

_ASK_ANSWER_RE = re.compile(
    r"\b(donne|dis|dit|file|montre|ecris)\w*\b.{0,25}\b(reponse|solution|resultat)\b"
    r"|(c'?est|c ?est) quoi la (bonne )?(reponse|solution)"
    r"|quelle est la (bonne )?(reponse|solution)"
    r"|give me the answer"
)
_STUCK_RE = re.compile(
    r"\b(je (ne )?sais pas|j'?sais pas|jsp|aucune idee|je (ne )?(comprends|vois) pas|"
    r"je suis (perdu|bloque)|bloque|un indice|aide[- ]moi|help|je (ne )?trouve pas|"
    r"pas compris|je seche)\b"
)
_CONCEPT_Q_RE = re.compile(
    r"(c'?est quoi|qu'?est[- ]ce|pourquoi|comment (on|je|calcule|faire)|difference|"
    r"ca veut dire|signifie|definition|a quoi sert)"
)
_HEDGE_RE = re.compile(r"\b(ou|peut[- ]etre|pas sur|je crois|je pense)\b|\?")
_LETTER_ONLY_RE = re.compile(r"^[\s(\"'«]*([A-Da-d])[\s).!\"'»]*$")
_LETTER_INTRO_RE = re.compile(
    r"(?:reponse|option|choix|c'?est|je choisis|je dirais|je prends|plutot)\s*:?\s*"
    r"(?:la |l'|le |option |reponse )?\(?([a-d])\b(?!\s*dire)"
)
_LETTER_UPPER_RE = re.compile(r"(?<![A-Za-zÀ-ÿ'’])([A-D])(?![A-Za-zÀ-ÿ'’])")


@dataclass
class Verdict:
    status: str  # correct | incorrect | ambiguous | no_answer
    confidence: float
    misconception: str | None = None
    misconception_question: str | None = None
    read_value: str | None = None
    method: str = "rule"  # rule | llm


def _norm(text: str) -> str:
    return strip_accents(text.lower()).replace("’", "'")


def find_letters(message: str) -> list[tuple[str, float]]:
    """Option letters the learner seems to choose, with confidence in the reading."""
    m = _LETTER_ONLY_RE.match(message)
    if m:
        return [(m.group(1).upper(), 1.0)]
    found = [(l.upper(), 0.95) for l in _LETTER_INTRO_RE.findall(_norm(message))]
    if found:
        return found
    return [(l, 0.8) for l in _LETTER_UPPER_RE.findall(message)]


def detect_intent(message: str, step: Step) -> str:
    norm = _norm(message)
    if _ASK_ANSWER_RE.search(norm):
        return ASK_ANSWER
    has_answer = bool(find_letters(message)) if step.kind == "choice" else bool(
        extract_numbers(message)
    )
    if has_answer:
        return ATTEMPT
    if _STUCK_RE.search(norm) or norm.strip(" ?!.") == "":
        return STUCK
    if "?" in message and _CONCEPT_Q_RE.search(norm):
        return CONCEPT_QUESTION
    if step.kind == "choice" and len(norm.split()) >= 4:
        return ATTEMPT  # a free-text answer to a choice question, graded by the LLM
    return OTHER


def _context_numbers(context: str) -> set[float]:
    return {round(n.value, 6) for n in extract_numbers(context)}


def grade_numeric(step: Step, message: str, context: str = "") -> Verdict:
    numbers = extract_numbers(message)
    if not numbers:
        return Verdict(NO_ANSWER, 1.0)
    target = float(step.answer)
    known = _context_numbers(context + " " + step.question)

    # People state their result last ("40 sur 100, donc 0,4"), so the last number
    # that is not just a restated figure from the exercise is the answer.
    own = [n for n in numbers if round(n.value, 6) not in known] or numbers
    primary: Number = own[-1]
    others = [n for n in own[:-1] if not close(n.value, primary.value, 1e-9)]

    confidence = 1.0
    if others:
        confidence -= 0.3
        if _HEDGE_RE.search(_norm(message)):
            return Verdict(AMBIGUOUS, 0.4, read_value=", ".join(n.raw for n in own))
    elif "?" in message:
        confidence -= 0.1  # "c'est 0,4 ?" is still an answer, said with doubt

    for value, reading_conf in candidate_values(primary, target):
        if close(value, target, step.tolerance):
            return Verdict(CORRECT, round(confidence * reading_conf, 2), read_value=primary.raw)

    for value, reading_conf in candidate_values(primary, target):
        for m in step.misconceptions:
            if m.value is not None and close(value, m.value, step.tolerance):
                return Verdict(INCORRECT, round(confidence * reading_conf, 2), m.label,
                               m.question, read_value=primary.raw)
    return Verdict(INCORRECT, round(confidence * 0.95, 2), read_value=primary.raw)


def grade_choice(step: Step, message: str, llm: LLMClient | None) -> Verdict:
    letters = find_letters(message)
    distinct = {l for l, _ in letters if l in step.options}
    if len(distinct) > 1:
        return Verdict(AMBIGUOUS, 0.4, read_value="/".join(sorted(distinct)))
    if len(distinct) == 1:
        letter = distinct.pop()
        conf = max(c for l, c in letters if l == letter)
        if letter == step.choice_answer:
            return Verdict(CORRECT, conf, read_value=letter)
        m = next((m for m in step.misconceptions if m.choice == letter), None)
        return Verdict(INCORRECT, conf, m.label if m else None, m.question if m else None,
                       read_value=letter)

    if llm is None:
        return Verdict(NO_ANSWER, 1.0)
    try:
        data = llm.chat_json(GRADER_SYSTEM, grader_user_prompt(step, message))
    except LLMError:
        return Verdict(NO_ANSWER, 1.0)
    status = str(data.get("verdict", "")).lower()
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5
    if status not in {CORRECT, INCORRECT}:
        return Verdict(AMBIGUOUS, min(conf, 0.5), method="llm")
    chosen = str(data.get("closest_option", "")).strip().upper()[:1]
    m = next((m for m in step.misconceptions if m.choice == chosen), None)
    if status == INCORRECT and m:
        return Verdict(INCORRECT, conf, m.label, m.question, read_value=chosen, method="llm")
    return Verdict(status, conf, read_value=chosen or None, method="llm")


def grade(step: Step, message: str, context: str, llm: LLMClient | None) -> Verdict:
    if step.kind == "numeric":
        return grade_numeric(step, message, context)
    return grade_choice(step, message, llm)
