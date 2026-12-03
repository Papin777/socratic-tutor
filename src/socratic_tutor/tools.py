"""Deterministic tools: a safe calculator and a number reader for French text.

The tutor never trusts the language model with arithmetic. Every reference answer is
computed here from the exercise's formula, and every learner answer is read and
compared here.
"""

from __future__ import annotations

import ast
import operator
import re
import unicodedata
from dataclasses import dataclass

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _normalise_expression(expr: str) -> str:
    expr = expr.replace("×", "*").replace("÷", "/").replace("·", "*")
    expr = re.sub(r"(\d),(\d)", r"\1.\2", expr)  # French decimal comma
    return expr


def safe_eval(expr: str) -> float:
    """Evaluate a pure arithmetic expression (no names, no calls)."""
    tree = ast.parse(_normalise_expression(expr).strip(), mode="eval")

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_ev(node.operand))
        raise ValueError(f"unsupported expression element: {ast.dump(node)}")

    return _ev(tree)


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


@dataclass(frozen=True)
class Number:
    value: float
    raw: str
    percent: bool = False
    expression: bool = False
    start: int = 0

    def as_proportion(self) -> float:
        return self.value / 100 if self.percent else self.value


_THOUSANDS_RE = re.compile(r"(\d)[   ](\d{3})(?!\d)")
_EXPR_RE = re.compile(r"[\d(][\d\s.,+\-*/()×÷·]*[\d)]")
_NUM_RE = re.compile(r"(?<![\w.])(-?\d+(?:[.,]\d+)?)(\s*%)?")
_WORD_NUMBERS = {"zero": 0.0, "nul": 0.0, "nulle": 0.0}


def _join_thousands(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = _THOUSANDS_RE.sub(r"\1\2", text)
    return text


def extract_numbers(text: str) -> list[Number]:
    """Return the numbers written in a message, in order of appearance.

    Arithmetic expressions such as "40/(40+60)" are evaluated and returned as one
    number; percentages are flagged; "10 000" is read as 10000.
    """
    text = _join_thousands(text)
    found: list[Number] = []
    masked = list(text)

    for m in _EXPR_RE.finditer(text):
        chunk = m.group(0).strip()
        if not re.search(r"\d\s*[+\-*/×÷·]\s*[\d(]", chunk):
            continue
        try:
            value = safe_eval(chunk)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            continue
        after = text[m.end() : m.end() + 3]
        found.append(
            Number(value, chunk, percent=after.lstrip().startswith("%"),
                   expression=True, start=m.start())
        )
        for i in range(m.start(), m.end()):
            masked[i] = " "

    rest = "".join(masked)
    for m in _NUM_RE.finditer(rest):
        value = float(m.group(1).replace(",", "."))
        found.append(Number(value, m.group(0).strip(), percent=bool(m.group(2)),
                            start=m.start()))

    plain = strip_accents(text.lower())
    for word, value in _WORD_NUMBERS.items():
        for m in re.finditer(rf"\b{word}\b", plain):
            found.append(Number(value, word, start=m.start()))

    return sorted(found, key=lambda n: n.start)


def candidate_values(number: Number, target: float) -> list[tuple[float, float]]:
    """Possible readings of a learner's number as (value, confidence in that reading).

    For a proportion (target in [0, 1]) "40 %" means 0.40 for sure, while a bare "40"
    probably means 40 % too, but we are less certain.
    """
    if number.percent:
        return [(number.value / 100, 1.0)]
    readings = [(number.value, 1.0)]
    if 0 <= target <= 1 and 1 < number.value <= 100:
        readings.append((number.value / 100, 0.8))
    return readings


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol + 1e-9
