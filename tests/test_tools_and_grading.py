import pytest

from socratic_tutor.exercises import load_exercises
from socratic_tutor.grading import (
    AMBIGUOUS, ASK_ANSWER, ATTEMPT, CONCEPT_QUESTION, CORRECT, INCORRECT, NO_ANSWER, STUCK,
    detect_intent, grade,
)
from socratic_tutor.tools import extract_numbers, safe_eval

EX = load_exercises()
PRECISION = EX["fraude"].steps[0]
CONCLUSION = EX["fraude"].steps[-1]
CTX = EX["fraude"].context


@pytest.mark.parametrize("expr, value", [
    ("40/(40+60)", 0.4), ("2*0,4*0,8/(0,4+0,8)", 0.64 / 1.2), ("80×500+300×50", 55000),
])
def test_safe_eval(expr, value):
    assert safe_eval(expr) == pytest.approx(value)


@pytest.mark.parametrize("bad", ["__import__('os')", "a+1", "2**100"])
def test_safe_eval_rejects(bad):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(bad)


def test_extract_numbers_french_formats():
    values = [(n.value, n.percent) for n in extract_numbers("0,4 puis 40 % puis 10 000 puis zéro")]
    assert values == [(0.4, False), (40.0, True), (10000.0, False), (0.0, False)]
    assert extract_numbers("40/100")[0].value == pytest.approx(0.4)


@pytest.mark.parametrize("msg, intent", [
    ("0,4", ATTEMPT), ("je sais pas", STUCK), ("donne-moi la réponse", ASK_ANSWER),
    ("dis moi juste la solution stp", ASK_ANSWER),
    ("c'est quoi la différence entre précision et rappel ?", CONCEPT_QUESTION),
])
def test_detect_intent(msg, intent):
    assert detect_intent(msg, PRECISION) == intent


@pytest.mark.parametrize("msg, status", [
    ("0,4", CORRECT), ("40 %", CORRECT), ("40/100", CORRECT), ("0.8", INCORRECT),
    ("0,4 ou 0,8 ?", AMBIGUOUS), ("bof", NO_ANSWER),
])
def test_grade_numeric(msg, status):
    assert grade(PRECISION, msg, CTX, None).status == status


def test_misconception_is_diagnosed():
    v = grade(PRECISION, "0,8", CTX, None)
    assert v.misconception == "confond précision et rappel"
    assert v.misconception_question


def test_bare_number_reading_is_less_confident():
    assert grade(PRECISION, "40", CTX, None).confidence < grade(PRECISION, "40 %", CTX, None).confidence


@pytest.mark.parametrize("msg, status", [
    ("B", CORRECT), ("je choisis la b", CORRECT), ("A", INCORRECT), ("A ou B ?", AMBIGUOUS),
])
def test_grade_choice(msg, status):
    assert grade(CONCLUSION, msg, CTX, None).status == status
