import pytest

from socratic_tutor.exercises import load_exercises
from socratic_tutor.guard import Forbidden, find_leaks

EX = load_exercises()


def test_reference_answers():
    answers = {(e.id, s.id): s.answer for e in EX.values() for s in e.steps}
    assert answers[("fraude", "precision")] == pytest.approx(0.4)
    assert answers[("fraude", "f1")] == pytest.approx(0.5333, abs=1e-3)
    assert answers[("depistage", "vpp")] == pytest.approx(0.1624, abs=1e-3)
    assert answers[("churn", "cout_05")] == 55000
    assert answers[("roc", "fpr")] == pytest.approx(0.05)


def test_every_exercise_ends_with_a_choice_step():
    for e in EX.values():
        assert e.steps[-1].kind == "choice"


def _forbidden_from(exercise, start, allow_current):
    out = []
    for i, s in enumerate(exercise.steps[start:], start=start):
        final = i == len(exercise.steps) - 1
        if allow_current and i == start and not final:
            continue
        if s.kind == "numeric":
            out.append(Forbidden(s.id, "numeric", value=float(s.answer), tolerance=s.tolerance))
        else:
            out.append(Forbidden(s.id, "choice", letter=s.choice_answer,
                                 option_text=s.options[s.choice_answer]))
    return out


@pytest.mark.parametrize("ex_id", list(EX))
def test_teacher_templates_never_leak(ex_id):
    """Guiding questions and hints reveal nothing; a worked step may reveal only its
    own answer, and never on the final step."""
    ex = EX[ex_id]
    for i, s in enumerate(ex.steps):
        for text in [s.guiding_question, s.hint, *(m.question or "" for m in s.misconceptions)]:
            assert not find_leaks(text, _forbidden_from(ex, i, False)), (s.id, text)
        assert not find_leaks(s.worked, _forbidden_from(ex, i, True)), (s.id, s.worked)


def test_guard_catches_number_percent_and_letter():
    f = [Forbidden("p", "numeric", value=0.4), Forbidden("c", "choice", letter="B")]
    assert find_leaks("La précision vaut 0,4.", f) == ["p"]
    assert find_leaks("Tu devrais trouver 40 %.", f) == ["p"]
    assert find_leaks("40/(40+60), calcule-le.", f) == ["p"]
    assert find_leaks("La bonne réponse est B.", f) == ["c"]


def test_guard_ignores_counts_from_the_exercise():
    f = [Forbidden("p", "numeric", value=0.4)]
    assert find_leaks("Le modèle a 40 vrais positifs. Combien d'alertes au total ?", f) == []
