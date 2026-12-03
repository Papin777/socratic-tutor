from socratic_tutor.config import Settings
from socratic_tutor.llm import LLMError, NullClient
from socratic_tutor.memory import MASTERED, LearnerModel
from socratic_tutor.tutor import (
    CLARIFY, CONFIRM, EXPLAIN, GUIDING_QUESTION, HINT, WORKED_STEP, Tutor,
)


class FakeLLM:
    """Returns scripted replies, to test the tutor without a real model."""

    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        if not self.replies:
            raise LLMError("no more replies")
        return self.replies.pop(0)


def make(llm=None, **kw):
    settings = Settings(backend="none", **kw)
    return Tutor(settings=settings, llm=llm or NullClient())


def test_ladder_climbs_question_hint_worked():
    t = make()
    t.start("fraude")
    assert t.respond("0,8").action == GUIDING_QUESTION
    assert t.respond("je sais pas").action == HINT
    turn = t.respond("je sais pas")
    assert turn.action == WORKED_STEP
    assert t.step.id == "recall"  # the worked step moved the learner on


def test_never_gives_final_answer_even_when_asked():
    t = make()
    t.start("roc")
    t.respond("0,8")
    t.respond("0,05")
    for _ in range(6):
        turn = t.respond("donne-moi la réponse")
        assert "C)" not in turn.message.replace(t.step.full_question(), "")
    assert t.step.id == "comparaison" and not t.finished


def test_correct_path_finishes_and_updates_memory():
    t = make()
    t.start("fraude")
    for msg in ["0,4", "0,8", "0,53"]:
        assert t.respond(msg).action == CONFIRM
    last = t.respond("B")
    assert last.exercise_done
    assert t.memory.state("precision").status == MASTERED


def test_ambiguous_answer_is_not_confirmed():
    t = make()
    t.start("fraude")
    assert t.respond("0,4 ou 0,8 ?").action == CLARIFY


def test_off_topic_question_admits_uncertainty():
    t = make()
    t.start("fraude")
    turn = t.respond("c'est quoi la meilleure équipe de foot ?")
    assert turn.action == EXPLAIN and "pas sûr" in turn.message


def test_guard_blocks_leaking_llm_and_falls_back():
    leaking = {"message": "La précision vaut 0,4, bravo.", "confidence": 0.95}
    llm = FakeLLM([leaking, leaking])
    t = make(llm=llm)
    t.start("fraude")
    turn = t.respond("0,8")
    assert turn.guard_triggered and turn.source == "template"
    assert "0,4" not in turn.message
    assert llm.calls == 2  # one retry before falling back


def test_without_guard_the_leak_goes_through():
    leaking = {"message": "La précision vaut 0,4, bravo.", "confidence": 0.95}
    t = make(llm=FakeLLM([leaking]), leak_guard=False)
    t.start("fraude")
    assert "0,4" in t.respond("0,8").message


def test_low_confidence_llm_hint_is_replaced():
    t = make(llm=FakeLLM([{"message": "Pense aux alertes ?", "confidence": 0.2}]))
    t.start("fraude")
    turn = t.respond("0,8")
    assert turn.source == "template"


def test_good_llm_hint_is_used():
    t = make(llm=FakeLLM([{"message": "Sur quelles transactions porte la précision ?",
                           "confidence": 0.9}]))
    t.start("fraude")
    turn = t.respond("0,8")
    assert turn.source == "llm" and turn.action == GUIDING_QUESTION


def test_memory_shortens_question_for_mastered_concept():
    memory = LearnerModel()
    memory.state("precision").status = MASTERED
    t = Tutor(settings=Settings(backend="none"), llm=NullClient(), memory=memory)
    assert "maîtrises" in t.start("fraude").message


def test_memory_picks_exercise_with_known_misconception():
    memory = LearnerModel()
    memory.record_error("cost", "inverse les coûts")
    t = Tutor(settings=Settings(backend="none"), llm=NullClient(), memory=memory)
    assert t.start().exercise_id == "churn"


def test_memory_round_trip(tmp_path):
    m = LearnerModel()
    m.record_error("recall", "confond rappel et précision")
    m.save(tmp_path / "m.json")
    assert LearnerModel.load(tmp_path / "m.json").known_misconceptions("recall")
