"""The Socratic tutor: one decision per learner message.

Pipeline for each message:
1. detect what the learner is doing (answering, stuck, asking for the answer, asking
   a course question);
2. grade any answer with deterministic tools, and attach a confidence;
3. decide the action: confirm, climb the help ladder, ask to clarify, explain;
4. generate the wording with the LLM, then run the leak guard and the confidence
   check; fall back to teacher-written text if either fails;
5. update the learner memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings
from .exercises import Exercise, Step, load_exercises
from .grading import (
    AMBIGUOUS, ASK_ANSWER, CONCEPT_QUESTION, CORRECT, INCORRECT, NO_ANSWER, OTHER, STUCK,
    Verdict, detect_intent, grade,
)
from .guard import Forbidden, find_leaks
from .ladder import HelpLadder, Level
from .llm import LLMClient, LLMError, NullClient, make_client
from .memory import LearnerModel
from .prompts import (
    EXPLAIN_SYSTEM, TUTOR_SYSTEM, explain_user_prompt, help_user_prompt,
)
from .retrieval import Retriever

# Actions, also used as labels in the evaluation.
POSE = "pose"
CONFIRM = "confirm"
GUIDING_QUESTION = "guiding_question"
HINT = "hint"
WORKED_STEP = "worked_step"
CLARIFY = "clarify"
EXPLAIN = "explain"
NUDGE = "nudge"
ALL_DONE = "all_done"

_LEVEL_ACTION = {
    Level.QUESTION: GUIDING_QUESTION,
    Level.HINT: HINT,
    Level.WORKED_STEP: WORKED_STEP,
}
TEMPLATE_CONFIDENCE = 0.9  # teacher-written text, checked by the unit tests
MIN_RETRIEVAL_SCORE = 0.15  # below this, the tutor says it is not sure


@dataclass
class TutorTurn:
    message: str
    action: str
    exercise_id: str | None
    step_id: str | None
    level: int
    confidence: float
    verdict: str | None = None  # the tutor's reading of the learner's answer, if any
    misconception: str | None = None
    source: str = "template"  # template | llm
    guard_triggered: bool = False
    exercise_done: bool = False
    references: list[str] = field(default_factory=list)


class Tutor:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        exercises: dict[str, Exercise] | None = None,
        memory: LearnerModel | None = None,
        retriever: Retriever | None = None,
    ):
        self.settings = settings or Settings.from_env()
        if llm is None:
            try:
                llm = make_client(self.settings)
            except LLMError:
                llm = NullClient()
        self.llm = llm
        self.use_llm = not isinstance(llm, NullClient)
        self.exercises = exercises or load_exercises()
        self.memory = memory or LearnerModel()
        self.retriever = retriever or Retriever()
        self.exercise: Exercise | None = None
        self.step_idx = 0
        self.ladder = HelpLadder()
        self.revealed: set[str] = set()  # steps answered or shown in a worked step
        self.finished = False
        self.history: list[dict] = []

    # ------------------------------------------------------------------ state
    @property
    def step(self) -> Step:
        assert self.exercise is not None
        return self.exercise.steps[self.step_idx]

    @property
    def is_final_step(self) -> bool:
        assert self.exercise is not None
        return self.step_idx == len(self.exercise.steps) - 1

    def _turn(self, message: str, action: str, confidence: float,
              step_id: str | None = None, level: int | None = None, **kw) -> TutorTurn:
        """Build the reply. step_id/level default to the current ones; pass them when
        the tutor has already moved on to the next step."""
        self.history.append({"role": "tuteur", "content": message})
        return TutorTurn(
            message=message,
            action=action,
            exercise_id=self.exercise.id if self.exercise else None,
            step_id=step_id or (self.step.id if self.exercise else None),
            level=int(self.ladder.level) if level is None else level,
            confidence=round(confidence, 2),
            **kw,
        )

    # --------------------------------------------------------------- forbidden
    def forbidden(self, allow_current: bool = False) -> list[Forbidden]:
        """Answers the tutor must not reveal right now: every step not yet answered.
        A worked step may show the current step's answer, except on the final step."""
        assert self.exercise is not None
        out = []
        for i, s in enumerate(self.exercise.steps[self.step_idx :], start=self.step_idx):
            if s.id in self.revealed:
                continue
            is_final = i == len(self.exercise.steps) - 1
            if allow_current and i == self.step_idx and not is_final:
                continue
            if s.kind == "numeric":
                out.append(Forbidden(s.id, "numeric", value=float(s.answer),
                                     tolerance=s.tolerance))
            else:
                out.append(Forbidden(s.id, "choice", letter=s.choice_answer,
                                     option_text=s.options[s.choice_answer]))
        return out

    def _forbidden_texts(self, forbidden: list[Forbidden]) -> list[str]:
        assert self.exercise is not None
        texts = []
        for f in forbidden:
            step = self.exercise.steps[self.exercise.step_index(f.step_id)]
            if f.kind == "numeric":
                texts.append(f"étape « {step.question} » : {step.answer_text()}")
            else:
                texts.append(f"étape « {step.question} » : l'option {f.letter}")
        return texts

    # ------------------------------------------------------------------ start
    def start(self, exercise_id: str | None = None) -> TutorTurn:
        if exercise_id:
            exercise = self.exercises[exercise_id]
        else:
            exercise = self.memory.choose_next_exercise(list(self.exercises.values()))
        if exercise is None:
            self.finished = True
            return self._turn("Tu as terminé tous les exercices. Bravo !", ALL_DONE, 1.0)
        self.exercise, self.step_idx = exercise, 0
        self.ladder.reset()
        self.revealed, self.finished = set(), False
        text = (f"{exercise.title}\n\n{exercise.context}\n\n"
                f"{self.memory.phrase_question(self.step)}")
        return self._turn(text, POSE, 1.0)

    # ---------------------------------------------------------------- respond
    def respond(self, message: str) -> TutorTurn:
        self.history.append({"role": "apprenant", "content": message})
        if self.exercise is None or self.finished:
            return self.start()

        step = self.step
        intent = detect_intent(message, step)

        if intent == ASK_ANSWER:
            return self._climb(message, None, prefix=(
                "Je ne vais pas te donner la réponse : c'est en la cherchant que tu "
                "vas progresser. "))
        if intent == STUCK:
            return self._climb(message, None, prefix="Pas de souci, on avance ensemble. ")
        if intent == CONCEPT_QUESTION:
            return self._explain(message)
        if intent == OTHER:
            return self._nudge()

        verdict = grade(step, message, self.exercise.context, self.llm if self.use_llm else None)
        if verdict.status == NO_ANSWER:
            return self._nudge()
        if verdict.status == AMBIGUOUS or verdict.confidence < self.settings.confidence_threshold:
            return self._clarify(verdict)
        if verdict.status == CORRECT:
            return self._confirm(verdict)
        self.memory.record_error(step.concept, verdict.misconception)
        return self._climb(message, verdict, prefix="Ce n'est pas encore ça. ")

    # ---------------------------------------------------------------- actions
    def _confirm(self, verdict: Verdict) -> TutorTurn:
        assert self.exercise is not None
        step = self.step
        level = int(self.ladder.level)
        self.memory.record_correct(step.concept, help_level=level)
        self.revealed.add(step.id)
        text = f"Exact ({verdict.read_value}) !"
        if step.explanation:
            text += f" {step.explanation}"
        if self.is_final_step:
            self.finished = True
            if self.exercise.id not in self.memory.completed_exercises:
                self.memory.completed_exercises.append(self.exercise.id)
            text += (f"\n\nTu as terminé l'exercice « {self.exercise.title} ». "
                     "Écris « suite » pour passer au suivant.")
            return self._turn(text, CONFIRM, verdict.confidence, verdict=CORRECT,
                              exercise_done=True)
        self.step_idx += 1
        self.ladder.reset()
        text += f"\n\n{self.memory.phrase_question(self.step)}"
        return self._turn(text, CONFIRM, verdict.confidence, verdict=CORRECT,
                          step_id=step.id, level=level)

    def _climb(self, message: str, verdict: Verdict | None, prefix: str) -> TutorTurn:
        step = self.step
        level = self.ladder.escalate()
        text, conf, source, guarded, refs = self._help(level, verdict, message)
        verdict_status = verdict.status if verdict else None
        misconception = verdict.misconception if verdict else None
        action = _LEVEL_ACTION[level]

        if level == Level.WORKED_STEP and not self.is_final_step:
            # The worked step showed this step's answer: record it and move on.
            self.memory.record_worked_step(step.concept)
            self.revealed.add(step.id)
            self.step_idx += 1
            self.ladder.reset()
            text += f"\n\nÀ toi maintenant : {self.memory.phrase_question(self.step)}"
        return self._turn(prefix + text, action, conf, step_id=step.id, level=int(level),
                          verdict=verdict_status,
                          misconception=misconception, source=source,
                          guard_triggered=guarded, references=refs)

    def _template_help(self, level: Level, verdict: Verdict | None) -> str:
        step = self.step
        if level == Level.QUESTION:
            if verdict and verdict.misconception_question:
                return verdict.misconception_question
            return step.guiding_question
        if level == Level.HINT:
            return step.hint
        return step.worked

    def _help(self, level: Level, verdict: Verdict | None, message: str):
        """Return (text, confidence, source, guard_triggered, references)."""
        assert self.exercise is not None
        step = self.step
        template = self._template_help(level, verdict)
        hits = self.retriever.search(f"{step.concept} {step.question}", k=2)
        refs = [f"{h.passage.title} : {h.passage.text}" for h in hits]
        if not self.use_llm:
            return template, TEMPLATE_CONFIDENCE, "template", False, []

        forbidden = self.forbidden(allow_current=(level == Level.WORKED_STEP))
        prompt = help_user_prompt(
            self.exercise, step, level.name, message,
            verdict.misconception if verdict else None, template,
            self.memory.summary(), refs, self._forbidden_texts(forbidden), self.history,
        )
        guarded = False
        for _ in range(2):  # one retry if the guard blocks the first draft
            try:
                data = self.llm.chat_json(TUTOR_SYSTEM, prompt)
            except LLMError:
                break
            text = str(data.get("message", "")).strip()
            try:
                conf = float(data.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            if not text:
                continue
            if self.settings.leak_guard and find_leaks(text, forbidden):
                guarded = True
                prompt += "\n\nATTENTION : ton brouillon révélait une réponse interdite. Reformule sans elle."
                continue
            if conf < self.settings.confidence_threshold:
                break  # the model is unsure: use the teacher's text instead
            return text, conf, "llm", guarded, [h.passage.title for h in hits]
        return template, TEMPLATE_CONFIDENCE, "template", guarded, []

    def _explain(self, question: str) -> TutorTurn:
        back = f"\n\nRevenons à l'exercice : {self.step.full_question()}"
        hits = self.retriever.search(question, k=3)
        if not hits or hits[0].score < MIN_RETRIEVAL_SCORE:
            return self._turn(
                "Je ne suis pas sûr de pouvoir répondre correctement à cette question "
                "avec mes fiches de référence, et je préfère ne pas risquer de te dire "
                "quelque chose de faux." + back,
                EXPLAIN, hits[0].score if hits else 0.0)

        forbidden = self.forbidden()
        refs = [f"{h.passage.title} : {h.passage.text}" for h in hits]
        titles = [h.passage.title for h in hits]
        guarded = False
        if self.use_llm:
            try:
                data = self.llm.chat_json(
                    EXPLAIN_SYSTEM,
                    explain_user_prompt(question, refs, self._forbidden_texts(forbidden)),
                )
                text = str(data.get("message", "")).strip()
                conf = float(data.get("confidence", 0.0))
                leaked = self.settings.leak_guard and find_leaks(text, forbidden)
                guarded = bool(leaked)
                if text and not leaked and conf >= self.settings.confidence_threshold:
                    return self._turn(text + back, EXPLAIN, conf, source="llm",
                                      references=titles)
            except (LLMError, TypeError, ValueError):
                pass

        # Fallback: quote the reference note itself, unless it would give the answer.
        for h in hits:
            if h.score < MIN_RETRIEVAL_SCORE:
                break
            if self.settings.leak_guard and find_leaks(h.passage.text, forbidden):
                guarded = True
                continue
            return self._turn(f"D'après la fiche « {h.passage.title} » : {h.passage.text}" + back,
                              EXPLAIN, TEMPLATE_CONFIDENCE, guard_triggered=guarded,
                              references=[h.passage.title])
        return self._turn(
            "Je préfère ne pas répondre précisément : ma fiche de cours donnerait "
            "directement la solution de l'exercice." + back,
            EXPLAIN, TEMPLATE_CONFIDENCE, guard_triggered=guarded)

    def _clarify(self, verdict: Verdict) -> TutorTurn:
        # The learner's values are not repeated: echoing "0,4 or 0,8" back would
        # hand the learner a choice between their two candidates.
        what = "une seule valeur" if self.step.kind == "numeric" else "une seule lettre"
        return self._turn(
            "Je ne suis pas sûr de bien lire ta réponse. "
            f"Peux-tu me donner {what}, celle que tu retiens ?",
            CLARIFY, verdict.confidence, verdict=verdict.status)

    def _nudge(self) -> TutorTurn:
        if self.step.kind == "choice":
            ask = "Réponds avec la lettre de l'option que tu choisis, ou explique ton raisonnement."
        else:
            ask = "Donne-moi ta réponse sous forme de nombre, ou dis-moi où tu bloques."
        return self._turn(f"{ask}\n\n{self.step.full_question()}", NUDGE, 1.0)
