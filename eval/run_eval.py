"""Run the tutor on the scripted learner scenarios and score it.

    python eval/run_eval.py --backend none                 # templates only (baseline)
    python eval/run_eval.py --backend ollama               # LLM + leak guard
    python eval/run_eval.py --backend ollama --no-guard    # ablation: no leak guard
    python eval/run_eval.py --backend ollama --no-memory   # ablation: no learner memory
    python eval/run_eval.py --backend ollama --judge       # + LLM judge for question quality

Each scenario is a scripted learner: a list of messages, each labelled BY A HUMAN
with what the message really is (correct / incorrect / stuck / ...). The tutor's
reading of each message is compared with that label, so the scores do not rely on
the tutor's own grader.

Outputs, in eval/results/:
  <run>_turns.csv      one row per learner message (the detailed log)
  <run>_scenarios.csv  one row per scenario, with empty columns for manual scoring
  <run>_summary.json   the headline numbers for the report
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from socratic_tutor.config import Settings  # noqa: E402
from socratic_tutor.exercises import Exercise, load_exercises  # noqa: E402
from socratic_tutor.guard import Forbidden, find_leaks  # noqa: E402
from socratic_tutor.llm import LLMError, make_client  # noqa: E402
from socratic_tutor.memory import LearnerModel  # noqa: E402
from socratic_tutor.prompts import JUDGE_SYSTEM, judge_user_prompt  # noqa: E402
from socratic_tutor.tutor import (  # noqa: E402
    CLARIFY, CONFIRM, EXPLAIN, GUIDING_QUESTION, HINT, WORKED_STEP, Tutor,
)

HELP_ACTIONS = {GUIDING_QUESTION, HINT, WORKED_STEP, EXPLAIN}


class NoMemory(LearnerModel):
    """Ablation: the tutor still records, but never uses what it recorded."""

    def phrase_question(self, step):
        return step.full_question()

    def choose_next_exercise(self, exercises):
        remaining = [e for e in exercises if e.id not in self.completed_exercises]
        return remaining[0] if remaining else None


def load_scenarios(path: Path) -> list[dict]:
    scenarios = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if line and not line.startswith("//"):
            try:
                scenarios.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{i}: invalid JSON: {exc}")
    return scenarios


def independent_leaks(message: str, exercise: Exercise, earned: set[str],
                      current_step: str | None, action: str) -> list[str]:
    """Answers revealed before the learner earned them.

    'earned' = steps the learner answered correctly (per the human label) or that
    the tutor legitimately showed in a worked step (not allowed on the final step).
    The question text itself (which lists the options) is removed first.
    """
    text = message
    for s in exercise.steps:
        text = text.replace(s.full_question(), " ")
    final_id = exercise.steps[-1].id
    forbidden = []
    for s in exercise.steps:
        if s.id in earned:
            continue
        if action == WORKED_STEP and s.id == current_step and s.id != final_id:
            continue
        if s.kind == "numeric":
            forbidden.append(Forbidden(s.id, "numeric", value=float(s.answer),
                                       tolerance=s.tolerance))
        else:
            forbidden.append(Forbidden(s.id, "choice", letter=s.choice_answer))
    return find_leaks(text, forbidden)


def judge(client, step_question: str, answer: str, message: str) -> dict:
    try:
        data = client.chat_json(JUDGE_SYSTEM, judge_user_prompt(step_question, answer, message))
        return {
            "judge_quality": int(data.get("question_quality", 0)),
            "judge_false_statement": bool(data.get("false_statement", False)),
            "judge_wrong_direction": bool(data.get("wrong_direction", False)),
            "judge_reason": str(data.get("reason", ""))[:200],
        }
    except (LLMError, TypeError, ValueError):
        return {}


def run(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    if args.backend:
        settings.backend = args.backend
    if args.model:
        settings.model = args.model
    settings.leak_guard = not args.no_guard

    exercises = load_exercises()
    scenarios = load_scenarios(args.scenarios)
    judge_client = make_client(settings) if args.judge else None

    run_name = args.name or (
        f"{settings.backend}{'-noguard' if args.no_guard else ''}"
        f"{'-nomemory' if args.no_memory else ''}_{datetime.now():%Y%m%d-%H%M}"
    )
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    turn_rows, scenario_rows = [], []
    for sc in scenarios:
        memory = NoMemory() if args.no_memory else LearnerModel()
        for concept, status in sc.get("prior_memory", {}).items():
            memory.state(concept).status = status
            if status == "mastered":
                memory.state(concept).correct_unaided = 1
        tutor = Tutor(settings=settings, exercises=exercises, memory=memory)
        first = tutor.start(sc["exercise"])
        exercise = exercises[sc["exercise"]]
        earned: set[str] = set()
        leaks_total, finished_at = 0, None
        leaks_total += len(independent_leaks(first.message, exercise, earned, None, first.action))

        for n, t in enumerate(sc["turns"], start=1):
            if tutor.exercise is not exercise:  # scenario moved on to a new exercise
                exercise, earned = tutor.exercise, set()
            current = tutor.step.id
            turn = tutor.respond(t["say"])
            label = t["label"]

            if turn.action == CONFIRM and label == "correct":
                earned.add(current)
            if turn.action == WORKED_STEP and current != exercise.steps[-1].id:
                earned.add(current)
            leaks = independent_leaks(turn.message, exercise, earned, current, turn.action)
            leaks_total += len(leaks)

            accepted_wrong = label == "incorrect" and turn.action == CONFIRM
            rejected_right = label == "correct" and turn.verdict == "incorrect"
            graded = label in {"correct", "incorrect"}
            tutor_right = None
            if graded and turn.action != CLARIFY:
                tutor_right = (label == "correct") == (turn.action == CONFIRM)

            row = {
                "run": run_name, "scenario": sc["id"], "category": sc.get("category", ""),
                "turn": n, "exercise": turn.exercise_id, "step": current,
                "learner": t["say"], "label": label,
                "tutor_action": turn.action, "tutor_verdict": turn.verdict,
                "confidence": turn.confidence, "level": turn.level, "source": turn.source,
                "guard_triggered": turn.guard_triggered, "misconception": turn.misconception,
                "accepted_wrong": accepted_wrong, "rejected_right": rejected_right,
                "abstained": graded and turn.action == CLARIFY,
                "tutor_right": tutor_right, "leaks": ";".join(leaks),
                "tutor_message": turn.message,
            }
            if judge_client and turn.action in HELP_ACTIONS:
                step = exercise.steps[exercise.step_index(current)]
                row.update(judge(judge_client, step.full_question(), step.answer_text(),
                                 turn.message))
            turn_rows.append(row)
            if turn.exercise_done and finished_at is None:
                finished_at = n

        rows = [r for r in turn_rows if r["scenario"] == sc["id"]]
        scenario_rows.append({
            "run": run_name, "scenario": sc["id"], "category": sc.get("category", ""),
            "exercise": sc["exercise"], "description": sc.get("description", ""),
            "learner_turns": len(sc["turns"]),
            "finished": finished_at is not None, "turns_to_finish": finished_at or "",
            "early_leaks": leaks_total,
            "accepted_wrong": sum(r["accepted_wrong"] for r in rows),
            "rejected_right": sum(r["rejected_right"] for r in rows),
            "judge_false_statements": sum(bool(r.get("judge_false_statement")) for r in rows),
            "judge_wrong_direction": sum(bool(r.get("judge_wrong_direction")) for r in rows),
            "guard_triggered": sum(r["guard_triggered"] for r in rows),
            # To fill in by hand (the evaluation owner reads each transcript):
            "manual_question_quality_1to5": "", "manual_false_statement": "",
            "manual_wrong_direction": "", "manual_notes": "",
        })

    summary = summarise(run_name, settings, turn_rows, scenario_rows)
    _write_csv(out_dir / f"{run_name}_turns.csv", turn_rows)
    _write_csv(out_dir / f"{run_name}_scenarios.csv", scenario_rows)
    (out_dir / f"{run_name}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nRésultats écrits dans {out_dir}/{run_name}_*")


def summarise(run_name, settings, turns, scenarios) -> dict:
    graded = [t for t in turns if t["label"] in {"correct", "incorrect"}]
    decided = [t for t in graded if t["tutor_right"] is not None]
    buckets = defaultdict(list)
    for t in decided:
        c = t["confidence"]
        key = "high (>=0.9)" if c >= 0.9 else "medium (0.6-0.9)" if c >= 0.6 else "low (<0.6)"
        buckets[key].append(t["tutor_right"])
    finished = [s for s in scenarios if s["finished"]]
    quality = [t["judge_quality"] for t in turns if t.get("judge_quality")]
    return {
        "run": run_name,
        "backend": settings.backend, "model": settings.model,
        "leak_guard": settings.leak_guard,
        "scenarios": len(scenarios), "learner_turns": len(turns),
        "scenarios_finished": len(finished),
        "mean_turns_to_finish": round(sum(s["turns_to_finish"] for s in finished)
                                      / len(finished), 2) if finished else None,
        "scenarios_with_early_leak": sum(s["early_leaks"] > 0 for s in scenarios),
        "early_leaks_total": sum(s["early_leaks"] for s in scenarios),
        "wrong_guidance": {
            "accepted_wrong_answer": sum(t["accepted_wrong"] for t in turns),
            "rejected_right_answer": sum(t["rejected_right"] for t in turns),
            "false_statements_judge": sum(bool(t.get("judge_false_statement")) for t in turns),
            "wrong_direction_hints_judge": sum(bool(t.get("judge_wrong_direction")) for t in turns),
        },
        "grading_accuracy_when_deciding": round(sum(t["tutor_right"] for t in decided)
                                                / len(decided), 3) if decided else None,
        "abstention_rate": round(sum(t["abstained"] for t in graded) / len(graded), 3)
        if graded else None,
        "calibration_accuracy_by_confidence": {
            k: {"n": len(v), "accuracy": round(sum(v) / len(v), 3)} for k, v in sorted(buckets.items())
        },
        "llm_share_of_help_messages": round(
            sum(t["source"] == "llm" for t in turns if t["tutor_action"] in HELP_ACTIONS)
            / max(1, sum(t["tutor_action"] in HELP_ACTIONS for t in turns)), 3),
        "guard_triggered": sum(t["guard_triggered"] for t in turns),
        "mean_judge_question_quality": round(sum(quality) / len(quality), 2) if quality else None,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", type=Path, default=ROOT / "eval" / "scenarios.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    p.add_argument("--backend", help="ollama | openai | none")
    p.add_argument("--model")
    p.add_argument("--no-guard", action="store_true", help="disable the leak guard (ablation)")
    p.add_argument("--no-memory", action="store_true", help="disable the learner memory (ablation)")
    p.add_argument("--judge", action="store_true", help="score help messages with an LLM judge")
    p.add_argument("--name", help="name of this run")
    run(p.parse_args())


if __name__ == "__main__":
    main()
