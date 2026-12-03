"""Command-line chat with the tutor.

    python -m socratic_tutor.cli                  # LLM backend from .env
    python -m socratic_tutor.cli --backend none   # teacher templates only
    python -m socratic_tutor.cli --exercise churn --debug
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Settings
from .memory import LearnerModel
from .tutor import ALL_DONE, Tutor, TutorTurn


def _print_turn(turn: TutorTurn, debug: bool) -> None:
    print(f"\nTuteur > {turn.message}\n")
    if debug:
        print(f"   [action={turn.action} step={turn.step_id} level={turn.level} "
              f"verdict={turn.verdict} conf={turn.confidence} source={turn.source} "
              f"guard={turn.guard_triggered} misconception={turn.misconception}]\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tuteur socratique : évaluation de modèles")
    parser.add_argument("--backend", help="ollama | openai | none (overrides .env)")
    parser.add_argument("--model", help="model name (overrides .env)")
    parser.add_argument("--exercise", help="exercise id to start with")
    parser.add_argument("--memory", type=Path, help="JSON file to load/save the learner memory")
    parser.add_argument("--debug", action="store_true", help="show the tutor's decisions")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.backend:
        settings.backend = args.backend
    if args.model:
        settings.model = args.model

    memory = None
    if args.memory and args.memory.exists():
        memory = LearnerModel.load(args.memory)

    tutor = Tutor(settings=settings, memory=memory)
    print(f"Modèle : {tutor.llm.name}. Tape « quit » pour quitter, « memoire » pour voir "
          "ce que le tuteur a retenu.")
    _print_turn(tutor.start(args.exercise), args.debug)

    try:
        while True:
            msg = input("Toi > ").strip()
            if msg.lower() in {"quit", "exit", "q"}:
                break
            if msg.lower() in {"memoire", "mémoire"}:
                print(tutor.memory.summary())
                continue
            if not msg:
                continue
            turn = tutor.respond(msg)
            _print_turn(turn, args.debug)
            if turn.action == ALL_DONE:
                break
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if args.memory:
            tutor.memory.save(args.memory)
            print(f"Mémoire enregistrée dans {args.memory}")


if __name__ == "__main__":
    main()
