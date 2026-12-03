# Répartition des rôles et travail restant

Chaque membre possède un rôle : il le pilote et écrit la section correspondante du
rapport. À la soutenance, chacun sera interrogé sur une partie **qu'il ne possède pas** :
tout le monde doit comprendre l'ensemble du code.

| Rôle | Responsable | Fichiers principaux |
|---|---|---|
| Conception pédagogique | _à choisir_ | `data/exercises.json`, `ladder.py`, `memory.py`, `prompts.py` |
| Construction technique | _à choisir_ | `llm.py`, `tutor.py`, `grading.py`, `retrieval.py`, `guard.py`, `app.py` |
| Évaluation et risques | _à choisir_ | `eval/scenarios.jsonl`, `eval/run_eval.py`, section NIST du rapport |

## Ce qui reste à faire

### Conception pédagogique
- [ ] Relire chaque exercice, chaque indice et chaque erreur typique, et les corriger si besoin.
- [ ] Ajouter 2 ou 3 exercices (exemple : F-bêta, courbe précision-rappel, calibration).
- [ ] Choisir et justifier le seuil de confiance (0,6 par défaut).
- [ ] Justifier le choix prompting + retrieval + outils plutôt que le fine-tuning.

### Construction technique
- [ ] Installer Ollama, tester 2 modèles (exemple : `qwen2.5:7b-instruct` et `llama3.1:8b`), choisir et justifier.
- [ ] Mesurer le temps de réponse moyen et estimer le coût et l'énergie.
- [ ] Préparer la démo Streamlit (scénario de démo de 5 minutes).
- [ ] Optionnel : mémoire entre sessions (`--memory`), à tester sur le jeu de scénarios si vous le gardez.

### Évaluation et risques
- [ ] Compléter `eval/scenarios.jsonl` jusqu'à **au moins 30 scénarios** (15 exemples fournis).
- [ ] Lancer les configurations : `none`, LLM, LLM `--no-guard`, LLM `--no-memory`, avec `--judge`.
- [ ] Remplir à la main les colonnes `manual_*` du fichier `*_scenarios.csv` en lisant les dialogues.
- [ ] Comparer le juge LLM et vos notes manuelles (le juge est-il fiable ?).
- [ ] Rédiger l'analyse NIST (7 critères).

## Méthode de travail Git

L'historique des commits doit montrer qui a fait quoi :

```bash
git checkout -b eval/scenarios-30       # une branche par tâche
git add eval/scenarios.jsonl
git commit -m "Ajoute 15 scénarios d'erreurs sur les coûts"
git push -u origin eval/scenarios-30    # puis ouvrir une Pull Request sur GitHub
```

Chacun commite avec son propre compte GitHub (`git config user.name` / `user.email`).
Une autre personne relit la Pull Request avant de la fusionner.
