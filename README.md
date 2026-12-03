# Tuteur socratique : évaluer un modèle de classification

Projet final du cours **Future of AI (PGE5)**. Groupe : Cassandra NONGO, Elvis OBOUNOU, Bally-Stone MOUDIANGO.

Le tuteur aide un étudiant de niveau Master à raisonner sur l'évaluation d'un modèle de
classification : précision et rappel, F1, taux de base et théorème de Bayes, choix d'un
seuil avec des coûts métier, classes déséquilibrées, courbe ROC. Il ne donne jamais la
réponse d'emblée : il pose une question, puis donne un indice, puis détaille une étape.

## Installation

```bash
git clone https://github.com/<compte>/socratic-tutor.git
cd socratic-tutor
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env                                   # puis choisir le modèle
```

### Choisir le modèle (gratuit)

| Option | Réglage dans `.env` | Remarque |
|---|---|---|
| **Ollama en local** (par défaut) | `TUTOR_BACKEND=ollama`, `TUTOR_MODEL=qwen2.5:7b-instruct` | Installer [Ollama](https://ollama.com), puis `ollama pull qwen2.5:7b-instruct` |
| **API gratuite** (Groq, Gemini…) | `TUTOR_BACKEND=openai`, `TUTOR_API_BASE=…`, `TUTOR_API_KEY=…` | Plus rapide, mais limité par l'offre gratuite |
| **Sans LLM** | `TUTOR_BACKEND=none` | Utilise seulement les textes écrits par l'enseignant : c'est la référence de comparaison |

## Lancer le tuteur

```bash
python -m socratic_tutor.cli --debug          # en ligne de commande, avec les décisions du tuteur
streamlit run app.py                          # interface web pour la démo
pytest                                        # tests unitaires
```

## Lancer l'évaluation

```bash
python eval/run_eval.py --backend none                # référence sans LLM
python eval/run_eval.py --backend ollama --judge      # LLM + juge LLM pour la qualité des questions
python eval/run_eval.py --backend ollama --no-guard   # ablation : sans garde anti-fuite
python eval/run_eval.py --backend ollama --no-memory  # ablation : sans mémoire de l'apprenant
```

Les résultats (CSV + résumé JSON) sont écrits dans `eval/results/`.

## Architecture

```
src/socratic_tutor/
  tutor.py      orchestrateur : une décision par message de l'apprenant
  grading.py    intention du message + correction, avec un score de confiance
  tools.py      calculatrice sûre et lecture des nombres (0,4 / 40 % / 40/100 / 10 000)
  ladder.py     échelle d'aide : question -> indice -> étape résolue
  memory.py     mémoire de l'apprenant par notion (maîtrisée, en difficulté, erreurs vues)
  guard.py      garde anti-fuite : bloque tout message qui révèle une réponse trop tôt
  retrieval.py  recherche TF-IDF dans les fiches de cours (data/reference/)
  prompts.py    tous les prompts
  llm.py        clients Ollama et API compatible OpenAI
  cli.py        interface en ligne de commande
app.py          interface Streamlit
data/           exercices (formules, erreurs typiques, aides) et fiches de référence
eval/           scénarios d'apprenants, script d'évaluation, résultats
tests/          tests unitaires (pytest)
docs/           répartition des rôles et plan du rapport
```

Les points de conception importants :

- **Le LLM ne calcule jamais.** Chaque réponse de référence est calculée à partir d'une
  formule, et chaque réponse de l'apprenant est lue et comparée par du code.
- **Chaque décision a une confiance.** En dessous du seuil (`TUTOR_CONFIDENCE_THRESHOLD`),
  le tuteur ne valide pas : il demande de préciser. Un indice généré avec une confiance
  faible est remplacé par le texte de l'enseignant.
- **La garde anti-fuite ne dépend pas du prompt.** Elle vérifie chaque message généré ;
  en cas de fuite, le LLM a droit à un nouvel essai, puis le tuteur utilise le texte de l'enseignant.
- **La réponse finale n'est jamais donnée**, même à l'étape résolue.

## Utilisation d'outils d'IA

La structure initiale du code a été générée avec Claude (Anthropic), puis relue et
modifiée par le groupe. Le détail figure à la fin du rapport, comme l'exigent les consignes.
