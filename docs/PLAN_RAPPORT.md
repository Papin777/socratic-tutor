# Plan du rapport (10 à 12 pages, hors annexes)

Ce plan reprend les exigences des consignes. Le contenu, l'analyse et les résultats
doivent être les vôtres : les consignes précisent que tout ce que vous ne savez pas
expliquer à la soutenance comptera contre vous.

## 1. Introduction (≈ 1 page)
- Le sujet choisi, et pourquoi c'est un bon sujet pour un tuteur socratique (réponses vérifiables).
- Pourquoi un LLM a du mal à être socratique.

## 2. Partie 1 : conception et construction du tuteur (≈ 3 pages)
- L'échelle d'aide (question → indice → étape résolue) et ses règles.
- La mémoire de l'apprenant : ce qu'elle retient, et comment elle choisit la question suivante.
- La vérification : calculatrice, retrieval, garde anti-fuite.
- La confiance : comment elle est estimée et ce que fait le tuteur quand il n'est pas sûr.
- Prompting, retrieval ou fine-tuning : votre choix et vos raisons.
- Le modèle choisi : coût, vitesse, énergie.

## 3. Partie 2 : évaluation (≈ 3 à 4 pages)
- Le jeu de scénarios : catégories, comment les étiquettes ont été écrites.
- Méthode : métriques automatiques, juge LLM, notation manuelle.
- Résultats : exactitude, réponses données trop tôt, qualité des questions, nombre de tours.
- **Mauvais guidage, chiffré à part** : réponses fausses validées, indices dans la mauvaise direction, affirmations fausses.
- Calibration : quand le tuteur est sûr, a-t-il plus souvent raison ?
- Ablations : sans LLM, sans garde, sans mémoire.
- **Où le tuteur échoue, et pourquoi.**
- Limites : le jeu de tests mesure-t-il le tuteur ou vos propres prompts ?

## 4. Partie 3 : risques (NIST AI RMF) (≈ 2 pages)
Pour chacun des 7 critères : s'applique-t-il ? quelles preuves ? que changer avant un usage réel ?
Valide et fiable · Sûr · Sécurisé et résilient · Responsable et transparent ·
Explicable et interprétable · Respectueux de la vie privée · Équitable.

## 5. Conclusion (≈ 0,5 page)

## Note sur les outils d'IA utilisés (obligatoire)

## Annexes
- Exemples de dialogues, tableau complet des scores, contributions individuelles (une demi-page chacune, rédigée seul).
