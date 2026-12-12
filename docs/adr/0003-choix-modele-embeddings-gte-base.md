# ADR 0003 : Choix du modèle d'embeddings (gte-base)

- **Statut** : accepté, révisable (voir « Conditions de révision »). Le choix est retenu pour la suite de P1 et ne sera révisé que si l'une de ces conditions objectives est remplie.
- **Date** : 2026-12-12 (après les mesures)
- **Remplace** : l'ADR 0001 (choix provisoire de BGE-M3)
- **Complète** : l'ADR 0002, qui n'est pas modifié

## Contexte

L'ADR 0001 avait retenu BGE-M3 à titre provisoire, d'après des classements généraux (MTEB). L'ADR 0002 (commit `fca4e8d`) a fixé, **avant toute mesure**, le protocole de comparaison de six modèles sur nos données : 84 passages, 51 questions de validation avec réponse, top 5, calcul en `float32` sur CPU, règle de décision en cinq points.

Les six modèles ont été mesurés deux fois chacun, avec `scripts/run_embedding_benchmark.py` (commit `1915d0a`), et suivis dans MLflow (expérience `p1-embedding-benchmark`). Les résultats bruts sont dans `07_rag_genai/eval/embedding_benchmark/` et l'analyse dans `RESULTATS.md` de ce dossier (script `scripts/analyze_embedding_benchmark.py`).

## Résultats

| Modèle | Fiche | Section | MRR | Latence (essai 1 / 2) | Indexation | Dimensions | Fenêtre | Poids |
|---|---|---|---|---|---|---|---|---|
| gte-base | 51/51 | 51/51 | 0,912 | 117 / 113 ms | 34 s | 768 | 8192 | safetensors |
| arctic-l-v2 | 51/51 | 51/51 | 0,901 | 326 / 411 ms | 83 s | 1024 | 8192 | safetensors |
| e5-large-instruct | 50/51 | 49/51 | 0,939 | 526 / 556 ms | 83 s | 1024 | 512 | safetensors |
| qwen3-0.6b | 49/51 | 49/51 | 0,871 | 825 / 657 ms | 150 s | 1024 | 32768 | safetensors |
| bge-m3 | 48/51 | 48/51 | 0,878 | 315 / 285 ms | 87 s | 1024 | 8192 | pickle (.bin) |
| MiniLM | 46/51 | 43/51 | 0,770 | 51 / 41 ms | 7 s | 384 | 128 | safetensors |

**Stabilité.** Les réussites, le MRR et les 5 passages de chacune des 51 questions sont identiques entre les deux essais pour les six modèles. Seule la vitesse varie (de +26 % à −20 % pour la latence médiane).

## Application littérale de la règle de l'ADR 0002

1. **Éliminatoire** : aucun modèle écarté (tous se chargent et produisent des vecteurs valides).
2. **Critère principal** : meilleur score 51/51 (gte-base et arctic-l-v2 à égalité).
3. **Finalistes** : aucun écart n'est démontré par le test des signes bilatéral (seuil 5 %). Le plus fort écart est celui de MiniLM : 5 contre 0, p = 0,0625. Les **six modèles sont finalistes** (identique dans les deux essais).
4. **Choix parmi les finalistes** : la latence médiane est le premier critère. Appliquée à la lettre, la règle désigne **MiniLM**.

## Constat

Le jeu de 51 questions est saturé : cinq modèles sur six dépassent 94 %, et le test des signes exige au moins 6 désaccords, tous du même côté, pour démontrer un écart (5 contre 0 donne p = 0,0625, 6 contre 0 donne p = 0,031). La règle ne départage donc personne sur la qualité, et la vitesse décide. Cela conduit à un modèle dont les limites sont documentées ci-dessous. L'ADR 0002 prévoyait des modèles à égalité statistique, mais pas que ce soit le cas des six, ni que le critère pratique désigne le moins adapté.

## Décision postérieure aux mesures (non pré-enregistrée)

**MiniLM est écarté.** Cette décision est prise **après** avoir vu les résultats. Ce n'est pas un critère de l'ADR 0002, et elle ne doit pas être présentée comme tel.

Motifs :

1. **Fenêtre insuffisante.** MiniLM coupe le texte à 128 tokens, alors que nos passages font 133 tokens en moyenne et 251 au maximum : 40 passages sur 84 sont tronqués.
2. **Écart démontré sur la section.** MiniLM trouve la bonne section dans 43 cas sur 51, contre 51 pour gte-base et arctic : 8 contre 0, p ≈ 0,008. Contrôle de robustesse : avec une correction de Bonferroni pour les cinq comparaisons du meilleur modèle contre les cinq autres (on ne compare pas toutes les paires), p corrigé ≈ 0,039, toujours sous 0,05. L'ADR 0002 avait choisi de ne pas corriger les comparaisons multiples (risque accepté) : cette correction est donc une vérification supplémentaire, pas une règle. La section était « rapportée, non décisive » dans l'ADR 0002 : on s'en sert ici comme argument, pas comme critère.

**Aucune autre modification de la règle** : l'ordre des critères, le seuil de 5 % et le test des signes restent ceux de l'ADR 0002.

## Décision

Parmi les cinq finalistes restants, l'étape 4 de la règle (latence médiane) désigne **gte-base** : 113 à 117 ms, contre 285 ms ou plus pour le suivant (écart de plus d'un facteur 2, bien supérieur à la variation entre essais). Il est aussi à 51/51 sur le critère principal, en `safetensors`, avec du code natif (`trust_remote_code` à `False`), et c'est le plus petit en dimensions (768) des cinq.

- Modèle : `Alibaba-NLP/gte-multilingual-base`, révision `6dde5e2ebcac02a5459a3cf310346901fa1dc8ff`.
- Mode d'emploi : 768 dimensions, fenêtre de 8192 tokens, aucun préfixe, vecteurs normalisés, `float32` sur CPU, lots de 16 pour les passages.

## Ce qui était décidé avant, et ce qui l'a été après

| Élément | Moment | Où |
|---|---|---|
| Modèles, conditions de mesure, règle en cinq points, seuil de 5 %, test bilatéral | **Avant** les mesures | ADR 0002, commit `fca4e8d` |
| Seuil de 15 % pour deux latences « égales » | Avant | ADR 0002 |
| Mesures des six modèles, deux essais | Pendant | MLflow, fichiers JSON et CSV |
| Écarter MiniLM (troncature, section 8 contre 0) | **Après** les mesures | Cet ADR |
| Choix de gte-base par l'étape 4, appliquée sans modification | Après (application de la règle) | Cet ADR |

## Limites

- **Jeu de validation saturé** : il a servi à choisir et ne sépare pas les cinq premiers modèles. Un bon score ici ne garantit pas le même score sur des questions nouvelles.
- **Aucune supériorité prouvée** de gte-base sur arctic-l-v2, e5-large-instruct, qwen3-0.6b ou bge-m3 : les écarts sont trop petits pour être démontrés sur 51 questions.
- **Latence variable** : jusqu'à 26 % d'un essai à l'autre. Le seuil de 15 % de l'ADR 0002 s'est révélé trop serré : sur CPU, la latence dépend de la charge de la machine. Ce seuil n'a pas été déterminant pour la décision (gte-base est 2,5 fois plus rapide que le suivant).
- Le MRR le plus élevé est celui d'e5-large-instruct (0,939 contre 0,912), mais sa latence est 4,6 fois plus élevée et il rate une question que gte-base réussit. Le MRR n'est pas un critère décisif de la règle.
- BGE-M3, retenu à titre provisoire par l'ADR 0001, se classe sous gte-base, arctic et e5 sur nos données.
- Quatre questions seulement sont en anglais.
- Mesures sur CPU en `float32` : les vitesses ne se transposent pas telles quelles à un GPU.

## Conditions de révision

- Si l'évaluation du pipeline complet (BM25 avec fusion RRF, puis reranker) montre un défaut attribuable à l'embedding.
- Si le corpus change fortement (taille, langues, longueur des passages) : relancer `scripts/run_embedding_benchmark.py`.
- Le jeu de test n'est **jamais** utilisé pour choisir un modèle : il est mesuré une seule fois, à P3.9, pour rapporter la performance du système final.

## Références

- ADR 0001 (choix provisoire), ADR 0002 (protocole, commit `fca4e8d`).
- `scripts/run_embedding_benchmark.py`, `scripts/analyze_embedding_benchmark.py`, `src/agrilens/genai/benchmark.py`.
- `07_rag_genai/eval/embedding_benchmark/` (résultats bruts et `RESULTATS.md`).
