# ADR 0002 : Protocole de comparaison des modèles d'embeddings (règle de décision écrite avant les résultats de qualité)

- Statut : accepté, **figé avant toute mesure de qualité**
- Date : 7 décembre 2026
- Décideur : Souleymane Soumahoro
- Étape du projet : P1.3 (comparaison des embeddings)
- Complète : ADR 0001 (choix provisoire de BGE-M3)

## 1. Contexte

L'ADR 0001 choisit BGE-M3 à titre provisoire, à partir de caractéristiques techniques. Avant de confirmer ou de changer ce choix, six modèles présélectionnés (classement MTEB français, filtres de licence, de taille et de longueur) sont comparés sur nos propres données. Ce document fixe **comment** on décidera, avant de calculer le moindre résultat de qualité, pour éviter de choisir le critère après avoir vu les chiffres.

Modèles comparés (révisions exactes épinglées dans `src/agrilens/genai/embeddings.py`) :

| Nom court | Dépôt Hugging Face | Licence déclarée |
|---|---|---|
| minilm (référence) | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | Apache 2.0 |
| bge-m3 | BAAI/bge-m3 | MIT |
| arctic-l-v2 | Snowflake/snowflake-arctic-embed-l-v2.0 | Apache 2.0 |
| qwen3-0.6b | Qwen/Qwen3-Embedding-0.6B | Apache 2.0 |
| e5-large-instruct | intfloat/multilingual-e5-large-instruct | MIT |
| gte-base | Alibaba-NLP/gte-multilingual-base | Apache 2.0 |

Les licences ont été lues sur les fiches officielles des modèles le 26 novembre 2026.

## 2. Définitions

- **Hit Rate@5 fiche** : pour une question, on prend les 5 passages les plus proches de la question. La question est réussie si au moins un de ces 5 passages appartient à une fiche attendue (champ `fiches_attendues` du jeu de validation). Résultat exprimé en **nombre de questions** (par exemple 44 sur 51). Le « recall@5 » de la cible C4 du Guide est mesuré par cet indicateur.
- **Hit Rate@5 section** : plus strict. Un des 5 passages doit appartenir à une fiche attendue **et** à une section attendue (`sections_attendues`).
- **MRR fiche** (Mean Reciprocal Rank) : pour chaque question, rang du premier passage appartenant à une fiche attendue, dans le classement complet des 84 passages. Le rang 1 vaut 1, le rang 2 vaut 0,5, le rang 4 vaut 0,25. On fait la moyenne sur les questions.
- **Désaccord** entre deux modèles : une question réussie (Hit Rate@5 fiche) par l'un et ratée par l'autre.
- **Test des signes** : sur les désaccords entre deux modèles, on teste si les victoires de l'un sont plus nombreuses que ne le permettrait le hasard (test binomial exact bilatéral, probabilité 0,5 par désaccord). Un écart est considéré comme démontré si la probabilité est **inférieure à 5 %**.

Le top 5 est formé de 5 **passages** (pas de 5 fiches différentes). En cas de score identique, l'ordre des passages dans le corpus fait foi.

## 3. Conditions figées (identiques pour tous les modèles)

- Les 84 passages du corpus (champ `texte` de chaque `Chunk`), découpés par `chunk_corpus`.
- Les **51 questions de validation avec réponse** de `validation_v2.json`. Les 15 questions hors périmètre ne servent pas à cette comparaison (le refus de répondre est traité en P1.9 et P1.10).
- Recherche par cosinus calculé en mémoire (numpy), sans base vectorielle.
- Vecteurs normalisés, calcul en `float32`, sur processeur (i5-10310U, sans GPU), taille de lot 16 pour les passages.
- Préfixes et instructions de chaque modèle appliqués par notre code (`embeddings.py`), avec la **même phrase d'instruction** pour Qwen3 et e5-instruct.
- Le jeu de test reste verrouillé jusqu'à P3.9 (il a déjà été consulté une fois par la v1).

## 4. Règle de décision

1. **Éliminatoire** : un modèle qui ne se charge pas ou ne produit pas de vecteurs valides est écarté. Les six modèles ont passé ce contrôle.
2. **Critère principal** : le Hit Rate@5 fiche, en nombre de questions sur 51.
3. **Finalistes** : on repère le meilleur modèle au critère principal. Tout autre modèle dont l'écart avec lui **n'est pas démontré** (test des signes, probabilité d'au moins 5 %) reste finaliste. Zéro désaccord signifie probabilité 1 : le modèle reste finaliste.
4. **Choix parmi les finalistes**, dans cet ordre :
   1. la **latence** d'encodage d'une question : médiane sur les 51 questions encodées une par une (lot de 1), après 3 appels de chauffe. Deux latences sont considérées comme égales si elles diffèrent de moins de 15 %, ce qui correspond à la variation observée entre deux exécutions identiques (749 ms contre 868 ms par passage pour arctic) ;
   2. le **format des poids** : safetensors est préféré à pickle, pour une raison de sécurité (un fichier pickle peut exécuter du code au chargement, safetensors ne contient que des nombres) ;
   3. la **dimension** la plus petite (stockage et vitesse de recherche) ;
   4. à défaut, la décision est tranchée et justifiée par écrit dans l'ADR de décision finale.
5. **Seuil de référence** : 0,85 de Hit Rate@5 fiche (cible C4), soit **44 questions sur 51** (86,3 %), premier nombre entier au-dessus de 85 %. Si aucun modèle ne l'atteint, ce n'est pas un échec de la méthode : le pipeline complet (BM25, fusion RRF, reranker) est prévu pour remonter ce chiffre.

## 5. Ce qui est rapporté sans être décisif

- Hit Rate@5 section et MRR fiche, pour chaque modèle.
- Les résultats **par type de question** (symptômes, conditions, prévention, confusion, plante saine, questions en anglais), car un modèle peut réussir sur un type et échouer sur un autre.
- La **stabilité** : deux exécutions consécutives doivent donner les mêmes classements. Un écart est signalé dans le rapport, il n'élimine pas le modèle.
- Le temps d'indexation des 84 passages (médiane de 3 exécutions) et les dimensions.
- Les comptes bruts et les désaccords, pour que chacun puisse refaire les calculs.

## 6. Ce qui était déjà connu avant d'écrire cette règle

Par transparence : les formats de poids et les vitesses ont été mesurés **avant** la rédaction de cette règle. Seuls les résultats de qualité (Hit Rate, MRR) ne sont pas connus. Mesures faites en P1.3 sur processeur, en `float32` :

| Modèle | Dimensions | Longueur max | Format des poids | Temps par passage (indicatif) |
|---|---|---|---|---|
| minilm | 384 | 128 tokens | safetensors | 79 ms |
| bge-m3 | 1024 | 8192 tokens | pickle (.bin) à la révision épinglée | 924 ms |
| arctic-l-v2 | 1024 | 8192 tokens | safetensors | 749 à 868 ms |
| qwen3-0.6b | 1024 | 32 768 tokens | safetensors | 1 383 ms |
| e5-large-instruct | 1024 | 512 tokens | safetensors | 865 ms |
| gte-base | 768 | 8192 tokens | safetensors | 342 ms |

MiniLM tronque 40 passages sur 84 (longueur maximale de 128 tokens). Aucun autre modèle n'en tronque : le plus long passage fait 251 tokens avec le découpeur de la famille XLM-RoBERTa (253 avec celui de Qwen3). BGE-M3 est le seul modèle distribué uniquement au format pickle à la révision épinglée : le critère de format de la règle le désavantage, et cela est connu d'avance.

## 7. Limites

- Avec 51 questions, une question vaut environ 2 points de pourcentage. L'écart-type d'une mesure autour de 85 % est d'environ 5 points (2 à 3 questions) et l'intervalle de confiance à 95 % d'environ ±10 points. Par exemple, 44 sur 51 correspond à un intervalle de 74 % à 93 %.
- Seuls de gros écarts peuvent être démontrés : au test des signes, il faut un écart net d'environ 6 à 10 questions selon le nombre de désaccords (8 victoires contre 2 : probabilité 11 % ; 10 contre 2 : 3,9 % ; 9 contre 1 : 2,1 %). Des modèles proches seront donc à égalité statistique, et départagés sur les critères pratiques ci-dessus.
- Comparer le meilleur modèle à cinq autres fait cinq tests : un modèle peut être écarté à tort avec un risque de 5 % par comparaison. Ce risque est accepté.
- Le jeu de validation contient 4 questions en anglais seulement : les conclusions sur le multilinguisme restent indicatives.
- Une bonne performance de recherche ne garantit pas une bonne réponse finale : celle-ci dépend ensuite du reranker et du modèle de langage.

## 8. Références internes

- Mode d'emploi des modèles : `src/agrilens/genai/embeddings.py` (tests : `13_tests/test_embeddings.py`).
- Mesures de P1.3 : `scripts/check_model_prompts.py`, `scripts/measure_tokens_by_model.py`, `scripts/read_model_revisions.py`, `scripts/check_model_loading.py`.
- Jeu de validation : `07_rag_genai/eval/validation_v2.json`.
- Décision à mettre à jour après le benchmark : ADR 0001 (choix de BGE-M3).
