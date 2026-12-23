# ADR 0006 : Choix du reranker (crossencoder-me5-small-mmarcoFR)

- Statut : **accepté, révisable**
- Date : 22 décembre 2026
- Décideur : Souleymane Soumahoro
- Étape du projet : P1.7 (reranker)
- Relation avec l'ADR 0005 : le reranker s'insère entre la fusion des 20 candidats (fusion par rangs RRF, Reciprocal Rank Fusion) et la coupe à 5 passages.

## 1. Contexte

La recherche hybride (P1.6) renvoie 20 candidats classés par fusion. Un reranker (cross-encoder) relit chaque couple (question, passage) **ensemble** et rend une note de pertinence. Il est plus lent qu'une recherche par vecteurs, mais plus précis pour trier un petit nombre de candidats. Il sera placé après la fusion de 20 candidats et avant la coupe à 5 passages.

Le reranker est une brique du projet : il s'agissait de choisir lequel, sur un processeur sans carte graphique dédiée.

## 2. Candidats examinés

Critères : licence libre, poids au format `safetensors`, chargement sans code distant (`trust_remote_code`), français, taille raisonnable sur processeur.

| Modèle | Licence | Taille | Remarque |
|---|---|---|---|
| `BAAI/bge-reranker-v2-m3` | Apache 2.0 | 568 millions de paramètres, environ 2,3 Go | Référence connue, mais environ deux fois plus lourd que gte |
| `Alibaba-NLP/gte-multilingual-reranker-base` | Apache 2.0 | 306 millions, environ 612 Mo | Plus de 70 langues, même famille que notre modèle d'embedding |
| `Qwen/Qwen3-Reranker-0.6B` | Apache 2.0 | 596 millions | Le modèle d'embedding Qwen était le plus lent sur processeur lors de la comparaison des modèles d'embedding |
| `antoinelouis/crossencoder-me5-small-mmarcoFR` | MIT | environ 471 Mo | Entraîné sur une version française de MS MARCO (traduction automatique), léger |
| `jinaai/jina-reranker-v2-base-multilingual` | CC-BY-NC-4.0 | n/a | **Écarté** : licence non commerciale et code distant requis |

**Aucune comparaison de qualité entre ces modèles n'a été faite.** Le choix de départ repose sur des critères vérifiables (taille, licence, chargement sans code distant, langues, cohérence avec le modèle d'embedding), non sur des performances mesurées.

## 3. Règle écrite avant la mesure

Écrite dans l'en-tête de `scripts/measure_reranker_latency.py` (commit `737a2da`) avant toute mesure :

- Modèle de départ : `gte-multilingual-reranker-base`.
- Mesure : 20 paires (question, passage) dans un seul lot, 5 questions de validation, 3 répétitions, après un passage d'échauffement non chronométré. Les passages sont pris à intervalle régulier dans le corpus.
- Règle : si la médiane des 15 mesures dépasse **2,0 secondes** pour 20 paires, le modèle de repli `crossencoder-me5-small-mmarcoFR` est retenu à sa place. Aucune autre condition de décision.
- Cette mesure ne dit rien de la qualité du reranking.

## 4. Résultats mesurés

Machine personnelle, processeur seul, 4 fils de calcul, torch 2.15.0, transformers 5.24.1, paires de 155 jetons en moyenne (254 au maximum).

| Modèle | 1 paire | 20 paires, médiane | Minimum | Maximum |
|---|---|---|---|---|
| `gte-multilingual-reranker-base` | 2,19 s | **130,31 s** | 121,59 s | 166,92 s |
| `crossencoder-me5-small-mmarcoFR`, 1er lancement | 0,17 s | **2,12 s** | 1,62 s | 2,45 s |
| `crossencoder-me5-small-mmarcoFR`, 2e lancement | 0,10 s | **2,57 s** | 2,13 s | 5,67 s |

Le modèle de repli a été mesuré deux fois : les deux médianes sont indiquées.

Révisions chargées : gte `9ba3cad4568fc0c9299265c963d1eb11df23840d`, me5 `fe5d6caa07d24d6218e28bc73ee4e1e6e39b0727`. Les deux se chargent sans code distant, avec des poids `safetensors` et sans fichier pickle.

## 5. Décision sur le modèle (mesure du temps)

Le premier modèle dépasse le seuil de 65 fois. **Par la règle, `crossencoder-me5-small-mmarcoFR` est retenu**, avec la révision `fe5d6caa07d24d6218e28bc73ee4e1e6e39b0727` figée.

Le seuil de 2 secondes servait à juger le premier modèle : aucune règle ne prévoyait de suite après le repli. Le repli dépasse légèrement ce seuil (2,12 s et 2,57 s). **Cet écart est relevé ici, sans réécrire la règle après coup.**

## 6. Ce que cette décision n'est pas

- Elle ne dit pas que `gte-multilingual-reranker-base` est un mauvais modèle : elle dit qu'il est trop lent **avec cette configuration, sur cette machine**.
- Elle ne dit rien, à elle seule, de la qualité du reranker retenu. Il a été entraîné sur des questions générales traduites, pas sur des fiches agricoles. Sa qualité sur notre corpus a fait l'objet d'une mesure à part, avec une règle écrite avant la mesure (section 9).
- Elle ne repose pas sur des chiffres publiés par des tiers : les temps ci-dessus sont les nôtres.

## 7. Cause de la lenteur de gte : non établie

Le modèle gte pèse 612 Mo pour 306 millions de paramètres, soit environ 2 octets par paramètre (stockage en 16 bits). Le modèle retenu pèse 471 Mo, ce qui correspond à un stockage en 32 bits si l'on suppose environ 118 millions de paramètres (déduction, non lue sur sa fiche). Sur un processeur dépourvu d'instructions adaptées au calcul en 16 bits, un tel chargement peut être très lent. **C'est une hypothèse, non testée.** Un modèle d'embedding de la même famille traitait une recherche complète (encodage de la question compris) en environ 110 ms lors de P1.6, ce qui indique que la machine n'est pas en cause en général.

## 8. Risques et parades

| Risque | Parade |
|---|---|
| Qualité du reranker retenu sur le corpus | Mesurée (section 9) : gain non démontré, contrat de non-régression tenu. À réévaluer sur des questions plus difficiles |
| Temps de réponse : environ 3,3 secondes par question dans la chaîne (médiane, maximum 6,5 s) | Réduire le nombre de candidats reclassés (par exemple 10) si une mesure le justifie, avec sa propre règle |
| Version du modèle qui change | Révision figée dans la configuration |

## 9. Mesure de qualité (P1.7, suite)

Règle écrite avant la mesure dans l'en-tête de `scripts/measure_rerank.py` (commit `aec24ec`). Mêmes questions et mêmes 20 candidats avant et après reranking : 51 questions de validation et 42 questions à termes exacts, soit 93 questions. Le jeu de test n'est pas touché. Le contrôle de départ (la recherche hybride seule redonne les chiffres de P1.6 et P1.6 bis) est passé.

| Jeu | Mesure | Hybride seule | Avec reranker |
|---|---|---|---|
| Validation (51) | bonne fiche dans les 5 | 51 | 50 |
| | bonne fiche en première position (Hit@1) | 45 | 44 |
| | rang réciproque moyen (MRR) | 0,938 | 0,906 |
| | bonne section dans les 5 | 50 | 50 |
| Termes exacts (42) | bonne fiche dans les 5 | 42 | 42 |
| | bonne fiche en première position (Hit@1) | 40 | 41 |
| | rang réciproque moyen (MRR) | 0,976 | 0,988 |

- **Rang de la bonne fiche sur les 93 questions** : 5 montent, 7 descendent, 81 ne changent pas. Test des signes exact bilatéral : p-value = 0,774, écart non prouvé.
- **Jeu non saturé** : 8 questions pouvaient encore monter (minimum fixé à 6).
- **Contrat de non-régression tenu** : validation, une fiche perdue (maximum toléré 1) et −0,032 de rang réciproque moyen (maximum 0,05) ; termes exacts, aucune perte.
- **Verdict de la règle : gain non démontré.**
- **Temps** : médiane de 3 337 ms et maximum de 6 476 ms pour 20 couples, sur les 93 questions réunies. C'est plus que la mesure de temps isolée (2,1 à 2,6 s) ; dans la chaîne, les passages sont traités par lots de 8, contre un lot de 20 dans la mesure isolée. Cette explication n'est pas vérifiée.
- **Lecture** : les deux jeux sont déjà presque saturés avant le reranking (rang réciproque moyen de 0,938 et 0,976). La mesure est non concluante dans les deux sens. Une question gagnée sur le jeu à termes exacts n'est pas un gain.

Résultats : `07_rag_genai/eval/rerank_p1_7.json`, et expérience MLflow `p1-7-reranker`.

## 10. Décision : reranker conservé et activé, gain non démontré

- Le reranker est une brique de l'architecture cible, décidée avant la mesure.
- Le contrat de non-régression est tenu, et la mesure est non concluante dans les deux sens : le jeu est trop facile et trop petit pour départager.
- Le coût est d'environ 3,3 secondes par question sur processeur.
- Il est donc conservé dans la chaîne, activé, avec la mention « gain non démontré ». À l'intégration, un réglage permettra de le désactiver.

## 11. Conditions de retrait et de révision

- Une mesure sur des questions plus difficiles (confusions entre maladies proches), avec une règle écrite avant la mesure, montre une dégradation : contrat rompu, ou écart défavorable démontré par le test des signes.
- Le temps de réponse devient inacceptable pour l'assistant (seuil à fixer à l'intégration).
- Un test de chargement de gte en 32 bits donne un temps compatible avec le seuil : le choix du modèle est alors à réévaluer.
- Un modèle plus rapide et mieux adapté au français devient disponible avec une licence libre.

## 12. Références

- ADR 0005 (recherche par mots et fusion).
- Scripts de mesure : `scripts/measure_reranker_latency.py` (temps) et `scripts/measure_rerank.py` (qualité).
- Résultats : `07_rag_genai/eval/reranker_latency_p1_7_gte-multilingual-reranker-base.json`, `07_rag_genai/eval/reranker_latency_p1_7_crossencoder-me5-small-mmarcoFR.json` et `07_rag_genai/eval/rerank_p1_7.json`.
- Fiche du modèle retenu : https://huggingface.co/antoinelouis/crossencoder-me5-small-mmarcoFR
- Fiche du modèle écarté : https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base
