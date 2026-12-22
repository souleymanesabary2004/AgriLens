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

## 5. Décision

Le premier modèle dépasse le seuil de 65 fois. **Par la règle, `crossencoder-me5-small-mmarcoFR` est retenu**, avec la révision `fe5d6caa07d24d6218e28bc73ee4e1e6e39b0727` figée.

Le seuil de 2 secondes servait à juger le premier modèle : aucune règle ne prévoyait de suite après le repli. Le repli dépasse légèrement ce seuil (2,12 s et 2,57 s). **Cet écart est relevé ici, sans réécrire la règle après coup.**

## 6. Ce que cette décision n'est pas

- Elle ne dit pas que `gte-multilingual-reranker-base` est un mauvais modèle : elle dit qu'il est trop lent **avec cette configuration, sur cette machine**.
- Elle ne dit rien de la qualité du reranker retenu. Il a été entraîné sur des questions générales traduites, pas sur des fiches agricoles. Sa qualité sur notre corpus **doit être mesurée** avant son intégration définitive : mesure à part, avec une règle écrite avant la mesure.
- Elle ne repose pas sur des chiffres publiés par des tiers : les temps ci-dessus sont les nôtres.

## 7. Cause de la lenteur de gte : non établie

Le modèle gte pèse 612 Mo pour 306 millions de paramètres, soit environ 2 octets par paramètre (stockage en 16 bits). Le modèle retenu pèse 471 Mo, ce qui correspond à un stockage en 32 bits si l'on suppose environ 118 millions de paramètres (déduction, non lue sur sa fiche). Sur un processeur dépourvu d'instructions adaptées au calcul en 16 bits, un tel chargement peut être très lent. **C'est une hypothèse, non testée.** Un modèle d'embedding de la même famille traitait une recherche complète (encodage de la question compris) en environ 110 ms lors de P1.6, ce qui indique que la machine n'est pas en cause en général.

## 8. Risques et parades

| Risque | Parade |
|---|---|
| Qualité du reranker retenu inconnue sur le corpus | **Mesure obligatoire, étape suivante (P1.7, suite)** : rang de la bonne fiche avant et après reranking : rang moyen inverse (MRR, Mean Reciprocal Rank) et part des questions dont la bonne fiche est en première position (Hit@1), règle écrite avant la mesure |
| Temps de réponse de 2 à 2,6 secondes pour 20 candidats | Réduire le nombre de candidats reranké (par exemple 10) si une mesure le justifie |
| Version du modèle qui change | Révision figée dans la configuration |

## 9. Conditions de révision

- Un test de chargement de gte en 32 bits montre un temps compatible avec le seuil.
- La mesure de qualité montre que le reranker retenu dégrade le classement ou n'apporte rien sur le rang de la bonne fiche.
- Un modèle plus rapide et mieux adapté au français devient disponible avec une licence libre.

## 10. Références

- ADR 0005 (recherche par mots et fusion).
- Script de mesure : `scripts/measure_reranker_latency.py`.
- Résultats : `07_rag_genai/eval/reranker_latency_p1_7_gte-multilingual-reranker-base.json` et `07_rag_genai/eval/reranker_latency_p1_7_crossencoder-me5-small-mmarcoFR.json`.
- Fiche du modèle retenu : https://huggingface.co/antoinelouis/crossencoder-me5-small-mmarcoFR
- Fiche du modèle écarté : https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base
