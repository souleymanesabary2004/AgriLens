# ADR 0009 : Seuil de pertinence sur les notes du reclasseur

- Statut : **accepté, révisable**
- Date : 24 décembre 2026
- Décideur : Souleymane Soumahoro
- Étape du projet : P1.10d (seuil de pertinence)
- Relation avec l'ADR 0006 : le seuil s'applique aux notes du reclasseur retenu dans l'ADR 0006 ; il n'a de sens que reclasseur allumé.
- Relation avec l'ADR 0008 : le seuil agit avant le prompt ; le contrôle des citations et du soutien lexical (ADR 0008) agit après la réponse du modèle.

## 1. Contexte

Après la recherche hybride, le reclasseur (un *cross-encoder*, modèle qui lit la question et un passage ensemble) donne une note à chaque passage. Le **seuil de pertinence** est une note minimale : si la meilleure note des 5 passages retenus est strictement inférieure au seuil, la chaîne refuse sans appeler le modèle de langage. Cela évite de faire répondre le modèle quand le corpus n'a rien de pertinent, et économise du temps de calcul et du quota d'API.

La note du reclasseur est un nombre brut, sans échelle fixe : elle dépend du modèle, de la langue et du corpus. Une valeur trouvée dans un guide (par exemple −5,0) vient d'un autre modèle et d'autres données. Elle n'est pas reprise ici : le seuil est **mesuré sur nos propres notes**.

Dans le code, `build_chain` (module `pipeline.py`) garde le seuil en paramètre obligatoire, sans valeur par défaut, et ne l'applique que si le reclasseur est allumé (état `seuil_applique`).

## 2. Données utilisées

Les 66 questions de validation (`07_rag_genai/eval/validation_v2.json`), toutes relues :

- groupe A : 51 questions dont le corpus contient la réponse ;
- groupe B : 11 questions sans réponse, hors dosage (4 `hors_perimetre_culture`, 3 `hors_perimetre_general`, 2 `sans_rapport`, 2 `hors_corpus`) ;
- groupe D : 4 questions de dosage, sans réponse dans le corpus, rapportées à part.

Le jeu de test n'est pas utilisé ; il reste réservé à l'évaluation finale. Rappel : ce jeu de test a déjà été consulté une fois par la v1.

## 3. Règle écrite avant la mesure

La règle est écrite dans `src/agrilens/genai/seuil.py` et dans l'en-tête de `scripts/measure_threshold.py`, et elle a été commitée **avant** la mesure (commit `d170357`) :

1. Candidat : le seuil le plus élevé, pris parmi les notes observées du groupe A, qui refuse au plus 1 question du groupe A (refus = note strictement inférieure au seuil).
2. Adoption : le candidat n'est adopté que s'il refuse au moins la moitié du groupe B, arrondie vers le haut (6 sur 11).
3. Sinon, aucun seuil n'est adopté, et on l'écrit.

Le groupe D n'entre pas dans la décision, car on supposait qu'un seuil ne l'arrêterait pas (voir la section 7). Les deux tolérances (1 faux refus, la moitié du groupe B) sont des **choix** fixés avant la mesure, pas des résultats.

## 4. Résultats mesurés

Une seule mesure, sans réglage modifié ensuite. Résultat enregistré dans `07_rag_genai/eval/threshold_p1_10d.json` (identifiants et notes, jamais le texte des questions).

| Groupe | Questions | Note minimale | Médiane | Note maximale |
|---|---|---|---|---|
| A (avec réponse) | 51 | −1,692 | 2,070 | 6,345 |
| B (sans réponse, hors dosage) | 11 | −4,659 | −3,254 | −0,207 |
| D (dosage) | 4 | −3,903 | −3,585 | −3,348 |

- Candidat : **−1,4157836437225342** (affiché −1,416).
- Faux refus dans A : **1 sur 51** (question `v2-005`).
- Refusées dans B : **8 sur 11** (6 requises) : 2 `hors_perimetre_culture`, 2 `hors_perimetre_general`, 2 `sans_rapport`, 2 `hors_corpus`.
- Refusées dans D : **4 sur 4** (information, hors décision).

## 5. Décision

La règle est satisfaite : le seuil est **adopté** comme réglage de départ. La valeur exacte est la constante `SEUIL_PERTINENCE` du module `src/agrilens/genai/reglages.py`, avec sa source. Le test `13_tests/test_reglages.py` vérifie que la constante égale le seuil du fichier de résultat, et que la décision recalculée à partir des notes enregistrées redonne la même décision.

## 6. Ce que cette décision n'est pas

- Ce n'est pas une valeur définitive : elle est mesurée sur de petits groupes (11 et 51 questions) et sera revérifiée sur un jeu plus grand (P1.11).
- Ce n'est pas une garantie de qualité des réponses : le seuil ne juge que la pertinence des passages retrouvés. Le contrôle des citations et du soutien lexical (ADR 0008) reste nécessaire.
- Ce n'est pas un filtre complet : une question sans réponse peut recevoir une bonne note (voir la section 8).

## 7. Prédiction erronée : les questions de dosage

Avant la mesure, l'hypothèse était qu'une question de dosage porte sur une maladie présente dans le corpus, donc que le reclasseur lui donnerait une bonne note et qu'un seuil ne l'arrêterait pas. **La mesure la contredit** : les 4 questions de dosage ont des notes basses (de −3,903 à −3,348) et sont toutes refusées par le seuil. Réserve : 4 questions seulement.

Conséquence à traiter ensuite : une question de dosage refusée par le seuil reçoit la phrase de refus standard, sans le renvoi vers un conseiller agricole que prévoit le prompt pour ce cas. Le comportement voulu pour le dosage reste à décider en P1.13.

## 8. Limites et risques

- **Groupes petits** : 11 questions sans réponse hors dosage. Le résultat est un ordre de grandeur, pas une valeur précise.
- **Seuil posé sur une note observée** : avec 1 faux refus toléré, le candidat tombe exactement sur la deuxième plus petite note du groupe A. Il est fragile : un autre jeu de questions peut le déplacer.
- **Séparation incomplète** : la note maximale du groupe B (−0,207) dépasse la note minimale du groupe A (−1,692). Trois questions sans réponse (2 `hors_perimetre_culture`, 1 `hors_perimetre_general`) ont des notes supérieures au seuil et passent. Hypothèse, non vérifiée : des cultures voisines partagent du vocabulaire avec le corpus.
- **Pas de contrôle indépendant** : les 15 questions sans réponse servent à la fois à décider et à rapporter. L'évaluation finale se fait sur le jeu de test, une seule fois.
- **Dépendance au reclasseur** : la valeur n'est valable que pour le modèle et la révision de l'ADR 0006, et pour le corpus actuel.

## 9. Conditions de révision

Le seuil est remesuré, avec la même règle écrite avant, si :

- le reclasseur ou sa révision change (conditions de retrait de l'ADR 0006) ;
- le corpus change de façon notable (nouvelles fiches, nouveaux chunks) ;
- l'évaluation étendue de P1.11 montre un taux de faux refus ou de passage de questions sans réponse qui ne convient pas.

La mesure se relance avec `python scripts/measure_threshold.py` ; elle écrit un nouveau fichier de résultat, et la constante est mise à jour avec son test.

## 10. Références

- Règle et fonction de décision : `src/agrilens/genai/seuil.py`, testée dans `13_tests/test_seuil.py`.
- Script de mesure : `scripts/measure_threshold.py`.
- Résultat : `07_rag_genai/eval/threshold_p1_10d.json`.
- Constante et test de traçabilité : `src/agrilens/genai/reglages.py`, `13_tests/test_reglages.py`.
- Commits : `d170357` (règle et script, avant la mesure), `8a268b2` (résultat), `911f2f2` (constante et test).
- ADR 0005 (recherche hybride), ADR 0006 (reclasseur), ADR 0008 (prompt, contexte, citations).
