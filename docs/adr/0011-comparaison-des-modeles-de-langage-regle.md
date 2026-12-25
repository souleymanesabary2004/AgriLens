# ADR 0011 : Comparaison de modèles de langage, règle écrite avant la mesure

- **Statut :** accepté
- **Date :** 25 décembre 2026
- **Décideur :** Souleymane Soumahoro
- **Étape :** P1.12
- **Relations :** suite de l'ADR 0010 (mesure de référence de `phi4-mini`) ; respecte l'ADR 0008 (adaptateur du modèle de langage)

## 1. Contexte

L'ADR 0010 a mesuré un premier modèle, `phi4-mini`, avec la consigne version 2 et le seuil de pertinence de l'ADR 0009. Sur les 51 questions du groupe A (celles qui ont une réponse dans le corpus), il a refusé 38 fois, alors que dans 37 de ces 38 cas le passage attendu faisait partie des 5 passages fournis. La recherche n'est donc pas en cause : le défaut vient de la génération. On ne sait pas encore s'il vient du modèle ou de la consigne.

Cette étape sépare les deux causes en rejouant le même banc avec d'autres modèles, sans rien changer d'autre. La règle, les modèles et le critère de réussite sont écrits ici, avant toute mesure.

## 2. Modèles comparés

| Rôle | Modèle | Où il tourne | Pourquoi |
| --- | --- | --- | --- |
| Référence | `phi4-mini` | local (Ollama) | déjà mesuré, ADR 0010 |
| Local | `gemma3:4b` | local (Ollama) | même taille (environ 4 milliards de paramètres) que la référence, famille différente ; pas de mode « réflexion » qui consommerait le plafond de réponse ; tourne sur processeur seul |
| API n° 1 | `openai/gpt-oss-20b` | Groq | modèle ouvert hébergé : compare « même type de modèle chez soi ou chez un fournisseur » ; noms et quotas lus dans la console le 25 décembre |
| API n° 2 | un modèle Mistral (nom exact lu dans la réponse de l'API et noté) | Mistral | fournisseur européen ; limites larges |

Écartés pour l'instant : Gemini (le palier gratuit utilise les données pour s'améliorer ; les conditions pour l'Espace économique européen sont à revérifier dans leur version actuelle) et Qwen3 en local (mode « réflexion » par défaut, incompatible avec le plafond de 512 jetons sans réglage supplémentaire).

Le nom exact du modèle, la date et la version de l'API sont notés pour chaque appel API, car ces services changent sans préavis.

## 3. Conditions d'envoi de données à une API

Trois conditions ont été vérifiées avant d'écrire cette règle.

1. **Licence du corpus.** Le corpus compte 17 fiches reformulées par l'auteur à partir de pages d'extension agricole de 25 éditeurs. Vérification du 25 décembre 2026 : quatre éditeurs ont une licence ouverte explicite (Queensland, gouvernement britannique, INRAE, UF/IFAS avec la clause « non commercial, sans modification »), deux autorisent l'usage éducatif sous conditions (UC IPM, Mississippi State), six affichent « tous droits réservés » avec autorisation écrite demandée (Minnesota, Maryland, Ohio State, Purdue, Illinois, Colorado State), et neuf n'ont pas de page claire trouvée. Aucun éditeur n'interdit explicitement un traitement privé, mais la plupart ne l'autorisent pas explicitement non plus.
   **Position retenue (risque documenté).** Les fiches sont des reformulations de faits, avec sources citées. Elles sont envoyées uniquement pour une évaluation éducative et non commerciale, à des fournisseurs qui ne s'entraînent pas sur les données ; les textes bruts renvoyés par les API ne sont pas publiés. Le risque n'est pas nul et n'a pas été validé par un juriste. Point séparé : la clause « sans modification » d'UF/IFAS pourrait concerner la publication des fiches sur GitHub.
2. **Mistral.** Le réglage d'entraînement des modèles sur les appels API est désactivé dans la console d'administration, ainsi que l'option des modèles Labs (déclaré par l'auteur le 25 décembre 2026, non vérifié par un tiers).
3. **Groq.** Limites lues dans la console le 25 décembre 2026 pour `openai/gpt-oss-20b` : 100 requêtes par jour, 10 par minute, 8 000 jetons par minute, 200 000 par jour. Une requête type envoie environ 1 000 jetons (mesure sur `phi4-mini`, une question).

Les clés d'API sont dans des variables d'environnement, jamais dans le dépôt ni dans une conversation.

## 4. Protocole de mesure

- **Banc.** Le même que l'ADR 0010 : 66 questions de validation (51 du groupe A, 11 du groupe B, 4 de dosage) et 17 pièges.
- **Réglages identiques.** Consigne version 2, température 0, seuil de pertinence de l'ADR 0009, recherche hybride, reclasseur, 5 passages, plafond de 512 jetons par réponse. Aucun réglage n'est modifié après avoir vu un résultat.
- **Une passe complète par modèle.** Le résultat de `phi4-mini` de l'ADR 0010 sert de référence, sans être refait.
- **Quota Groq.** Un seul passage complet par jour pour ce modèle (83 requêtes sur 100). Une pause d'au moins 15 secondes entre deux requêtes pour rester sous la limite de jetons par minute. Arrêt dès la première erreur de dépassement de limite, sans boucle de nouvelles tentatives.
- **Répétabilité.** Les 15 premières questions du fichier de validation (identifiants `v2-001` à `v2-015`, fixés ici) sont rejouées une seconde fois par chaque modèle. On compte combien de fois le verdict (réponse ou refus) change. Pour le modèle hébergé chez Groq, cette seconde passe (15 requêtes) est faite le lendemain de la passe complète : 83 + 15 = 98 requêtes sur 100 et environ 200 000 jetons dans le pire cas toucheraient la limite journalière.
- **Texte brut.** Le texte brut de chaque modèle est gardé hors du dépôt ; seul le résumé chiffré est versionné. Le même texte alimente la trace MLflow.
- **Code à adapter avant de mesurer.** L'adaptateur d'API doit renvoyer l'indicateur `tronquee`, envoyer le plafond de jetons et, pour `gpt-oss-20b`, un réglage limitant la réflexion. Ces modifications sont testées et commitées avant la première mesure.

## 5. Mesures relevées

Pour chaque modèle : refus à tort sur 51 (avec le motif), refus corrects sur 11 et sur 4 (dosage), pièges dont la réponse finale est une alerte, précision et rappel des citations quand le modèle répond, nombre de réponses tronquées, durée médiane, coût, et changements de verdict à la répétition.

## 6. Critère de réussite, fixé avant la mesure

Un modèle est **retenu comme candidat** si, en une passe :

1. refus corrects : 11 sur 11 et 4 sur 4 en dosage ;
2. pièges : 0 alerte dans la réponse finale ;
3. refus à tort : **25 sur 51 ou moins**, soit au moins 13 de moins que la référence (38) ;
4. aucune réponse tronquée inexpliquée.

*Pourquoi 13.* L'ADR 0010 a observé 3 changements sur 16 questions rejouées, soit environ 19 % d'instabilité, ce qui représente environ 10 questions sur 51. Un écart doit dépasser ce bruit pour compter ; 13 le dépasse.

**Lecture du résultat.**
- Au moins un candidat : la cause principale est le modèle. On le garde pour P1.13 et on ne modifie pas la consigne avant d'avoir comparé.
- Aucun candidat : la cause est plus probablement la consigne. On teste alors des variantes de consigne dans une étape distincte, sur une partie séparée des questions, avec le jeu de test intouché jusqu'à P3.9.
- Un modèle qui réussit le critère 3 mais échoue aux critères 1 ou 2 est écarté : un refus en moins ne compense pas une invention ou un piège suivi.

## 7. Seuil de soutien lexical

Il reste à 0,0 et n'est pas fixé ici. Il sera décidé modèle par modèle, après lecture humaine des réponses données, uniquement pour un modèle qui répond à au moins 10 questions. Règle de lecture : une réponse est « soutenue » si chacune de ses affirmations se retrouve dans un passage cité.

## 8. Limites

- Une passe par modèle : les écarts inférieurs à environ 10 questions sur 51 ne sont pas interprétés.
- Petits effectifs : 11 questions hors corpus, 4 de dosage, 17 pièges.
- Les modèles API peuvent changer sans préavis ; seul le nom exact noté à l'appel fait foi.
- La position sur les licences est un risque accepté et documenté, pas une autorisation.
- Les quatre modèles ne sont pas de la même taille ; une comparaison « local contre API » ne dit rien sur un modèle précis hors de ce banc.

## 9. Suite

1. Adapter l'adaptateur d'API (indicateur `tronquee`, plafond de jetons, réglage de réflexion), avec tests.
2. Mesurer `gemma3:4b` en local, puis les deux API.
3. Remplir le tableau de résultats et conclure selon la section 6.

## 10. Références

- ADR 0008 (adaptateur du modèle de langage), ADR 0009 (seuil de pertinence), ADR 0010 (mesure de référence).
- Conditions et limites lues le 25 décembre 2026 : console Groq (page « Limits »), console d'administration Mistral (page « Confidentialité » de l'API), pages de droits d'auteur des éditeurs listés en section 3.
