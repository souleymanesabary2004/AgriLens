# ADR 0004 : Frameworks du RAG et de l'agent (LangChain et LangGraph)

- Statut : **accepté, révisable**
- Date : 17 décembre 2026
- Décideur : Souleymane Soumahoro
- Étape du projet : avant P1.4 (base vectorielle)

## 1. Contexte

Le plan initial prévoyait d'écrire à la main les étapes P1.1 à P1.13 du RAG, puis de comparer avec LlamaIndex en P1.14. P1.1 à P1.3 ont été faites à la main (corpus, découpage, mesure de six modèles d'embedding).

Objectif de la v2 (voir la mission du Cahier de Projet) : livrer un assistant agricole fiable, c'est-à-dire un RAG qui répond avec des sources vérifiables, un agent qui sait quand escalader vers un humain, le tout évalué par des mesures, tracé et déployable en conteneurs. Pour cela, on retient des outils standard de l'industrie, et chaque composant est justifié, testé et documenté.

## 2. Décision

- **RAG, à partir de P1.4 : LangChain** (version 1.x).
- **Agent, en P2 : LangGraph** (version 1.x).
- **LlamaIndex : non retenu.** La comparaison de P1.14 est supprimée.
- Les étapes déjà faites à la main (P1.1 à P1.3) restent telles quelles. Elles servent de **référence de mesure**.

## 3. Raisons

1. **Compatibilité.** LangChain 1.0 s'appuie sur le moteur de LangGraph. Utiliser les deux évite de faire cohabiter deux écosystèmes.
2. **Flexibilité.** Les composants (embeddings, base vectorielle, recherche, modèle de langage) sont remplaçables sans réécrire le reste.
3. **Industrialisation.** Le framework fournit des composants éprouvés ; l'effort se concentre sur ce qui fait la qualité du système : l'évaluation, les garde-fous, la traçabilité et le déploiement.
4. **Proximité entreprise.** LangChain et LangGraph sont des outils que le marché demande (à recouper avec les offres visées).

## 4. Options écartées

- **Tout écrire à la main (plan initial).** Meilleure compréhension, mais plus lent. Écarté : la réécriture de composants standard n'apporte pas de valeur au système livré.
- **LlamaIndex pour le RAG.** Bien adapté au RAG, mais il aurait imposé deux frameworks (un pour le RAG, un pour l'agent).
- **LangChain seul, sans LangGraph pour l'agent.** Moins de contrôle sur l'état et les reprises de l'agent.

## 5. Risques et parades

| Risque | Parade |
|---|---|
| Le framework masque le fonctionnement | Pour chaque composant, on documente ce qu'il fait derrière l'appel (cahier de notes) |
| Réglages par défaut qui contredisent nos décisions (modèle d'embedding, découpage, distance) | On fixe explicitement : modèle gte-multilingual-base, nos 84 passages déjà découpés, distance cosinus |
| API qui change | On vérifie la documentation du jour avant chaque étape (R5) et on fige les versions dans `requirements-v2.txt` (R4) |
| Dépendances lourdes en CI | La CI garde son fichier minimal ; les imports du framework restent dans les modules concernés |

## 6. Ce que cette décision n'est pas

Ce choix a été fait **avant toute mesure** sur LangChain : il repose sur la compatibilité, la flexibilité et l'industrialisation, pas sur une comparaison chiffrée. Il ne dit pas que LangChain est meilleur que LlamaIndex ou que le code écrit à la main.

## 7. Conditions de révision

La décision est remise en cause si :
- le test de non-régression de P1.4 échoue (l'index LangChain + Chroma doit redonner les mêmes résultats que la recherche numpy de P1.3 : 51 sur 51 sur la fiche et sur la section) et que l'écart ne s'explique pas par un réglage ;
- une API utilisée change de façon incompatible pendant le projet ;
- le framework empêche de garantir un critère d'acceptation (par exemple C5 : 0 % de réponse sans citation valide).

## 8. Conséquences sur le plan

- P1.14 (LlamaIndex) est supprimée.
- La règle R1 est révisée : à la main pour P1.1 à P1.3 ; framework ensuite, avec l'obligation d'expliquer chaque composant.
- La règle R2 devient un test de contrat : mêmes résultats que P1.3.
- La vérification des citations (C5) et le refus de répondre restent dans notre code (règle R3).

## 9. Références

- ADR 0001, 0002, 0003.
- Annonce LangChain et LangGraph 1.0 : https://www.langchain.com/blog/langchain-langgraph-1dot0
- Cahier de Projet v2.5, section 17.
