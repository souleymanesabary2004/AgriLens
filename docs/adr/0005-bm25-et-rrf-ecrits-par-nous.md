# ADR 0005 : Recherche par mots (BM25) et fusion (RRF) écrites dans notre code

- Statut : **accepté, révisable**
- Date : 19 décembre 2026
- Décideur : Souleymane Soumahoro
- Étape du projet : P1.5 (recherche par mots exacts et recherche hybride)
- Relation avec l'ADR 0004 : **exception ciblée**. L'ADR 0004 reste valable pour les embeddings, la base vectorielle et l'agent.

## 1. Contexte

La recherche par vecteurs (P1.3 et P1.4) retrouve 51 questions sur 51, mais elle peut manquer un terme exact (nom latin, code, acronyme). Une recherche par mots (BM25) complète la recherche par vecteurs, et une fusion des deux classements (RRF, Reciprocal Rank Fusion) produit la recherche hybride.

LangChain propose deux classes pour cela : `BM25Retriever` et `EnsembleRetriever`. Avant de les adopter, leur code et leur état de maintenance ont été vérifiés (règle R5).

## 2. Constats vérifiés

1. **`BM25Retriever` est dans `langchain-community`**, paquet signalé comme n'étant plus maintenu : le dépôt porte la mention « No longer maintained » et le paquet affiche lui-même un avertissement de fin de vie à l'import. Le paquet fonctionne à ce jour (version 0.4.2), mais il ne doit pas servir de fondation.
2. **`EnsembleRetriever` est dans `langchain-classic`**, paquet qui regroupe le code ancien déplacé hors du noyau de LangChain 1.0.
3. **Piège mesuré sur `BM25Retriever`** : pour une question dont aucun mot n'existe dans le corpus, il renvoie quand même `k` passages arbitraires (tous les scores valent 0, mais il renvoie les `k` premiers). Dans une fusion, ces passages sans rapport entreraient dans le classement. Les scores ne sont pas exposés par l'interface.
4. **Comportement de `EnsembleRetriever`** (lu dans le code) : RRF avec constante 60, fusion par le texte du passage sauf si `id_key` est précisé, scores non renvoyés.
5. **Prétraitement par défaut** de `BM25Retriever` : simple découpage sur les espaces, sans minuscules, sans accents, sans ponctuation, donc inadapté au français.

## 3. Décision

- **BM25 : bibliothèque `rank-bm25` (BM25Okapi) utilisée directement**, avec notre propre prétraitement du français et un filtre qui écarte les passages de score nul.
- **RRF : fonction écrite dans notre code**, avec constante 60, fusion par identifiant de passage (`chunk_id`) et rangs conservés pour l'analyse.
- **Dépendances** : seul `rank-bm25` est ajouté (version figée). `langchain-community` et `langchain-classic` ne sont pas installés dans le projet.
- **Intégration** : nos fonctions pourront être enveloppées dans l'interface standard de LangChain (`BaseRetriever`, paquet `langchain-core`) pour se brancher à LangGraph sans dépendre de code abandonné.
- **Vérification croisée** : notre RRF est comparé à `EnsembleRetriever` sur les mêmes listes, dans un environnement jetable. Le framework sert de référence de vérification, pas de dépendance.

## 4. Raisons

1. Éviter un paquet signalé comme abandonné et du code ancien pour deux algorithmes courts.
2. Corriger un défaut mesuré (passages de score nul) que l'outil ne permet pas de contourner proprement.
3. Adapter le prétraitement au français.
4. Garder des briques testables avec de faux classements, et exécutables en CI (paquet léger).
5. Rester cohérent avec la règle R3 : la logique qui conditionne la qualité des réponses reste dans notre code.

## 5. Options écartées

- **`BM25Retriever` + `EnsembleRetriever` (option A).** Plus proche des tutoriels, mais dépend de deux paquets dont l'un n'est plus maintenu, et impose de contourner le piège du score nul.
- **Moteur externe (Elasticsearch, OpenSearch).** Disproportionné pour 84 passages et ajoute un service à déployer.
- **Pas de recherche par mots.** Écarté : le risque sur les termes exacts est réel, même si la validation actuelle (51 sur 51) ne peut pas le montrer.

## 6. Risques et parades

| Risque | Parade |
|---|---|
| Erreur dans notre implémentation | Tests avec de faux classements, comparaison avec `EnsembleRetriever`, comparaison avec le comportement attendu de BM25Okapi |
| Prétraitement du français trop simple (pas de lemmatisation) | Mesure sur la validation et sur des questions à termes exacts ; amélioration seulement si une mesure la justifie |
| Dérive entre notre fusion et celle des outils standard | La vérification croisée est rejouable |

## 7. Ce que cette décision n'est pas

Elle ne dit pas que `BM25Retriever` ou `EnsembleRetriever` sont de mauvaise qualité. Elle repose sur l'état de maintenance du paquet et sur un défaut mesuré. Elle ne prouve pas non plus que la recherche hybride améliore les résultats : la validation actuelle est saturée (51 sur 51 avec les vecteurs seuls), donc seule l'absence de dégradation y est mesurable.

## 8. Conditions de révision

- Un paquet de remplacement maintenu et officiel fournit BM25 et RRF avec scores exposés.
- La mesure montre que notre prétraitement ou notre fusion dégrade les résultats par rapport à la référence.
- `rank-bm25` cesse d'être maintenu ou devient incompatible avec les versions retenues.

## 9. Références

- ADR 0004 (frameworks du RAG et de l'agent).
- Dépôt `langchain-community` (mention « No longer maintained ») : https://github.com/langchain-ai/langchain-community
- LangChain 1.0 et `langchain-classic` : https://docs.langchain.com/oss/python/releases/langchain-v1
- Cormack, Clarke, Buettcher (2009), Reciprocal Rank Fusion : https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
