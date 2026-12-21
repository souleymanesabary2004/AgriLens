# Changelog

Toutes les modifications notables d'AgriLens sont notées ici.
Format : Keep a Changelog. Versions : tags git (v1.0, puis v2-p0 à v2-p8, puis v2.0.0).

## [Non publié] - v2 en cours (branche develop)

### Ajouté
- P0.1 : mesure de la machine (16 Go de RAM, CPU 4 coeurs, pas de GPU CUDA).
- P0.1b : nettoyage du disque (de 16 Go à 69 Go libres).
- P0.3 : branche main renommée depuis github-clean ; branche develop créée.
- P0.4 : CHANGELOG.
- P0.5 : gel des dependances de la v1 (requirements-v1.txt, 275 paquets) et requirements-v2.txt.
- P0.6 : ruff, pre-commit, detect-private-key, gitleaks ; 23 corrections de style, 62 tests verts.
- P0.7 : CI GitHub Actions (ruff et pytest sur Ubuntu, Python 3.11), requirements-ci.txt, marqueur pytest data.
- P0.8 : structure v2 (paquets genai, agents, vision, monitoring, scale) et .gitignore complete.
- P0.9 : modele v1 (104 Ko) versionne par exception dans .gitignore.
- P0.10 : regle du jeu de test v2 (second verrou prevu en P3.9).
- P1.2 : découpage du corpus en 84 chunks de 220 à 799 caractères (`src/agrilens/genai/chunking.py`).
- P1.2 : ADR 0001, premier choix du modèle d'embedding (BGE-M3, provisoire). Remplacé en P1.3, voir plus bas.
- P1 : jeu de validation v2 de 66 questions (51 dans le périmètre, 15 hors périmètre, dont 4 en anglais), avec un script de contrôle qui vérifie que les fiches et sections attendues existent dans les chunks.
- P1.3 : ADR 0002, protocole de comparaison des modèles d'embedding. La règle de décision est committée avant toute mesure (commit fca4e8d).
- P1.3 : `embeddings.py` (six modèles, préfixes propres à chaque modèle, float32 forcé sur CPU, révisions figées), `retrieval_metrics.py` (Hit Rate@5 fiche et section, MRR, test des signes exact), `benchmark.py`, scripts `run_embedding_benchmark.py` et `analyze_embedding_benchmark.py`. 42 tests pour les métriques et le banc d'essai.
- P1.3 : mesure de six modèles, deux essais chacun (12 mesures, toutes au commit 1915d0a sans modification locale), suivi dans MLflow. Résultats et rapport dans `07_rag_genai/eval/embedding_benchmark/`.
- P1.3 : ADR 0003, choix de `Alibaba-NLP/gte-multilingual-base` (révision 6dde5e2e, 768 dimensions, fenêtre de 8192 tokens). Exclusion de MiniLM par une décision post-hoc, déclarée comme telle dans l'ADR.
- Avant P1.4 : ADR 0004, choix de LangChain pour le RAG et de LangGraph pour l'agent (statut accepté, révisable).
- P1.4 : `src/agrilens/genai/store.py` (ChromaDB pilotée par LangChain), `scripts/index_corpus.py` (index de 84 passages dans `07_rag_genai/index`, hors Git et régénérable en 28 s) et `13_tests/test_store.py` (8 tests avec de faux vecteurs, ignorés dans la CI).
- P1.4 : test de contrat `scripts/check_store_contract.py`, règle de réussite écrite avant la mesure. Résultat : contrat tenu. Chroma retrouve Hit Rate@5 fiche 51/51, section 51/51, MRR 0,912, comme P1.3 ; les 51 top5 sont identiques à ceux de P1.3, dans le même ordre ; les 84 vecteurs de LangChain égalent ceux de P1.3 à six décimales (cosinus 1,000000). Résultat dans `07_rag_genai/eval/store_contract_p1_4.json`.
- P1.5 : ADR 0005, BM25 écrit dans notre code avec `rank-bm25` seul, au lieu de `BM25Retriever` et `EnsembleRetriever` de LangChain (statut accepté, révisable). Raisons vérifiées : `langchain-community` n'est plus maintenu, `EnsembleRetriever` est dans le code ancien déplacé vers `langchain-classic`, et `BM25Retriever` renvoie `k` passages sans rapport quand aucun mot de la question n'existe dans le corpus.
- P1.5 : `src/agrilens/genai/lexical.py` (découpage en mots sans accents ni majuscules, classement BM25, passages de score nul jamais renvoyés, retrait de mots vides en option) et `13_tests/test_lexical.py` (14 tests ; ceux de `Bm25Index` sont ignorés dans la CI tant que `rank-bm25` n'y est pas installé).
- P1.5 : mesure de BM25 seul, `scripts/measure_lexical.py`, règle de réussite écrite en tête du script avant la mesure. Sur les 51 questions de validation : version A sans mots vides, fiche 47 sur 51, section 44 sur 51, MRR 0,760 ; version B avec la liste française de NLTK, fiche 46 sur 51, section 42 sur 51, MRR 0,748 ; référence vecteurs seuls : 51, 51 et 0,912. Alarme non déclenchée. Choix : A (tranché par la section, écart de 2 questions) ; test des signes : écart non prouvé (p = 1,0 sur la fiche, 0,625 sur la section). Parmi les 4 fiches ratées par A, 3 sont des questions de type plante_saine (6 sur 9 trouvées) ; la cause n'a pas été vérifiée. Résultat dans `07_rag_genai/eval/lexical_p1_5.json`.
- P1.6 : `src/agrilens/genai/fusion.py` (fusion des classements par rangs réciproques, Reciprocal Rank Fusion, constante 60, poids configurables, tests avec un exemple à la main) et `src/agrilens/genai/hybrid.py` (recherche hybride : 20 candidats demandés à chaque recherche, 5 gardés par simple coupe ; les deux recherches sont passées en paramètre, donc testables avec de fausses recherches) ; 22 tests, exécutés aussi dans la CI. Écrits dans notre code, sans `EnsembleRetriever` (ADR 0005).
- P1.6 : mesure de la recherche hybride, `scripts/measure_hybrid.py`, règle de réussite écrite en tête du script et committée avant la mesure (commit a5bd188). Sur les 51 questions de validation : sémantique fiche 51 sur 51, section 51 sur 51, rang réciproque moyen (MRR) 0,912, identique à P1.4 (contrôle de départ passé) ; lexicale 47, 44 et 0,760 ; hybride 51, 50 et 0,938. Contrat de non-régression tenu : 0 question perdue sur la fiche, 1 sur la section (limite autorisée), MRR en hausse de 0,026. Alarme non déclenchée. Gain non démontré : sur les 10 questions où le rang de la bonne fiche diffère, l'hybride fait mieux sur 6 et moins bien sur 4 ; test des signes sans écart prouvé (p = 1,0). Temps moyen par question : sémantique 110 ms, lexicale 1 ms, hybride 105 ms. Jeu de test non utilisé. Résultat dans `07_rag_genai/eval/hybrid_p1_6.json`.
- P1.6 : `scripts/log_mlflow_p1_5_p1_6.py` enregistre dans MLflow (expérience `p1-recherche-lexicale-hybride`) 5 runs construits à partir des fichiers de résultats de P1.5 et P1.6, sans refaire de mesure.
- P1.6 bis : jeu de 42 questions à termes exacts (`07_rag_genai/eval/exact_terms_v1.json`, 3 par fiche de maladie ou de ravageur, dont 10 avec un nom anglais), choisies à partir des mots propres à chaque fiche (`scripts/list_exclusive_terms.py`), contrôlées par `scripts/check_exact_terms.py` (chaque terme présent dans la question et dans la fiche attendue, aucune question identique à la validation). Jeu, contrôle et règle de réussite committés avant la mesure (commit c3dbf07).
- P1.6 bis : mesure `scripts/measure_exact_terms.py`, une seule fois, mêmes réglages que P1.6. Résultat : sémantique, lexicale et hybride retrouvent toutes la bonne fiche pour 42 questions sur 42 ; rang réciproque moyen (MRR) 0,919, 0,972 et 0,976. Jeu saturé : il restait 0 question à gagner pour la recherche hybride, alors que 6 sont nécessaires pour que le test des signes puisse conclure. Contrat de non-régression tenu, gain non démontrable. Sur le rang de la bonne fiche, la lexicale fait mieux que la sémantique sur 5 questions et moins bien sur 1 : tendance non testée par la règle. Résultat dans `07_rag_genai/eval/exact_terms_p1_6bis.json`.
- P1.6 bis : `scripts/log_mlflow_p1_5_p1_6.py` complété : il enregistre aussi 3 runs MLflow pour ce jeu, sans refaire de mesure.

### Choix de bibliothèques et d'outils (règle R6)
- P1.3 : sentence-transformers 6.3.0, transformers 5.24.1, torch 2.15.0 (version CPU) et MLflow 3.17.1, figés dans requirements-v2.txt. Jusqu'à P1.3, le pipeline est écrit à la main ; à partir de P1.4, le RAG utilise LangChain (voir l'ADR 0004).
- P1.3 : MLflow introduit en P1.3 et non en P1.10, car le benchmark fait 12 runs à comparer.
- Avant P1.4 : LangChain (RAG) et LangGraph (agent, P2) retenus ; LlamaIndex non retenu. Versions figées à P1.4 dans requirements-v2.txt : langchain 1.7.0, langchain-core 1.9.5, langchain-chroma 1.2.0, langchain-huggingface 1.3.0, langgraph 1.3.4, chromadb 1.5.9 (ADR 0004). L'installation a aussi mis à jour pydantic (2.14.1 vers 2.14.4) et opentelemetry (1.45.1 vers 1.46.2) ; les 264 tests passent.
- P1.4 : réglages de Chroma imposés dans `store.py` : distance cosinus (le défaut de Chroma est L2), télémétrie anonyme désactivée, vecteurs toujours fournis par notre modèle gte-base (sans modèle fourni, Chroma utiliserait le sien), identifiants de passages stables (indexer deux fois ne crée pas de doublons).
- P1.4 : LangChain remplace les retours à la ligne par des espaces avant d'encoder, ce que notre code de P1.3 ne faisait pas. Mesuré : aucun effet sur les vecteurs de gte-base.
- P1.5 : `rank-bm25` 0.2.2 figé dans requirements-v2.txt pour BM25. `nltk` 3.10.4 figé seulement pour rejouer la mesure des mots vides (`scripts/measure_lexical.py`) : l'application n'en dépend pas, puisque la version sans mots vides a été retenue. `langchain-community` 0.4.2 et `langchain-classic` 1.1.0 ont été installés, figés dans un commit, puis retirés (ADR 0005).
- P1.6 : aucune nouvelle bibliothèque : la fusion est écrite dans notre code (ADR 0005). MLflow 3.17.1 déjà figé en P1.3.

### Écarts au plan (règle R7 : prévu / fait / pourquoi)
- MLflow : prévu en P1.10. Fait en P1.3. Pourquoi : le benchmark fait 12 mesures à comparer et à retrouver ; les noter à la main aurait été plus risqué.
- Jeu de validation : prévu 50 questions. Fait 66 (51 dans le périmètre, 15 hors périmètre, dont 4 en anglais). Pourquoi : pouvoir tester aussi le refus de répondre et les questions dans une autre langue, en plus des 51 questions de recherche.
- Métrique de la cible C4 : écrite « recall@5 » dans l'ADR 0001. Fait : « Hit Rate@5 » (au moins un des 5 premiers passages appartient à une fiche attendue). Pourquoi : certaines questions ont plusieurs fiches attendues ; le nom « recall » aurait laissé croire à une fraction de fiches retrouvées.
- Préfixes des modèles : écrits explicitement dans le code (`embeddings.py`) pour chaque modèle. Pourquoi : chaque modèle attend sa propre consigne ou aucune ; une valeur par défaut oubliée aurait faussé la comparaison.
- Révisions des modèles : figées sur un commit précis de chaque modèle. Pourquoi : un modèle publié sous le même nom peut changer ; sans révision figée, les mesures ne seraient pas reproductibles.
- Précision numérique : float32 forcé sur CPU (correction du commit 96de022). Pourquoi : comparer six modèles dans des précisions différentes n'aurait pas été équitable.
- Exclusion de MiniLM : prévu, appliquer la règle de l'ADR 0002 telle qu'écrite, qui aboutissait à MiniLM (le plus rapide parmi six finalistes à égalité statistique). Fait : MiniLM exclu par une décision post-hoc, prise après avoir vu les résultats et déclarée comme telle dans l'ADR 0003. Pourquoi : il tronque 40 passages sur 84 et perd 8 questions sur la section sans en gagner aucune (p ≈ 0,008).
- Seuil de latence de 15 % (ADR 0002) : jugé trop serré. Pourquoi : la latence sur CPU varie avec la charge de la machine (jusqu'à 26 % entre deux essais). Il n'a pas été déterminant : gte-base est au moins 2,5 fois plus rapide que les autres modèles restants.
- Frameworks : prévu, écrire à la main P1.1 à P1.13 puis comparer avec LlamaIndex en P1.14. Fait : P1.1 à P1.3 à la main, puis LangChain dès P1.4 ; P1.14 supprimée. Pourquoi : compatibilité avec LangGraph (même écosystème), flexibilité des composants et industrialisation ; la réécriture de composants standard n'apporte pas de valeur au système livré (ADR 0004).
- Recherche par mots : prévu, `BM25Retriever` et `EnsembleRetriever` de LangChain (option A choisie d'abord). Fait : `rank-bm25` utilisé directement, avec notre découpage en mots (option B). Pourquoi : `langchain-community` n'est plus maintenu et `BM25Retriever` renvoie des passages sans rapport quand aucun mot ne correspond (ADR 0005).
- P1.5 : prévu, recherche par mots et fusion avec les vecteurs dans la même étape. Fait : recherche par mots seule en P1.5 ; la fusion (RRF) est reportée à P1.6. Pourquoi : comprendre et mesurer une brique à la fois.
- Mots vides : prévu, notre propre liste française (qui gardait « pas », « sans », « ne »). Fait : liste de NLTK (157 mots, 144 après normalisation), mesurée contre l'absence de liste. Pourquoi : c'est la liste standard que les recruteurs connaissent ; elle n'a apporté aucun gain mesurable (écart non prouvé), donc BM25 reste sans mots vides.
- MLflow pour P1.5 et P1.6 : prévu, MLflow pour le benchmark des modèles (P1.3), puis pour le suivi des appels au modèle de langage (P1.10) ; rien pour la recherche par mots ni la recherche hybride. Fait : les mesures de P1.5 et de P1.6 sont enregistrées dans MLflow après coup, à partir de leurs fichiers de résultats. Pourquoi : garder toutes les mesures de recherche au même endroit et comparables, comme en P1.3 ; les fichiers JSON restent la source.
- P1.6 : mesure faite sans reranker, 5 passages gardés par simple coupe après la fusion des 20 candidats. Le reranker sera inséré entre la fusion et la coupe dans une étape suivante, avec sa propre mesure de temps de réponse.
- P1.6 bis : prévu, juger la recherche hybride sur le jeu de validation. Fait : un second jeu de 42 questions à termes exacts, écrit avant la mesure. Pourquoi : la recherche sémantique réussit déjà 51 questions sur 51 sur la validation, donc un gain de l'hybride ne pouvait pas s'y voir. Le second jeu est lui aussi saturé (42 sur 42) : la conclusion reste « gain non démontré ». Pour juger la suite (reranker), il faudra une mesure qui distingue encore les systèmes : rang réciproque moyen ou bonne fiche en première position, à écrire dans la règle avant la mesure.

### Modifié
- P0.2 : .gitignore durci (secrets, poids de modèles, données personnelles).
- P1.3 : .gitignore, ajout de `mlartifacts/` et du fichier de revue de la validation.
- P1.3 : ADR 0001 passé au statut « remplacé par l'ADR 0003 », avec une section 8 qui explique ce qui a changé.

## [1.0] - 2026-11-19

### Ajouté
- Classification de 17 classes de maladies de feuilles (MobileNetV2 gelé + tête linéaire).
- Abstention au seuil 0,90 (couverture 90,4 %, précision 98,07 %).
- RAG v1 par TF-IDF sur 14 fiches.
- Catalogue de données (15 jeux, 2 857 colonnes) et API /api/v1.
- 62 tests pytest.
- Tag v1.0 et branche release/v1 (commit a9e35d7).
