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

### Choix de bibliothèques et d'outils (règle R6)
- P1.3 : sentence-transformers 6.3.0, transformers 5.24.1, torch 2.15.0 (version CPU) et MLflow 3.17.1, figés dans requirements-v2.txt. Jusqu'à P1.3, le pipeline est écrit à la main ; à partir de P1.4, le RAG utilise LangChain (voir l'ADR 0004).
- P1.3 : MLflow introduit en P1.3 et non en P1.10, car le benchmark fait 12 runs à comparer.
- Avant P1.4 : LangChain (RAG) et LangGraph (agent, P2) retenus ; LlamaIndex non retenu. Versions figées à P1.4 dans requirements-v2.txt : langchain 1.7.0, langchain-core 1.9.5, langchain-chroma 1.2.0, langchain-huggingface 1.3.0, langgraph 1.3.4, chromadb 1.5.9 (ADR 0004). L'installation a aussi mis à jour pydantic (2.14.1 vers 2.14.4) et opentelemetry (1.45.1 vers 1.46.2) ; les 264 tests passent.
- P1.4 : réglages de Chroma imposés dans `store.py` : distance cosinus (le défaut de Chroma est L2), télémétrie anonyme désactivée, vecteurs toujours fournis par notre modèle gte-base (sans modèle fourni, Chroma utiliserait le sien), identifiants de passages stables (indexer deux fois ne crée pas de doublons).
- P1.4 : LangChain remplace les retours à la ligne par des espaces avant d'encoder, ce que notre code de P1.3 ne faisait pas. Mesuré : aucun effet sur les vecteurs de gte-base.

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
