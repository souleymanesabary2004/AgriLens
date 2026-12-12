# ADR 0001 : Modèle d'embedding du RAG v2 (BGE-M3)

- Statut : **remplacé par l'ADR 0003 (12 décembre 2026)**. Initialement : accepté, provisoire jusqu'à la mesure de P1.11
- Date : 24 novembre 2026 (mise à jour du statut : 12 décembre 2026)
- Décideur : Souleymane Soumahoro
- Étape du projet : P1.3 (embeddings), décidé à la fin de P1.2

> Ce document est conservé tel qu'il a été écrit le 24 novembre : il montre ce que je savais avant de mesurer. Le choix a été revu après la mesure de six modèles sur nos données. Voir la section 8 et l'ADR 0003 (`docs/adr/0003-choix-modele-embeddings-gte-base.md`).

## 1. Contexte

AgriLens v2 contient un RAG qui retrouve des passages dans un corpus de 17 fiches (14 maladies ou ravageurs, 3 plantes saines) pour conseiller avec des sources. Le corpus est écrit en français. Les questions peuvent être posées dans une autre langue.

Mesures faites en P1.2 sur le corpus :

- 82 sections hors « Sources », de 220 à 989 caractères (moyenne 426).
- 2 sections dépassent 800 caractères.
- Après découpage : 84 chunks, de 220 à 799 caractères (moyenne 400).

La v1 utilisait `paraphrase-multilingual-MiniLM-L12-v2`. Ce modèle a une longueur maximale de 128 tokens : un chunk de 800 caractères peut être tronqué avant même d'être transformé en vecteur, donc une partie du texte ne compte pas dans la recherche.

Contraintes de la machine : 16 Go de RAM, processeur i5-10310U, pas de GPU CUDA, Python 3.11.

## 2. Critères de décision

1. Longueur de contexte compatible avec nos chunks.
2. Multilingue (français au minimum, autres langues possibles).
3. Compatible avec la recherche hybride prévue (dense + sparse + BM25 + RRF).
4. Licence utilisable en entreprise.
5. Exécutable sur CPU, sans service payant.
6. Outil reconnu par les entreprises.

## 3. Options comparées

| Option | Contexte | Multilingue | Sparse | Licence | Remarque |
|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (v1) | 128 tokens | Oui | Non | Open source | Très léger, mais tronque nos chunks |
| multilingual-e5-small | 512 tokens | Oui | Non | Open source | Léger, contexte suffisant |
| **BGE-M3** | **8192 tokens** | **Oui** | **Oui** | **MIT** | Plus lourd : environ 568 M de paramètres, environ 2 Go à télécharger |
| Qwen3-Embedding | 32 000 tokens | Oui | Non | Open source | Plus récent, plus gros, moins de recul |
| OpenAI text-embedding-3 | 8191 tokens | Oui | Non | Service payant | Données envoyées à un tiers, coût, dépendance réseau |

Les scores de benchmark publiés (blogs, classements) diffèrent selon les sources. Je les utilise comme ordre de grandeur, pas comme preuve : ils ne portent pas sur notre domaine ni sur notre corpus.

## 4. Décision

Utiliser **BGE-M3** (1024 dimensions) comme modèle d'embedding principal du RAG v2. Garder MiniLM-L12-v2 comme **baseline** de comparaison en P1.11.

Raisons :

- Contexte de 8192 tokens : aucun de nos chunks (maximum 799 caractères) n'est tronqué.
- Multilingue : adapté à un corpus français et à des questions dans d'autres langues.
- Produit des vecteurs denses et des poids sparse : cohérent avec la recherche hybride prévue.
- Licence MIT : réutilisable en entreprise.
- Fonctionne en local : pas de donnée envoyée à un service externe, pas de coût par requête.

## 5. Conséquences

Positives :

- Plus de troncature des chunks.
- Un seul modèle peut alimenter les recherches dense et sparse.

Négatives et coûts :

- Téléchargement d'environ 2 Go et temps de calcul plus long sur CPU : à mesurer en P1.3 (temps d'indexation des 84 chunks).
- La collection ChromaDB doit être créée en 1024 dimensions (P1.4) ; changer de modèle plus tard impose de réindexer.
- La sortie sparse demande une bibliothèque dédiée : vérifier l'API actuelle avant P1.3 (règle R5).

## 6. Ce qui reste à prouver

Ce choix repose sur des caractéristiques techniques, pas sur une mesure sur nos données. Il sera confirmé ou remis en cause en P1.11 :

- Comparer BGE-M3 et MiniLM-L12-v2 sur un jeu de validation v2 couvrant les 17 classes.
- Métriques : recall@5 (cible C4 ≥ 0,85) et MRR, plus le temps d'indexation et la latence d'une requête.
- Le jeu de test reste verrouillé jusqu'à P3.9 (il a déjà été consulté une fois par la v1).
- Si BGE-M3 n'apporte pas de gain mesurable face à son coût, une option plus légère sera réexaminée et ce document sera mis à jour (nouveau statut ou ADR de remplacement).

## 7. Références internes

- Découpage : `src/agrilens/genai/chunking.py`, décisions D9 à D14 du cahier d'avancement.
- Mesures de sections : `scripts/measure_sections.py`.
- Étapes suivantes : P1.3 (embeddings), P1.4 (ChromaDB, 1024 dimensions), P1.11 (évaluation).

## 8. Mise à jour du 12 décembre 2026 : choix remplacé par l'ADR 0003

La clause de la section 6 s'est appliquée : le choix a été remis en cause par la mesure, et il est remplacé. Le modèle retenu est `Alibaba-NLP/gte-multilingual-base` (voir l'ADR 0003). La comparaison a été faite plus tôt que prévu, en P1.3 et avec six modèles, après une règle de décision écrite avant toute mesure (ADR 0002).

**Pourquoi gte-base, en résumé** (le détail et les chiffres complets sont dans l'ADR 0003) :

1. Six modèles ont été mesurés deux fois sur les mêmes 51 questions, avec une règle de décision écrite avant toute mesure (ADR 0002). Les mesures sont identiques d'un essai à l'autre.
2. Cinq modèles sur six réussissent au moins 94 % des questions. Avec 51 questions, le test statistique ne peut pas les départager : ils sont tous « finalistes » au sens de l'ADR 0002.
3. La règle départage alors les finalistes par la latence médiane. Le plus rapide était MiniLM, mais il a été écarté par une décision post-hoc (prise après avoir vu les résultats, déclarée comme telle dans l'ADR 0003) : il tronque 40 passages sur 84, et sur la section attendue il fait 43/51 contre 51/51 (8 questions perdues, 0 gagnée, p ≈ 0,008).
4. Parmi les modèles restants, gte-base est le plus rapide : 113 à 117 ms par requête, contre 285 ms au minimum pour les autres. Il obtient 51/51 sur la fiche et 51/51 sur la section, une fenêtre de 8192 tokens (aucune troncature), le format `safetensors`, et aucun préfixe à gérer. Ses 768 dimensions sont plus légères que les 1024 de BGE-M3.
5. Ce n'est pas une supériorité démontrée : c'est le meilleur compromis mesuré, sur un jeu de validation saturé. Le choix reste révisable dans les conditions fixées par l'ADR 0003.

Ce qui a changé par rapport au raisonnement du 24 novembre :

- **L'argument « sparse » est affaibli.** Le cahier prévoit déjà BM25 pour la partie lexicale de la recherche hybride (dense + BM25 + RRF). Les poids sparse de BGE-M3 ne sont donc plus nécessaires pour avoir une recherche hybride. De plus, la mesure de P1.3 n'a évalué que les vecteurs denses : l'avantage sparse de BGE-M3 n'a pas été mesuré sur nos données.
- **La troncature de MiniLM est confirmée par la mesure.** Les passages font en moyenne 133 tokens (maximum 251). Avec une fenêtre de 128 tokens, MiniLM en tronque 40 sur 84. C'était le risque de la section 1 ; il est maintenant chiffré.
- **BGE-M3 est distribué seulement au format pickle** (fichier `.bin`), sans version `safetensors`. Le format pickle peut exécuter du code à l'ouverture du fichier, ce qui est un défaut de sécurité pour un usage en entreprise. Les cinq autres modèles comparés sont en `safetensors`. C'est un critère qui n'existait pas dans l'ADR 0001.
- **BGE-M3 se classe sous plusieurs concurrents sur nos données** (51 questions dans le périmètre) : 48/51 sur la fiche et 48/51 sur la section, contre 51/51 pour gte-base et arctic-l-v2 ; MRR 0,878 contre 0,912 pour gte-base. Sa latence médiane (285 à 315 ms) est environ 2,5 fois celle de gte-base (113 à 117 ms). L'écart de réussite avec gte-base (3 questions) n'est pas démontré statistiquement par le test des signes (p = 0,25) : on ne dit pas que BGE-M3 est « moins bon », on dit qu'il n'apporte pas de gain mesurable face à son coût, ce qui est exactement la condition prévue en section 6.
- **MiniLM n'est plus la baseline de P1.11 mais une des six options mesurées en P1.3.** Il a été écarté par une décision post-hoc, déclarée comme telle dans l'ADR 0003.

Ce qui ne change pas : le corpus, le découpage en 84 chunks, le jeu de validation v2, et le jeu de test, toujours verrouillé jusqu'à P3.9.
