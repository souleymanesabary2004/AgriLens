# ADR 0007 : Adaptateur de modèles de langage (version locale et version API)

- Statut : **accepté, révisable**
- Date : 23 décembre 2026
- Décideur : Souleymane Soumahoro
- Étape du projet : P1.8 (adaptateur de modèles de langage)
- Relation avec l'ADR 0004 : LangChain relie les briques entre elles ; l'adaptateur est l'une de ces briques. LangChain sera branché au-dessus, en P1.9 et P1.10.

## 1. Contexte

Le RAG a besoin d'un modèle de langage pour rédiger une réponse à partir des passages retrouvés. Le projet doit pouvoir comparer un modèle qui tourne sur l'ordinateur (version locale) et un modèle servi en ligne (version API), sur les mêmes questions et avec les mêmes mesures (comparaison prévue en P1.12). Il faut donc une façon unique de poser une question, quel que soit le modèle.

## 2. Décision

- **Un adaptateur écrit dans notre code** (`src/agrilens/genai/llm.py`), qui n'utilise que la bibliothèque standard de Python.
- **Une seule méthode** : `generate(consigne, question)`, qui renvoie toujours les mêmes six champs : `text`, `latency_s`, `tokens_in`, `tokens_out`, `cost_eur`, `model`.
- **Deux implémentations** derrière cette interface : `OllamaLLM` (modèle local, adresse `http://localhost:11434/api/chat`) et `ApiLLM` (fournisseur en ligne, interface de type OpenAI, chemin `/chat/completions`).
- **Tous les réglages sont des variables d'environnement** : type de modèle, adresse, nom du modèle, prix par million de jetons, effort de raisonnement. Le nom d'un modèle n'est jamais écrit en dur : le choix final se fait par mesure.
- **La clé d'accès** n'est lue que dans la variable `LLM_API_KEY`. Elle n'apparaît ni dans le code, ni dans Git, ni dans les messages d'erreur (remplacée par `***`).
- **Aucun nouvel essai automatique** en cas d'erreur : l'erreur est signalée clairement (avec le délai d'attente donné par le fournisseur pour un dépassement de quota), pour ne pas fausser les mesures ni gaspiller des requêtes.

## 3. Raisons

- **Mesures comparables** : le temps est mesuré par le même chronomètre autour de chaque appel ; les jetons sont ceux que rapporte le serveur ; le coût est calculé de la même façon pour tous.
- **Aucune dépendance en plus** : pas de paquet par fournisseur.
- **Changer de fournisseur sans toucher au code** : les documentations officielles de Groq et de Gemini, consultées en décembre 2026, décrivent chacune une interface de type OpenAI (adresses `https://api.groq.com/openai/v1` et `https://generativelanguage.googleapis.com/v1beta/openai/`).
- **Testable sans réseau externe** : 21 tests (`13_tests/test_llm.py`) avec de faux serveurs locaux, dont un test qui vérifie que la clé n'apparaît jamais dans une erreur.

## 4. Options écartées

| Option | Raison de l'écart |
|---|---|
| Modèles de discussion de LangChain (un composant par fournisseur) | D'après notre lecture, non testée : les mesures de durée, de jetons et de coût seraient fournies à la manière de chaque composant, et chaque fournisseur demande un paquet de plus. L'équité de la comparaison passe avant. LangChain reste utilisé au-dessus (ADR 0004). |
| Paquet officiel de chaque fournisseur (par exemple celui de l'exemple du guide de réalisation) | Une dépendance par fournisseur, alors que l'interface de type OpenAI suffit. |

## 5. Ce qui est vérifié, ce qui ne l'est pas

**Vérifié le 23 décembre 2026**
- Les 21 tests passent (sur la machine du projet).
- Un appel réel au modèle local (`phi4-mini`, Ollama 0.40.25) et un appel réel à l'API (`openai/gpt-oss-20b` chez Groq, palier gratuit) ont renvoyé une réponse avec les six champs. Ce sont des vérifications de fonctionnement, **pas des mesures de temps** : un seul appel de chaque, et le premier appel local inclut le chargement du modèle.

**Non vérifié**
- La qualité des réponses en français de chaque modèle : elle sera mesurée en P1.12.
- La taille réelle d'une requête : elle dépend du prompt de P1.9.
- Les jetons de réflexion : sur un seul appel, 33 jetons en sortie pour une réponse de 8 caractères suggèrent qu'ils sont comptés dans `tokens_out` chez Groq, ce que la documentation consultée ne précise pas. À confirmer sur plusieurs appels.
- Les conditions d'usage des données des paliers gratuits. La page tarifaire de Gemini indique que le contenu du palier gratuit sert à améliorer les produits de Google ; pour Groq, la page « Data Controls » du compte est à lire. **Avant d'envoyer des passages du corpus à un fournisseur, vérifier que la licence des fiches le permet.**
- Le nom exact du modèle Gemini (`gemini-helium`, relevé dans des articles tiers, à confirmer dans le compte).

## 6. Ce que cette décision n'est pas

- Elle ne choisit **aucun modèle final**. `phi4-mini` sert à vérifier l'adaptateur en local, et `openai/gpt-oss-20b` chez Groq à le vérifier côté API.
- Le choix se fera en P1.12 par un benchmark à **trois modèles** : un petit modèle local, un modèle local plus gros (7 à 9 milliards de paramètres) et une API gratuite. La règle sera écrite et committée avant toute mesure. Critères prévus : citations valides, refus quand la fiche ne contient pas la réponse, fidélité aux fiches, qualité du français, temps de réponse (médiane de plusieurs appels, premier appel exclu), coût, licence.

## 7. Limites gratuites relevées dans les comptes (23 décembre 2026)

| | Requêtes par minute | Requêtes par jour | Jetons par minute | Jetons par jour |
|---|---|---|---|---|
| Groq, `openai/gpt-oss-20b` | 10 | 100 | 8 000 | 200 000 |
| Gemini, modèle Helium | 5 | 20 | 250 000 | non affiché |

Ces limites changent sans préavis : à relever de nouveau le jour de la mesure. Elles sont par modèle chez Groq ; chez Gemini, la documentation précise qu'elles s'appliquent par projet et non par clé, et que le quota journalier se remet à zéro à minuit, heure du Pacifique.

## 8. Risques et parades

| Risque | Parade |
|---|---|
| Quota journalier insuffisant pour toutes les questions (Gemini : 20 par jour) | Étaler la mesure sur plusieurs jours, ou fixer à l'avance un échantillon identique pour tous les modèles, dans la règle écrite avant la mesure |
| Clé d'accès exposée | Variable d'environnement seulement ; clé nommée `agrilens-dev`, supprimable seule ; messages d'erreur nettoyés |
| Nombres de jetons non comparables d'un modèle à l'autre (découpages différents) | Comparer les jetons au sein d'un même modèle, ou les donner à titre indicatif |
| Un fournisseur refuse l'identité par défaut de Python | En-tête `User-Agent` explicite sur chaque requête (précaution, non vérifiée chez Groq) |
| Offres gratuites qui changent | Limites relevées à la date de la mesure, dans la règle |

## 9. Conditions de révision

- La mesure de P1.12 montre que l'adaptateur fausse une mesure (durée, jetons ou coût).
- LangChain fournit les mêmes mesures de manière uniforme pour tous les fournisseurs retenus : l'option des modèles de discussion de LangChain est alors à réexaminer.
- Un fournisseur retenu n'offre plus d'interface de type OpenAI.

## 10. Références

- ADR 0004 (rôle de LangChain).
- Code : `src/agrilens/genai/llm.py`, `13_tests/test_llm.py`, `scripts/check_llm.py`.
- Documentation de Groq : https://console.groq.com/docs/openai
- Documentation de Gemini : https://ai.google.dev/gemini-api/docs/openai
