"""Adaptateur de modeles de langage (P1.8) : une seule facon de poser une question.

Le reste du projet appelle toujours generate(consigne, question), que le modele tourne sur
l'ordinateur (Ollama) ou chez un fournisseur en ligne (API, a venir). Chaque appel renvoie
un dictionnaire de meme forme, pour que les mesures de P1.12 se comparent a l'identique :

    text        la reponse du modele
    latency_s   temps de l'appel, mesure ici avec le meme chronometre pour tous les modeles
    tokens_in   jetons de la question (None si le serveur ne les donne pas)
    tokens_out  jetons de la reponse (None si le serveur ne les donne pas)
    cost_eur    cout en euros (0.0 en local)
    model       nom du modele utilise

Reglages (variables d'environnement) : LLM_KIND (ollama par defaut), LLM_LOCAL_MODEL,
LLM_LOCAL_URL. Le nom du modele n'est jamais ecrit en dur : le choix final se fait par
mesure (P1.12).

Aucune dependance : seulement la bibliotheque standard. Aucun nouvel essai automatique en
cas d'erreur : une erreur est signalee clairement, pour ne pas fausser les mesures.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

ADRESSE_OLLAMA = "http://localhost:11434"
MODELE_LOCAL_DEFAUT = "phi4-mini"  # modele de verification de l'adaptateur, pas un choix final
DELAI_DEFAUT_S = 300.0  # un modele local sur processeur peut mettre plusieurs dizaines de s


class LlmError(RuntimeError):
    """Erreur d'appel a un modele de langage (serveur absent, refus, reponse inattendue)."""


def _post_json(
    url: str,
    charge: dict[str, Any],
    entetes: dict[str, str] | None = None,
    delai_s: float = DELAI_DEFAUT_S,
    sans_proxy: bool = False,
) -> dict[str, Any]:
    """Envoie une requete JSON et renvoie la reponse JSON. Toute erreur devient LlmError."""
    donnees = json.dumps(charge).encode("utf-8")
    en_tetes = {"Content-Type": "application/json", **(entetes or {})}
    requete = urllib.request.Request(url, data=donnees, headers=en_tetes, method="POST")
    # Pour l'ordinateur local, on ignore un eventuel proxy du systeme.
    ouvreur = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if sans_proxy
        else urllib.request.build_opener()
    )
    try:
        with ouvreur.open(requete, timeout=delai_s) as reponse:
            return json.loads(reponse.read().decode("utf-8"))
    except urllib.error.HTTPError as erreur:  # avant URLError : HTTPError en est un cas
        corps = erreur.read().decode("utf-8", errors="replace")[:200]
        raise LlmError(f"Reponse HTTP {erreur.code} de {url} : {corps}") from erreur
    except (urllib.error.URLError, TimeoutError, OSError) as erreur:
        raise LlmError(f"Serveur injoignable ou trop lent : {url} ({erreur})") from erreur
    except json.JSONDecodeError as erreur:
        raise LlmError(f"Reponse non JSON de {url}") from erreur


class OllamaLLM:
    """Modele local servi par Ollama (aucune donnee ne quitte l'ordinateur)."""

    kind = "ollama"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        delai_s: float = DELAI_DEFAUT_S,
        temperature: float = 0.0,
    ) -> None:
        self.model = model or os.environ.get("LLM_LOCAL_MODEL", MODELE_LOCAL_DEFAUT)
        adresse = base_url or os.environ.get("LLM_LOCAL_URL", ADRESSE_OLLAMA)
        self.base_url = adresse.rstrip("/")
        self.delai_s = delai_s
        self.temperature = temperature

    def generate(self, system: str, user: str) -> dict[str, Any]:
        charge = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        debut = time.perf_counter()
        brut = _post_json(
            f"{self.base_url}/api/chat", charge, delai_s=self.delai_s, sans_proxy=True
        )
        latence = time.perf_counter() - debut
        message = brut.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise LlmError("Reponse d'Ollama sans message : verifier le nom du modele.")
        return {
            "text": message["content"],
            "latency_s": latence,
            "tokens_in": brut.get("prompt_eval_count"),
            "tokens_out": brut.get("eval_count"),
            "cost_eur": 0.0,
            "model": self.model,
        }


def make_llm(kind: str | None = None) -> OllamaLLM:
    """Choisit le modele selon `kind` ou la variable LLM_KIND (ollama par defaut)."""
    choix = (kind or os.environ.get("LLM_KIND", "ollama")).strip().lower()
    if choix == "ollama":
        return OllamaLLM()
    raise LlmError(f"Type de modele inconnu ou pas encore disponible : {choix!r}")
