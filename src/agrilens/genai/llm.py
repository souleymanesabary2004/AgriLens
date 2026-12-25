"""Adaptateur de modeles de langage (P1.8) : une seule facon de poser une question.

Le reste du projet appelle toujours generate(consigne, question), que le modele tourne sur
l'ordinateur (Ollama) ou chez un fournisseur en ligne (API, a venir). Chaque appel renvoie
un dictionnaire de meme forme, pour que les mesures de P1.12 se comparent a l'identique :

    text        la reponse du modele
    latency_s   temps de l'appel, mesure ici avec le meme chronometre pour tous les modeles
    tokens_in   jetons de la question (None si le serveur ne les donne pas)
    tokens_out  jetons de la reponse (None si le serveur ne les donne pas)
    tronquee    True si la reponse a ete coupee par le plafond de longueur
    cost_eur    cout en euros (0.0 en local)
    model       nom du modele utilise

Reglages (variables d'environnement) :
    LLM_KIND                      ollama (par defaut) ou api
    LLM_LOCAL_MODEL, LLM_LOCAL_URL            version locale
    LLM_API_URL, LLM_API_MODEL                version API (interface de type OpenAI)
    LLM_API_KEY                               cle d'acces : JAMAIS dans le code ni dans Git
    LLM_API_PRICE_IN_EUR_PER_MTOK, LLM_API_PRICE_OUT_EUR_PER_MTOK   prix par million de jetons
    LLM_API_REASONING_EFFORT                  low, medium ou high (facultatif)
    LLM_API_MIN_INTERVAL_S                    pause minimale entre deux appels (15 par defaut)
Le nom du modele n'est jamais ecrit en dur : le choix final se fait par mesure (P1.12).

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
MAX_TOKENS_DEFAUT = 512  # garde-fou de longueur
DELAI_DEFAUT_S = 300.0  # un modele local sur processeur peut mettre plusieurs dizaines de s
ADRESSE_API_DEFAUT = "https://api.groq.com/openai/v1"  # a confirmer le jour du choix
MODELE_API_DEFAUT = "openai/gpt-oss-20b"  # candidat de test, pas un choix final
PAUSE_API_DEFAUT_S = 15.0  # respecte la limite de jetons par minute du palier gratuit (ADR 0011)
AGENT_UTILISATEUR = "agrilens-llm/0.1"


class LlmError(RuntimeError):
    """Erreur d'appel a un modele de langage (serveur absent, refus, reponse inattendue)."""


def _masquer(texte: str, secrets: list[str]) -> str:
    """Remplace toute trace d'un secret (cle d'acces) par *** dans un message d'erreur."""
    for secret in secrets:
        if secret and len(secret) >= 8:
            texte = texte.replace(secret, "***")
    return texte


def _post_json(
    url: str,
    charge: dict[str, Any],
    entetes: dict[str, str] | None = None,
    delai_s: float = DELAI_DEFAUT_S,
    sans_proxy: bool = False,
) -> dict[str, Any]:
    """Envoie une requete JSON et renvoie la reponse JSON. Toute erreur devient LlmError.

    Aucun message d'erreur ne contient la cle d'acces, meme si le serveur la renvoie.
    """
    donnees = json.dumps(charge).encode("utf-8")
    en_tetes = {
        "Content-Type": "application/json",
        "User-Agent": AGENT_UTILISATEUR,
        **(entetes or {}),
    }
    valeurs = list((entetes or {}).values())
    secrets = valeurs + [v.split(" ", 1)[-1] for v in valeurs]  # ex. "Bearer xxx" et "xxx"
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
        attente = erreur.headers.get("retry-after") if erreur.headers else None
        suite = f" (reessayer apres {attente} s)" if attente else ""
        message = f"Reponse HTTP {erreur.code} de {url}{suite} : {corps}"
        raise LlmError(_masquer(message, secrets)) from None
    except (urllib.error.URLError, TimeoutError, OSError) as erreur:
        message = f"Serveur injoignable ou trop lent : {url} ({erreur})"
        raise LlmError(_masquer(message, secrets)) from None
    except json.JSONDecodeError:
        raise LlmError(f"Reponse non JSON de {url}") from None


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
            "options": {"temperature": self.temperature, "num_predict": MAX_TOKENS_DEFAUT},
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
            "tronquee": brut.get("done_reason") == "length",
            "cost_eur": 0.0,
            "model": self.model,
        }


def _reel(nom: str, defaut: float) -> float:
    """Lit un nombre dans une variable d'environnement, avec une erreur claire."""
    valeur = os.environ.get(nom)
    if valeur is None or valeur.strip() == "":
        return defaut
    try:
        return float(valeur.replace(",", "."))
    except ValueError:
        raise LlmError(f"{nom} doit etre un nombre (valeur recue non numerique).") from None


class ApiLLM:
    """Modele servi par un fournisseur en ligne, via une interface de type OpenAI.

    La cle vient uniquement de la variable LLM_API_KEY. Le cout est calcule a partir des
    jetons et des prix par million de jetons (zero par defaut : palier gratuit).
    """

    kind = "api"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        delai_s: float = 120.0,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        pause_min_s: float | None = None,
    ) -> None:
        self.model = model or os.environ.get("LLM_API_MODEL", MODELE_API_DEFAUT)
        adresse = base_url or os.environ.get("LLM_API_URL", ADRESSE_API_DEFAUT)
        self.base_url = adresse.rstrip("/")
        self.delai_s = delai_s
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort or os.environ.get("LLM_API_REASONING_EFFORT")
        self.prix_entree = _reel("LLM_API_PRICE_IN_EUR_PER_MTOK", 0.0)
        self.prix_sortie = _reel("LLM_API_PRICE_OUT_EUR_PER_MTOK", 0.0)
        self.pause_min_s = (
            pause_min_s
            if pause_min_s is not None
            else _reel("LLM_API_MIN_INTERVAL_S", PAUSE_API_DEFAUT_S)
        )
        self._dernier_appel: float | None = None  # instant du dernier appel, pour la pause

    def _cle(self) -> str:
        cle = os.environ.get("LLM_API_KEY", "").strip()
        if not cle:
            raise LlmError(
                "Variable LLM_API_KEY absente : la cle ne se met que dans l'environnement."
            )
        return cle

    def _cout(self, tokens_in: int | None, tokens_out: int | None) -> float | None:
        if self.prix_entree == 0.0 and self.prix_sortie == 0.0:
            return 0.0
        if tokens_in is None or tokens_out is None:
            return None
        return (tokens_in * self.prix_entree + tokens_out * self.prix_sortie) / 1_000_000

    def _attendre(self) -> None:
        """Patiente pour laisser au moins `pause_min_s` secondes entre deux appels."""
        if self._dernier_appel is None or self.pause_min_s <= 0:
            return
        reste = self.pause_min_s - (time.monotonic() - self._dernier_appel)
        if reste > 0:
            time.sleep(reste)

    def generate(self, system: str, user: str) -> dict[str, Any]:
        cle = self._cle()
        charge: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": MAX_TOKENS_DEFAUT,
        }
        if self.reasoning_effort:
            charge["reasoning_effort"] = self.reasoning_effort
        self._attendre()
        debut = time.perf_counter()
        brut = _post_json(
            f"{self.base_url}/chat/completions",
            charge,
            entetes={"Authorization": f"Bearer {cle}"},
            delai_s=self.delai_s,
        )
        latence = time.perf_counter() - debut
        self._dernier_appel = time.monotonic()
        try:
            choix = brut["choices"][0]
            texte = choix["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LlmError("Reponse de l'API sans texte : verifier le modele et la cle.") from None
        tronquee = choix.get("finish_reason") == "length"
        if texte is None and tronquee:
            texte = ""  # le raisonnement a tout consomme : on le note, sans arreter la mesure
        if texte is None:
            raise LlmError("Reponse de l'API vide sans coupure : reponse inattendue.")
        usage = brut.get("usage") or {}
        tokens_in = usage.get("prompt_tokens")
        tokens_out = usage.get("completion_tokens")
        return {
            "text": texte,
            "latency_s": latence,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tronquee": tronquee,
            "cost_eur": self._cout(tokens_in, tokens_out),
            "model": self.model,
        }


def make_llm(kind: str | None = None) -> OllamaLLM | ApiLLM:
    """Choisit le modele selon `kind` ou la variable LLM_KIND (ollama par defaut)."""
    choix = (kind or os.environ.get("LLM_KIND", "ollama")).strip().lower()
    if choix == "ollama":
        return OllamaLLM()
    if choix == "api":
        return ApiLLM()
    raise LlmError(f"Type de modele inconnu : {choix!r} (ollama ou api)")
