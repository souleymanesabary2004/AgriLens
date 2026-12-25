"""Tests de l'adaptateur de modeles : aucun vrai modele, aucun acces a Internet."""

import json
import threading
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agrilens.genai import llm
from agrilens.genai.llm import ApiLLM, LlmError, OllamaLLM, make_llm

REPONSE_OLLAMA = {
    "message": {"role": "assistant", "content": "Bonjour"},
    "prompt_eval_count": 13,
    "eval_count": 16,
}


def _faux_post(reponse, recu=None):
    def faux(url, charge, entetes=None, delai_s=0, sans_proxy=False):
        if recu is not None:
            recu.update(
                {"url": url, "charge": charge, "sans_proxy": sans_proxy, "entetes": entetes}
            )
        return reponse

    return faux


def test_generate_renvoie_la_forme_attendue(monkeypatch):
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_OLLAMA))
    r = OllamaLLM(model="m").generate("consigne", "question")
    attendu = {"text", "latency_s", "tokens_in", "tokens_out", "cost_eur", "model", "tronquee"}
    assert set(r) == attendu
    assert r["text"] == "Bonjour"
    assert (r["tokens_in"], r["tokens_out"]) == (13, 16)
    assert r["cost_eur"] == 0.0
    assert r["model"] == "m"
    assert r["latency_s"] >= 0.0


def test_la_requete_contient_modele_consigne_et_question(monkeypatch):
    recu: dict = {}
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_OLLAMA, recu))
    OllamaLLM(model="m", base_url="http://x:1/").generate("C", "Q")
    assert recu["url"] == "http://x:1/api/chat"
    assert recu["sans_proxy"] is True
    assert recu["charge"]["model"] == "m"
    assert recu["charge"]["stream"] is False
    assert recu["charge"]["messages"] == [
        {"role": "system", "content": "C"},
        {"role": "user", "content": "Q"},
    ]


def test_jetons_absents_donnent_none(monkeypatch):
    monkeypatch.setattr(llm, "_post_json", _faux_post({"message": {"content": "ok"}}))
    r = OllamaLLM(model="m").generate("c", "q")
    assert r["tokens_in"] is None and r["tokens_out"] is None


def test_reponse_sans_message_est_une_erreur(monkeypatch):
    monkeypatch.setattr(llm, "_post_json", _faux_post({"error": "model not found"}))
    with pytest.raises(LlmError):
        OllamaLLM(model="m").generate("c", "q")


def test_le_modele_vient_du_reglage(monkeypatch):
    monkeypatch.setenv("LLM_LOCAL_MODEL", "autre-modele")
    assert OllamaLLM().model == "autre-modele"
    monkeypatch.delenv("LLM_LOCAL_MODEL")
    assert OllamaLLM().model == llm.MODELE_LOCAL_DEFAUT


def test_make_llm_par_defaut_et_type_inconnu(monkeypatch):
    monkeypatch.delenv("LLM_KIND", raising=False)
    assert isinstance(make_llm(), OllamaLLM)
    with pytest.raises(LlmError):
        make_llm("inconnu")


def test_serveur_injoignable_devient_llmerror(monkeypatch):
    class Ouvreur:
        def open(self, requete, timeout=None):
            raise urllib.error.URLError("refuse")

    monkeypatch.setattr(llm.urllib.request, "build_opener", lambda *a: Ouvreur())
    with pytest.raises(LlmError):
        OllamaLLM(model="m").generate("c", "q")


def test_appel_reel_vers_un_faux_serveur_local():
    """Vrai chemin reseau (urllib) contre un petit serveur local qui imite Ollama."""
    vus: dict = {}

    class Gestionnaire(BaseHTTPRequestHandler):
        def do_POST(self):
            longueur = int(self.headers["Content-Length"])
            vus["chemin"] = self.path
            vus["charge"] = json.loads(self.rfile.read(longueur))
            corps = json.dumps(REPONSE_OLLAMA).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def log_message(self, *args):
            pass

    serveur = HTTPServer(("127.0.0.1", 0), Gestionnaire)
    fil = threading.Thread(target=serveur.serve_forever, daemon=True)
    fil.start()
    try:
        adresse = f"http://127.0.0.1:{serveur.server_address[1]}"
        r = OllamaLLM(model="m", base_url=adresse, delai_s=10).generate("c", "q")
    finally:
        serveur.shutdown()
        serveur.server_close()
    assert vus["chemin"] == "/api/chat"
    assert r["text"] == "Bonjour" and r["tokens_out"] == 16


# ---------------------------------------------------------------- version API

CLE = "cle-de-test-0123456789"
REPONSE_API = {
    "choices": [{"message": {"role": "assistant", "content": "Bonjour"}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
}


@pytest.fixture
def api_env(monkeypatch):
    """Reglages propres : une cle de test, aucun prix, aucun effort de raisonnement."""
    monkeypatch.setenv("LLM_API_KEY", CLE)
    for nom in (
        "LLM_API_MODEL",
        "LLM_API_URL",
        "LLM_API_PRICE_IN_EUR_PER_MTOK",
        "LLM_API_PRICE_OUT_EUR_PER_MTOK",
        "LLM_API_REASONING_EFFORT",
        "LLM_API_MIN_INTERVAL_S",
    ):
        monkeypatch.delenv(nom, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def test_api_forme_requete_et_cle_dans_l_entete(monkeypatch, api_env):
    recu: dict = {}
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_API, recu))
    r = ApiLLM(model="m", base_url="http://x:1/v1/").generate("C", "Q")
    attendu = {"text", "latency_s", "tokens_in", "tokens_out", "cost_eur", "model", "tronquee"}
    assert set(r) == attendu
    assert (r["text"], r["tokens_in"], r["tokens_out"], r["cost_eur"]) == (
        "Bonjour",
        1000,
        500,
        0.0,
    )
    assert recu["url"] == "http://x:1/v1/chat/completions"
    assert recu["entetes"] == {"Authorization": f"Bearer {CLE}"}
    assert recu["sans_proxy"] is False
    assert recu["charge"]["model"] == "m"
    assert "reasoning_effort" not in recu["charge"]
    assert recu["charge"]["messages"] == [
        {"role": "system", "content": "C"},
        {"role": "user", "content": "Q"},
    ]


def test_api_sans_cle_est_une_erreur_claire(monkeypatch, api_env):
    monkeypatch.delenv("LLM_API_KEY")
    with pytest.raises(LlmError, match="LLM_API_KEY"):
        ApiLLM(model="m").generate("c", "q")


def test_api_cout_calcule_a_partir_des_jetons(monkeypatch, api_env):
    monkeypatch.setenv("LLM_API_PRICE_IN_EUR_PER_MTOK", "0,15")
    monkeypatch.setenv("LLM_API_PRICE_OUT_EUR_PER_MTOK", "0.60")
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_API))
    r = ApiLLM(model="m").generate("c", "q")
    assert r["cost_eur"] == pytest.approx((1000 * 0.15 + 500 * 0.60) / 1_000_000)


def test_api_cout_inconnu_si_prix_donnes_mais_jetons_absents(monkeypatch, api_env):
    monkeypatch.setenv("LLM_API_PRICE_IN_EUR_PER_MTOK", "0.15")
    monkeypatch.setattr(llm, "_post_json", _faux_post({"choices": REPONSE_API["choices"]}))
    r = ApiLLM(model="m").generate("c", "q")
    assert r["cost_eur"] is None and r["tokens_in"] is None


def test_api_prix_non_numerique_est_une_erreur(monkeypatch, api_env):
    monkeypatch.setenv("LLM_API_PRICE_IN_EUR_PER_MTOK", "gratuit")
    with pytest.raises(LlmError, match="LLM_API_PRICE_IN_EUR_PER_MTOK"):
        ApiLLM(model="m")


def test_api_effort_de_raisonnement_envoye_seulement_si_demande(monkeypatch, api_env):
    recu: dict = {}
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_API, recu))
    ApiLLM(model="m", reasoning_effort="low").generate("c", "q")
    assert recu["charge"]["reasoning_effort"] == "low"
    monkeypatch.setenv("LLM_API_REASONING_EFFORT", "high")
    ApiLLM(model="m").generate("c", "q")
    assert recu["charge"]["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    "reponse",
    [
        {"choices": []},
        {"error": {"message": "x"}},
        {"choices": [{"message": {"content": None}}]},
    ],
)
def test_api_reponse_sans_texte_est_une_erreur(monkeypatch, api_env, reponse):
    monkeypatch.setattr(llm, "_post_json", _faux_post(reponse))
    with pytest.raises(LlmError):
        ApiLLM(model="m").generate("c", "q")


def test_make_llm_api(api_env):
    assert isinstance(make_llm("api"), ApiLLM)


@contextmanager
def _serveur(statut=200, corps=None, entetes_reponse=None, vus=None):
    """Petit serveur local qui imite une API de type OpenAI (ou un refus)."""

    class Gestionnaire(BaseHTTPRequestHandler):
        def do_POST(self):
            longueur = int(self.headers["Content-Length"])
            requete = self.rfile.read(longueur)  # toujours lire : sinon Windows coupe la connexion
            if vus is not None:
                vus["chemin"] = self.path
                vus["autorisation"] = self.headers.get("Authorization")
                vus["charge"] = json.loads(requete)
            envoi = corps if corps is not None else json.dumps(REPONSE_API)
            envoi = envoi.replace("{AUTORISATION}", self.headers.get("Authorization", ""))
            octets = envoi.encode("utf-8")
            self.send_response(statut)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(octets)))
            for nom, valeur in (entetes_reponse or {}).items():
                self.send_header(nom, valeur)
            self.end_headers()
            self.wfile.write(octets)

        def log_message(self, *args):
            pass

    serveur = HTTPServer(("127.0.0.1", 0), Gestionnaire)
    fil = threading.Thread(target=serveur.serve_forever, daemon=True)
    fil.start()
    try:
        yield f"http://127.0.0.1:{serveur.server_address[1]}/v1"
    finally:
        serveur.shutdown()
        serveur.server_close()


def test_api_appel_reel_vers_un_faux_serveur_local(api_env):
    vus: dict = {}
    with _serveur(vus=vus) as adresse:
        r = ApiLLM(model="m", base_url=adresse, delai_s=10).generate("c", "q")
    assert vus["chemin"] == "/v1/chat/completions"
    assert vus["autorisation"] == f"Bearer {CLE}"
    assert r["text"] == "Bonjour" and r["tokens_out"] == 500


def test_api_la_cle_n_apparait_jamais_dans_une_erreur(api_env):
    corps = json.dumps({"error": {"message": "cle invalide : {AUTORISATION}"}})
    with _serveur(statut=401, corps=corps) as adresse, pytest.raises(LlmError) as erreur:
        ApiLLM(model="m", base_url=adresse, delai_s=10).generate("c", "q")
    message = str(erreur.value)
    assert "401" in message
    assert CLE not in message


def test_api_quota_depasse_indique_le_delai_d_attente(api_env):
    serveur = _serveur(statut=429, corps="{}", entetes_reponse={"Retry-After": "7"})
    with serveur as adresse, pytest.raises(LlmError, match=r"429.*7 s"):
        ApiLLM(model="m", base_url=adresse, delai_s=10).generate("c", "q")


def test_la_limite_de_longueur_est_envoyee_a_ollama(monkeypatch):
    recu: dict = {}
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_OLLAMA, recu))
    OllamaLLM(model="m").generate("consigne", "question")
    assert recu["charge"]["options"]["num_predict"] == llm.MAX_TOKENS_DEFAUT


def test_une_reponse_coupee_par_la_limite_est_signalee(monkeypatch):
    coupee = {**REPONSE_OLLAMA, "done_reason": "length"}
    monkeypatch.setattr(llm, "_post_json", _faux_post(coupee))
    assert OllamaLLM(model="m").generate("c", "q")["tronquee"] is True


def test_une_reponse_terminee_normalement_n_est_pas_signalee(monkeypatch):
    finie = {**REPONSE_OLLAMA, "done_reason": "stop"}
    monkeypatch.setattr(llm, "_post_json", _faux_post(finie))
    assert OllamaLLM(model="m").generate("c", "q")["tronquee"] is False


# ------------------------------------------- API : plafond, coupure, pause (ADR 0011)


def test_api_envoie_le_plafond_de_jetons(monkeypatch, api_env):
    recu: dict = {}
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_API, recu))
    ApiLLM(model="m").generate("c", "q")
    assert recu["charge"]["max_tokens"] == llm.MAX_TOKENS_DEFAUT == 512


@pytest.mark.parametrize(("fin", "attendu"), [("length", True), ("stop", False), (None, False)])
def test_api_signale_une_reponse_coupee(monkeypatch, api_env, fin, attendu):
    choix = {"message": {"content": "Bonjour"}}
    if fin is not None:
        choix["finish_reason"] = fin
    monkeypatch.setattr(llm, "_post_json", _faux_post({**REPONSE_API, "choices": [choix]}))
    assert ApiLLM(model="m").generate("c", "q")["tronquee"] is attendu


def test_api_raisonnement_qui_consomme_tout_est_note_sans_erreur(monkeypatch, api_env):
    vide = {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    monkeypatch.setattr(llm, "_post_json", _faux_post(vide))
    r = ApiLLM(model="m").generate("c", "q")
    assert r["text"] == "" and r["tronquee"] is True


def test_api_pause_entre_deux_appels(monkeypatch, api_env):
    attentes: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", attentes.append)
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_API))
    api = ApiLLM(model="m", pause_min_s=15.0)
    api.generate("c", "q")
    assert attentes == []  # premier appel : aucune attente
    api.generate("c", "q")
    assert len(attentes) == 1 and 14.0 < attentes[0] <= 15.0


def test_api_sans_pause_si_le_delai_est_zero(monkeypatch, api_env):
    attentes: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", attentes.append)
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_API))
    api = ApiLLM(model="m", pause_min_s=0)
    api.generate("c", "q")
    api.generate("c", "q")
    assert attentes == []


def test_api_pause_par_defaut_et_reglage(monkeypatch, api_env):
    assert ApiLLM(model="m").pause_min_s == llm.PAUSE_API_DEFAUT_S == 15.0
    monkeypatch.setenv("LLM_API_MIN_INTERVAL_S", "3")
    assert ApiLLM(model="m").pause_min_s == 3.0
