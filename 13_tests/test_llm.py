"""Tests de l'adaptateur de modeles : aucun vrai modele, aucun acces a Internet."""

import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agrilens.genai import llm
from agrilens.genai.llm import LlmError, OllamaLLM, make_llm

REPONSE_OLLAMA = {
    "message": {"role": "assistant", "content": "Bonjour"},
    "prompt_eval_count": 13,
    "eval_count": 16,
}


def _faux_post(reponse, recu=None):
    def faux(url, charge, entetes=None, delai_s=0, sans_proxy=False):
        if recu is not None:
            recu.update({"url": url, "charge": charge, "sans_proxy": sans_proxy})
        return reponse

    return faux


def test_generate_renvoie_la_forme_attendue(monkeypatch):
    monkeypatch.setattr(llm, "_post_json", _faux_post(REPONSE_OLLAMA))
    r = OllamaLLM(model="m").generate("consigne", "question")
    assert set(r) == {"text", "latency_s", "tokens_in", "tokens_out", "cost_eur", "model"}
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
