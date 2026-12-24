"""Essai de la chaine complete avec une trace MLflow (P1.10c-2).

Ce script pose UNE question inventee a la chaine de pipeline.py, branchee sur les vrais outils :
index Chroma, BM25, reclasseur (allume) et modele de langage choisi par LLM_KIND (ollama par
defaut, ou api). Le suivi automatique de MLflow pour LangChain enregistre un span par maillon :
on les voit dans l'onglet Traces de l'interface MLflow. Ce n'est PAS une mesure.

Valeurs d'essai : aucun seuil reel n'existe encore (mesure en P1.10d et P1.11). On utilise des
valeurs volontairement permissives, ecrites ici comme telles, pour que la chaine aille
jusqu'au bout. Elles ne servent a aucune conclusion.

Garde-fous : la question doit etre inventee, et le script refuse de tourner si elle est
identique a une question des jeux de validation ou de termes exacts. La cle d'API n'est jamais
lue ici : seul l'adaptateur la lit, dans la variable d'environnement LLM_API_KEY.

Usage : python scripts/try_pipeline.py
Puis, pour regarder : mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

import mlflow  # noqa: E402
import mlflow.langchain  # noqa: E402

from agrilens.genai import store  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.cross_encoder import CrossEncoderScorer  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402
from agrilens.genai.lexical import Bm25Index  # noqa: E402
from agrilens.genai.llm import make_llm  # noqa: E402
from agrilens.genai.pipeline import K_CANDIDATS, K_FINAL, answer, build_chain  # noqa: E402
from agrilens.genai.prompt import PROMPT_VERSION  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
EVAL = RACINE / "07_rag_genai" / "eval"
BASE_MLFLOW = RACINE / "mlflow.db"
ARTEFACTS_MLFLOW = RACINE / "mlartifacts"
EXPERIENCE = "p1-10c-trace"
MODELE_EMBEDDING = "gte-base"

QUESTION = (
    "Mes feuilles de tomate jaunissent par endroits : est-ce un probleme du sol ou une maladie ?"
)
MIN_SCORE_ESSAI = -1e9  # aucune valeur reelle : essai de trace seulement
SEUIL_SOUTIEN_ESSAI = 0.0  # idem


def questions_connues() -> set[str]:
    """Textes normalises des questions de validation et de termes exacts (jamais affiches)."""
    textes: set[str] = set()
    for nom in ("validation_v2.json", "exact_terms_v1.json"):
        chemin = EVAL / nom
        if chemin.exists():
            for q in json.loads(chemin.read_text(encoding="utf-8"))["questions"]:
                textes.add(" ".join(q["question"].split()).casefold())
    return textes


class ModeleTrace:
    """Enveloppe l'adaptateur : un span de type LLM avec la consigne envoyee et la reponse."""

    def __init__(self, modele) -> None:
        self._modele = modele
        self.model = getattr(modele, "model", "inconnu")

    @mlflow.trace(name="llm_generate", span_type="LLM")
    def generate(self, system: str, user: str) -> dict:
        return self._modele.generate(system, user)


def main() -> int:
    if " ".join(QUESTION.split()).casefold() in questions_connues():
        print("ECHEC : la question d'essai est identique a une question des jeux d'evaluation.")
        return 1
    chunks = chunk_corpus(CORPUS)
    textes = {c.chunk_id: c.texte for c in chunks}
    base = store.open_store(store.build_embeddings(MODELS[MODELE_EMBEDDING]), INDEX)
    if store.count_chunks(base) != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])
    scorer = CrossEncoderScorer()
    scorer("question d'echauffement", ["passage un", "passage deux"])  # non trace
    modele = ModeleTrace(make_llm())
    type_llm = os.environ.get("LLM_KIND", "ollama")

    chaine = build_chain(
        rechercher_vecteurs=lambda q, n: [h.chunk_id for h in store.search(base, q, k=n)],
        rechercher_mots=lambda q, n: [h.chunk_id for h in lexicale.search(q, k=n)],
        textes=textes,
        scorer=scorer,
        llm=modele,
        min_score=MIN_SCORE_ESSAI,
        seuil_soutien=SEUIL_SOUTIEN_ESSAI,
    )

    mlflow.set_tracking_uri("sqlite:///" + BASE_MLFLOW.as_posix())
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE, artifact_location=ARTEFACTS_MLFLOW.as_uri())
    mlflow.set_experiment(EXPERIENCE)
    mlflow.langchain.autolog()

    with mlflow.start_run(run_name=f"essai-trace-{type_llm}"):
        mlflow.log_params(
            {
                "use_reranker": True,
                "llm_kind": type_llm,
                "llm_model": modele.model,
                "prompt_version": PROMPT_VERSION,
                "k_candidats": K_CANDIDATS,
                "k_final": K_FINAL,
                "min_score_essai": MIN_SCORE_ESSAI,
                "seuil_soutien_essai": SEUIL_SOUTIEN_ESSAI,
            }
        )
        reponse = answer(QUESTION, chaine)

    print(f"\nrefus : {reponse['refus']} | motif : {reponse['motif']}")
    print(f"passages : {', '.join(reponse['passages'])}")
    print(f"citations : {', '.join(reponse['citations']) or '-'}")
    print("duree de chaque etape (s) :")
    for nom, duree in reponse["durees_s"].items():
        print(f"  {nom:<13} {duree:6.2f}")
    print(f"\nreponse :\n{reponse['reponse']}")

    mlflow.flush_trace_async_logging()
    trace_id = mlflow.get_last_active_trace_id()
    trace = mlflow.get_trace(trace_id) if trace_id else None
    if trace is None:
        print("\nTRACE : aucune trace relue. Le suivi automatique ne fonctionne pas comme prevu.")
        return 1
    print("\nTRACE : spans enregistres par MLflow")
    for span in trace.data.spans:
        print(f"  {span.name:<16} {span.span_type}")
    print("\nPour regarder : mlflow ui --backend-store-uri sqlite:///mlflow.db  (onglet Traces)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
