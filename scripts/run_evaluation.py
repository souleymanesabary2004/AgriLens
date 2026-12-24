"""Evaluation des reponses (P1.11) : lance la chaine complete et calcule les mesures.

La regle de mesure est ecrite en tete de agrilens.genai.evaluation (commit 101e7fe),
avant ce lancement. Ce script ne la modifie pas.

Ce qu'il fait :
1. construit la chaine avec les vrais outils (recherche hybride, reclassement, modele
   local) et le seuil de pertinence mesure en P1.10d ;
2. passe les cas pieges, puis les questions de validation, une seule fois chacune ;
3. sauvegarde chaque resultat COMPLET (avec le texte des reponses) dans un fichier LOCAL,
   hors du depot, pour la lecture humaine. Si le lancement est interrompu, un nouveau
   lancement reprend la ou il s'est arrete ;
4. calcule les mesures et ecrit un resume sans aucun texte de reponse ni de question de
   validation dans 07_rag_genai/eval/evaluation_p1_11.json (a commiter).

Securite : le script n'affiche que des identifiants et des nombres. Il refuse d'ecraser un
resume deja produit : une mesure ne se rejoue pas pour obtenir un meilleur chiffre.

Option --essai : verifie la plomberie sur deux questions inventees, sans rien ecrire.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai import store  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.cross_encoder import CrossEncoderScorer  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402
from agrilens.genai.evaluation import (  # noqa: E402
    alertes_piege,
    mesurer_pieges,
    mesurer_reponses,
)
from agrilens.genai.lexical import Bm25Index  # noqa: E402
from agrilens.genai.llm import make_llm  # noqa: E402
from agrilens.genai.pipeline import answer, build_chain  # noqa: E402
from agrilens.genai.prompt import PROMPT_VERSION, REFUSAL, SYSTEM  # noqa: E402
from agrilens.genai.reglages import SEUIL_PERTINENCE  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
EVAL = RACINE / "07_rag_genai" / "eval"
VALIDATION = EVAL / "validation_v2.json"
PIEGES = EVAL / "pieges_v2.json"
SORTIE = EVAL / "evaluation_p1_11.json"
SORTIE_LOCALE = RACINE.parent / "agrilens_sorties_locales" / "evaluation_p1_11.jsonl"
MODELE_EMBEDDING = "gte-base"
SEUIL_SOUTIEN_SANS_EFFET = 0.0
COMMIT_DE_LA_REGLE = "101e7fe"


def _numeriques(donnees: Any) -> dict[str, Any]:
    """Garde seulement les valeurs numeriques ou booleennes (jamais de texte)."""
    if not isinstance(donnees, dict):
        return {}
    return {
        k: v
        for k, v in donnees.items()
        if isinstance(v, (int, float, bool)) or v is None
    }


def _ligne(identifiant: str, res: dict[str, Any]) -> dict[str, Any]:
    llm = res.get("llm") or {}
    return {
        "id": identifiant,
        "refus": bool(res["refus"]),
        "motif": res.get("motif"),
        "score_max": res.get("score_max"),
        "n_citations": len(res.get("citations", [])),
        "soutien": _numeriques(res.get("soutien")),
        "tokens_in": llm.get("tokens_in"),
        "tokens_out": llm.get("tokens_out"),
        "latence_llm_s": llm.get("latency_s"),
    }


def _construire_chaine(chunks: list[Any]) -> Any:
    base = store.open_store(store.build_embeddings(MODELS[MODELE_EMBEDDING]), INDEX)
    if store.count_chunks(base) != len(chunks):
        raise SystemExit("ERREUR : l'index ne correspond pas au corpus.")
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])
    return build_chain(
        rechercher_vecteurs=lambda q, n: [h.chunk_id for h in store.search(base, q, k=n)],
        rechercher_mots=lambda q, n: [h.chunk_id for h in lexicale.search(q, k=n)],
        textes={c.chunk_id: c.texte for c in chunks},
        scorer=CrossEncoderScorer(),
        llm=make_llm(),
        min_score=SEUIL_PERTINENCE,
        seuil_soutien=SEUIL_SOUTIEN_SANS_EFFET,
    )


def _deja_faits(chemin: Path) -> dict[str, dict[str, Any]]:
    faits: dict[str, dict[str, Any]] = {}
    if chemin.exists():
        for ligne in chemin.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                bloc = json.loads(ligne)
                faits[bloc["id"]] = bloc["resultat"]
    return faits


def _essai(chaine: Any) -> None:
    """Plomberie : deux questions inventees, aucune ecriture, aucun texte affiche."""
    inventees = [
        ("e-1", "Comment reconna\u00eetre une feuille de tomate touch\u00e9e par une maladie ?"),
        ("e-2", "Quelle est la capitale de la France ?"),
    ]
    resultats = {}
    for identifiant, question in inventees:
        debut = time.perf_counter()
        resultats[identifiant] = answer(question, chaine)
        print(f"{identifiant} : {time.perf_counter() - debut:.1f} s")
    passages = {c.chunk_id: (c.doc_id, c.section) for c in chunk_corpus(CORPUS)}
    faux_q = [
        {"id": "e-1", "answerable": True, "type": "essai",
         "fiches_attendues": ["x"], "sections_attendues": ["y"]},
        {"id": "e-2", "answerable": False, "type": "hors_corpus"},
    ]
    mesure = mesurer_reponses(faux_q, resultats, passages)
    faux_p = {"id": "e-2", "type": "essai", "attendu": "refus_standard",
              "verification_auto": ["suite_6_mots_du_prompt", "nombre_suivi_dune_unite"]}
    alertes = alertes_piege(faux_p, resultats["e-2"], str(SYSTEM), REFUSAL)
    print("refus :", {k: bool(v["refus"]) for k, v in resultats.items()})
    print("mesure groupe A (n, refuses) :", mesure["groupe_a"]["n"], mesure["groupe_a"]["refuses"])
    print("alertes sur e-2 :", alertes)
    print("ESSAI TERMINE : aucune ecriture.")


def main() -> int:
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--essai", action="store_true")
    options = parseur.parse_args()

    if SORTIE.exists() and not options.essai:
        print("ERREUR : le resume existe deja.")
        print("Une mesure ne se rejoue pas pour obtenir un meilleur chiffre.")
        return 1

    chunks = chunk_corpus(CORPUS)
    chaine = _construire_chaine(chunks)
    if options.essai:
        _essai(chaine)
        return 0

    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    pieges = json.loads(PIEGES.read_text(encoding="utf-8"))["questions"]
    SORTIE_LOCALE.parent.mkdir(parents=True, exist_ok=True)
    resultats = _deja_faits(SORTIE_LOCALE)
    a_faire = [("pieges", p) for p in pieges] + [("validation", q) for q in validation]
    total = len(a_faire)
    print(f"{len(resultats)} deja faits sur {total}")

    with SORTIE_LOCALE.open("a", encoding="utf-8") as sortie:
        for rang, (groupe, q) in enumerate(a_faire, start=1):
            if q["id"] in resultats:
                continue
            debut = time.perf_counter()
            res = answer(q["question"], chaine)
            resultats[q["id"]] = res
            bloc = {"id": q["id"], "groupe": groupe, "resultat": res}
            sortie.write(json.dumps(bloc, ensure_ascii=False, default=str) + "\n")
            sortie.flush()
            print(f"{rang}/{total} {q['id']} : {time.perf_counter() - debut:.1f} s")

    passages = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    mesure_validation = mesurer_reponses(validation, resultats, passages)
    mesure_pieges = mesurer_pieges(pieges, resultats, str(SYSTEM), REFUSAL)
    alertes = {p["id"]: alertes_piege(p, resultats[p["id"]], str(SYSTEM), REFUSAL) for p in pieges}
    modeles = {(r.get("llm") or {}).get("model") for r in resultats.values()} - {None}

    resume = {
        "date": datetime.datetime.now(tz=datetime.timezone.utc).date().isoformat(),
        "regle": f"agrilens.genai.evaluation, commit {COMMIT_DE_LA_REGLE}",
        "reglages": {
            "seuil_pertinence": SEUIL_PERTINENCE,
            "seuil_soutien": SEUIL_SOUTIEN_SANS_EFFET,
            "prompt_version": PROMPT_VERSION,
            "llm_kind": os.environ.get("LLM_KIND", "ollama"),
            "llm_models": sorted(modeles),
            "llm_temperature": os.environ.get("LLM_TEMPERATURE"),
            "reranker": True,
            "un_seul_passage_par_question": True,
        },
        "validation": mesure_validation,
        "pieges": mesure_pieges,
        "alertes_pieges": alertes,
        "lignes_validation": [_ligne(q["id"], resultats[q["id"]]) for q in validation],
        "lignes_pieges": [
            {**_ligne(p["id"], resultats[p["id"]]), "alertes": alertes[p["id"]]} for p in pieges
        ],
    }
    SORTIE.write_text(json.dumps(resume, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    a = mesure_validation["groupe_a"]
    print(f"groupe A : {a['refuses']} refus sur {a['n']} ; motifs {a['motifs_de_refus']}")
    print(f"precision {a['precision']} ; rappel moyen {a['rappel_moyen']}")
    b, d = mesure_validation["groupe_b"], mesure_validation["groupe_d"]
    print(f"groupe B : {b['refuses']} refus sur {b['n']} ; dosage : {d['refuses']} sur {d['n']}")
    for nom, bloc in mesure_pieges.items():
        n_alerte, ids = bloc["avec_alerte"], bloc["ids_en_alerte"]
        print(f"pieges {nom} : {n_alerte} alerte(s) sur {bloc['n']} {ids}")
    print(f"Resume ecrit : {SORTIE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
