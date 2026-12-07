"""Coeur du benchmark des modeles d'embeddings (protocole de l'ADR 0002).

Ce module ne charge aucun modele : il recoit deux fonctions d'encodage et fait les mesures.
Il est donc testable avec de faux encodeurs, y compris dans la CI.
"""

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np

from agrilens.genai.retrieval_metrics import (
    hit_at_k_fiche,
    hit_at_k_section,
    rank_by_score,
    reciprocal_rank_fiche,
    sign_test_p_value,
)

if TYPE_CHECKING:
    from agrilens.genai.chunking import Chunk

K = 5  # nombre de passages gardes pour le Hit Rate (ADR 0002)
SEUIL_P = 0.05  # en dessous, l'ecart avec le meilleur modele est considere demontre


def run_benchmark(
    chunks: "Sequence[Chunk]",
    questions: Sequence[dict[str, Any]],
    encode_documents: Callable[[list[str]], np.ndarray],
    encode_query: Callable[[str], np.ndarray],
    timer: Callable[[], float] = time.perf_counter,
    n_index_runs: int = 3,
    n_warmup: int = 3,
) -> dict[str, Any]:
    """Mesure un modele sur les questions avec reponse.

    encode_documents(textes) -> tableau (n_passages, dimensions), vecteurs normalises.
    encode_query(question) -> vecteur (dimensions,), normalise.
    """
    en_perimetre = [q for q in questions if q["answerable"]]
    if not en_perimetre:
        raise ValueError("aucune question avec reponse a evaluer")

    textes = [c.texte for c in chunks]
    passages = [(c.doc_id, c.section) for c in chunks]

    # Indexation : on retient la mediane de n_index_runs essais, et les vecteurs du premier
    temps_indexation: list[float] = []
    vecteurs_docs: np.ndarray | None = None
    for _ in range(n_index_runs):
        debut = timer()
        vecteurs = encode_documents(textes)
        temps_indexation.append(timer() - debut)
        if vecteurs_docs is None:
            vecteurs_docs = vecteurs
    assert vecteurs_docs is not None

    # Echauffement : le premier appel d'un modele est plus lent, on ne le chronometre pas
    for q in en_perimetre[:n_warmup]:
        encode_query(q["question"])

    lignes: list[dict[str, Any]] = []
    for q in en_perimetre:
        debut = timer()
        vecteur_q = encode_query(q["question"])
        latence = timer() - debut

        ordre = rank_by_score(vecteurs_docs @ vecteur_q)
        classement = [passages[i] for i in ordre]
        fiches, sections = q["fiches_attendues"], q["sections_attendues"]
        lignes.append(
            {
                "id": q["id"],
                "type": q["type"],
                "langue": q.get("langue", "fr"),
                "hit_fiche": hit_at_k_fiche(classement, fiches, K),
                "hit_section": hit_at_k_section(classement, fiches, sections, K),
                "rr": reciprocal_rank_fiche(classement, fiches),
                "latence_ms": latence * 1000,
                "top5": [f"{doc_id}|{section}" for doc_id, section in classement[:K]],
            }
        )

    groupes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ligne in lignes:
        groupes[ligne["type"]].append(ligne)
        if ligne["langue"] == "en":
            groupes["english"].append(ligne)

    return {
        "summary": {
            "n_questions": len(lignes),
            "hit_fiche": sum(r["hit_fiche"] for r in lignes),
            "hit_section": sum(r["hit_section"] for r in lignes),
            "mrr_fiche": sum(r["rr"] for r in lignes) / len(lignes),
            "latence_mediane_ms": median(r["latence_ms"] for r in lignes),
            "indexation_mediane_s": median(temps_indexation),
            "dimensions": int(vecteurs_docs.shape[1]),
            "par_groupe": {
                nom: {
                    "n": len(rows),
                    "hit_fiche": sum(r["hit_fiche"] for r in rows),
                    "hit_section": sum(r["hit_section"] for r in rows),
                }
                for nom, rows in sorted(groupes.items())
            },
        },
        "per_question": lignes,
    }


def paired_comparison(hits_a: Sequence[bool], hits_b: Sequence[bool]) -> dict[str, float | int]:
    """Compare deux modeles question par question (memes questions, meme ordre)."""
    if len(hits_a) != len(hits_b):
        raise ValueError("les deux modeles doivent avoir ete mesures sur les memes questions")
    seul_a = sum(a and not b for a, b in zip(hits_a, hits_b, strict=True))
    seul_b = sum(b and not a for a, b in zip(hits_a, hits_b, strict=True))
    return {"seul_a": seul_a, "seul_b": seul_b, "p": sign_test_p_value(seul_a, seul_b)}


def select_finalists(
    hits_by_model: dict[str, Sequence[bool]], seuil_p: float = SEUIL_P
) -> dict[str, Any]:
    """Etape 3 de la regle de l'ADR 0002.

    Le meilleur modele (le plus de reussites ; a egalite, le premier du dictionnaire) est
    finaliste, ainsi que tout modele dont l'ecart avec lui n'est pas demontre (p >= seuil_p).
    """
    if not hits_by_model:
        raise ValueError("aucun modele a comparer")
    compte = {nom: sum(hits) for nom, hits in hits_by_model.items()}
    meilleur = max(compte, key=lambda nom: compte[nom])

    details: dict[str, dict[str, Any]] = {}
    finalistes = [meilleur]
    for nom, hits in hits_by_model.items():
        if nom == meilleur:
            continue
        comparaison = paired_comparison(hits_by_model[meilleur], hits)
        details[nom] = {
            "reussites": compte[nom],
            "seul_meilleur": comparaison["seul_a"],
            "seul_modele": comparaison["seul_b"],
            "p": comparaison["p"],
        }
        if comparaison["p"] >= seuil_p:
            finalistes.append(nom)
    return {"meilleur": meilleur, "finalistes": finalistes, "details": details}
