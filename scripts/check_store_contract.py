"""Test de contrat de P1.4 : LangChain + Chroma doivent retrouver les resultats de P1.3.

Regle de reussite, ecrite avant la mesure :
- Hit Rate@5 fiche et Hit Rate@5 section de Chroma = ceux de P1.3 (fichier de reference) ;
- MRR fiche de Chroma a moins de 0,01 de celui de P1.3.
Les similarites de vecteurs et la comparaison des top5 sont rapportees pour comprendre
un ecart eventuel ; elles ne decident pas du verdict.

Pre-requis : python scripts/index_corpus.py (l'index doit exister).
Usage : python scripts/check_store_contract.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai import store  # noqa: E402
from agrilens.genai.benchmark import K, run_benchmark  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.embeddings import MODELS, encode_documents, load_model  # noqa: E402
from agrilens.genai.retrieval_metrics import (  # noqa: E402
    hit_at_k_fiche,
    hit_at_k_section,
    reciprocal_rank_fiche,
)

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
VALIDATION = RACINE / "07_rag_genai" / "eval" / "validation_v2.json"
REFERENCE = RACINE / "07_rag_genai" / "eval" / "embedding_benchmark" / "gte-base_run1.json"
SORTIE = RACINE / "07_rag_genai" / "eval" / "store_contract_p1_4.json"
MODELE = "gte-base"
TOLERANCE_MRR = 0.01


def similarites_vecteurs(base, chunks, vecteurs_p13: np.ndarray) -> np.ndarray:
    """Cosinus entre le vecteur de P1.3 et celui stocke dans Chroma, passage par passage."""
    stocke = base.get(ids=[c.chunk_id for c in chunks], include=["embeddings"])
    par_id = dict(
        zip(stocke["ids"], np.asarray(stocke["embeddings"], dtype=np.float32), strict=True)
    )
    langchain = np.stack([par_id[c.chunk_id] for c in chunks])
    num = np.sum(vecteurs_p13 * langchain, axis=1)
    den = np.linalg.norm(vecteurs_p13, axis=1) * np.linalg.norm(langchain, axis=1)
    return num / den


def mesures_chroma(base, questions, n_passages: int) -> list[dict]:
    """Pour chaque question avec reponse : classement complet rendu par Chroma."""
    lignes = []
    for q in questions:
        hits = store.search(base, q["question"], k=n_passages)
        classement = [(h.doc_id, h.section) for h in hits]
        fiches, sections = q["fiches_attendues"], q["sections_attendues"]
        lignes.append(
            {
                "id": q["id"],
                "hit_fiche": hit_at_k_fiche(classement, fiches, K),
                "hit_section": hit_at_k_section(classement, fiches, sections, K),
                "rr": reciprocal_rank_fiche(classement, fiches),
                "top5": [f"{d}|{s}" for d, s in classement[:K]],
            }
        )
    return lignes


def main() -> int:
    spec = MODELS[MODELE]
    chunks = chunk_corpus(CORPUS)
    toutes = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    questions = [q for q in toutes if q["answerable"]]
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    ref_resume = reference["summary"]
    ref_top5 = {ligne["id"]: ligne["top5"] for ligne in reference["per_question"]}
    n = len(questions)

    print(f"{len(chunks)} passages, {n} questions avec reponse")
    embeddings = store.build_embeddings(spec)
    base = store.open_store(embeddings, INDEX)
    stockes = store.count_chunks(base)
    print(f"passages dans l'index : {stockes}")
    if stockes != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1

    # 1. Vecteurs : notre encodage de P1.3 contre ceux de LangChain stockes dans Chroma
    modele = load_model(spec)
    vecteurs_p13 = encode_documents(modele, spec, [c.texte for c in chunks], store.TAILLE_LOT)
    cos = similarites_vecteurs(base, chunks, vecteurs_p13)
    print("\n[1] Vecteurs : P1.3 contre LangChain, passage par passage")
    print(f"    cosinus min {cos.min():.6f} | moyen {cos.mean():.6f} | max {cos.max():.6f}")
    print(f"    passages avec cosinus < 0.9999 : {int((cos < 0.9999).sum())} sur {len(cos)}")

    # 2. Memes metriques que P1.3, avec l'encodage de LangChain (calcul numpy)
    mesure = run_benchmark(
        chunks,
        questions,
        encode_documents=lambda t: np.asarray(embeddings.embed_documents(t), dtype=np.float32),
        encode_query=lambda q: np.asarray(embeddings.embed_query(q), dtype=np.float32),
        n_index_runs=1,
        n_warmup=1,
    )["summary"]
    print("\n[2] Encodage LangChain, classement par calcul numpy (memes metriques que P1.3)")
    print(
        f"    fiche {mesure['hit_fiche']}/{n} | section {mesure['hit_section']}/{n}"
        f" | MRR {mesure['mrr_fiche']:.3f}"
    )

    # 3. Chroma : la vraie base, sur chaque question
    lignes = mesures_chroma(base, questions, len(chunks))
    hit_fiche = sum(ligne["hit_fiche"] for ligne in lignes)
    hit_section = sum(ligne["hit_section"] for ligne in lignes)
    mrr = sum(ligne["rr"] for ligne in lignes) / n
    memes_listes = sum(ligne["top5"] == ref_top5[ligne["id"]] for ligne in lignes)
    memes_ensembles = sum(set(ligne["top5"]) == set(ref_top5[ligne["id"]]) for ligne in lignes)
    differentes = [ligne["id"] for ligne in lignes if ligne["top5"] != ref_top5[ligne["id"]]]
    print("\n[3] Chroma (la vraie base)")
    print(f"    fiche {hit_fiche}/{n} | section {hit_section}/{n} | MRR {mrr:.3f}")
    print(f"    top5 identique a P1.3 (meme ordre) : {memes_listes}/{n}")
    print(f"    top5 avec les memes passages (ordre libre) : {memes_ensembles}/{n}")
    if differentes:
        print(f"    questions au top5 different : {', '.join(map(str, differentes))}")

    # Verdict, selon la regle ecrite en tete de fichier
    ok_fiche = hit_fiche == ref_resume["hit_fiche"]
    ok_section = hit_section == ref_resume["hit_section"]
    ok_mrr = abs(mrr - ref_resume["mrr_fiche"]) < TOLERANCE_MRR
    print(
        "\nREFERENCE P1.3 : "
        f"fiche {ref_resume['hit_fiche']}/{n} | section {ref_resume['hit_section']}/{n}"
        f" | MRR {ref_resume['mrr_fiche']:.3f}"
    )
    print(
        f"fiche egale : {ok_fiche} | section egale : {ok_section} | MRR a moins de "
        f"{TOLERANCE_MRR} : {ok_mrr}"
    )
    verdict = ok_fiche and ok_section and ok_mrr
    print("VERDICT : CONTRAT TENU" if verdict else "VERDICT : CONTRAT NON TENU")

    SORTIE.write_text(
        json.dumps(
            {
                "verdict": "tenu" if verdict else "non tenu",
                "n_questions": n,
                "reference_p1_3": {
                    "hit_fiche": ref_resume["hit_fiche"],
                    "hit_section": ref_resume["hit_section"],
                    "mrr_fiche": ref_resume["mrr_fiche"],
                },
                "chroma": {"hit_fiche": hit_fiche, "hit_section": hit_section, "mrr_fiche": mrr},
                "langchain_numpy": {
                    "hit_fiche": mesure["hit_fiche"],
                    "hit_section": mesure["hit_section"],
                    "mrr_fiche": mesure["mrr_fiche"],
                },
                "cosinus_vecteurs": {
                    "min": float(cos.min()),
                    "moyen": float(cos.mean()),
                    "max": float(cos.max()),
                    "n_sous_0_9999": int((cos < 0.9999).sum()),
                },
                "top5": {
                    "meme_ordre": memes_listes,
                    "memes_passages": memes_ensembles,
                    "questions_differentes": differentes,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultat ecrit dans {SORTIE.relative_to(RACINE)}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
