"""Mesure du seuil de pertinence sur nos propres notes de reclasseur (P1.10d).

REGLE, ECRITE ET COMMITEE AVANT LA MESURE (24 decembre 2026)

Ce qu'on mesure : pour chacune des 66 questions de validation
(07_rag_genai/eval/validation_v2.json), la meilleure note du reclasseur parmi les 5 passages
retenus, telle que la calcule la chaine de pipeline.py (vrais outils : index Chroma, BM25,
reclasseur allume). Aucun vrai modele de langage n'est appele : un faux modele repond toujours
la phrase de refus, et le seuil de la chaine est mis a une valeur sans effet (-1e9) pour que
toutes les questions aillent jusqu'au bout. Le jeu de test reste reserve a P3.9 : il n'est pas
touche. Une seule mesure : aucun reglage n'est modifie apres avoir vu le resultat.

Groupes :
- A : les 51 questions avec reponse dans le corpus ;
- B : les questions sans reponse, SAUF celles de type "dosage" (11 attendues) ;
- D : les questions sans reponse de type "dosage" (4 attendues), rapportees a part.

Hypothese a verifier, pas un fait : une question de dosage porte sur une maladie presente dans
le corpus, donc le reclasseur peut lui donner une bonne note ; un seuil ne l'arreterait alors
pas, et c'est le prompt (renvoi vers un conseiller agricole) qui doit s'en charger. Le groupe D
n'entre donc pas dans la decision.

Regle de decision (implementee dans agrilens.genai.seuil.choisir_seuil, testee) :
1. candidat = le seuil le plus eleve, pris parmi les notes observees du groupe A, qui refuse au
   plus 1 question du groupe A (refus = note strictement inferieure au seuil) ;
2. le candidat est adopte seulement s'il refuse au moins la moitie du groupe B, arrondie vers
   le haut (6 sur 11) ;
3. sinon, aucun seuil n'est adopte, et on l'ecrit : c'est un resultat acceptable.

Les tolerances (1 faux refus, la moitie) sont des choix fixes avant la mesure, pas des
resultats. Limites assumees : 11 questions dans le groupe B, c'est peu ; un seuil pris sur une
note observee est fragile ; il sera reverifie sur un jeu plus grand en P1.11. Une valeur
adoptee n'est donc qu'un reglage de depart valide sur la validation.

Affichage : uniquement des identifiants et des nombres, jamais le texte d'une question.
Le resultat est ecrit dans 07_rag_genai/eval/threshold_p1_10d.json (identifiants et notes).

Pre-requis : l'index Chroma existe (index_corpus.py) et le reclasseur est telecharge.
Duree : de l'ordre de 3 a 4 minutes (le reclasseur lit 20 passages par question).
Usage : python scripts/measure_threshold.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai import store  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.cross_encoder import CrossEncoderScorer  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402
from agrilens.genai.lexical import Bm25Index  # noqa: E402
from agrilens.genai.pipeline import answer, build_chain  # noqa: E402
from agrilens.genai.prompt import REFUSAL  # noqa: E402
from agrilens.genai.seuil import MAX_FAUX_REFUS, PART_MIN_REFUSES, choisir_seuil  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
EVAL = RACINE / "07_rag_genai" / "eval"
VALIDATION = EVAL / "validation_v2.json"
SORTIE = EVAL / "threshold_p1_10d.json"
MODELE_EMBEDDING = "gte-base"
SANS_EFFET = -1e9  # seuil de la chaine : aucune question n'est refusee pendant la mesure


class FauxModeleDeRefus:
    """Repond toujours la phrase de refus : seules les notes du reclasseur comptent ici."""

    def generate(self, system: str, user: str) -> dict:
        return {"text": REFUSAL, "model": "faux-modele-de-refus"}


def resume(notes: list[float]) -> str:
    return (
        f"min {min(notes):7.3f} | mediane {statistics.median(notes):7.3f} | max {max(notes):7.3f}"
    )


def main() -> int:
    questions = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    chunks = chunk_corpus(CORPUS)
    textes = {c.chunk_id: c.texte for c in chunks}
    base = store.open_store(store.build_embeddings(MODELS[MODELE_EMBEDDING]), INDEX)
    if store.count_chunks(base) != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])
    scorer = CrossEncoderScorer()
    scorer("question d'echauffement", ["passage un", "passage deux"])

    chaine = build_chain(
        rechercher_vecteurs=lambda q, n: [h.chunk_id for h in store.search(base, q, k=n)],
        rechercher_mots=lambda q, n: [h.chunk_id for h in lexicale.search(q, k=n)],
        textes=textes,
        scorer=scorer,
        llm=FauxModeleDeRefus(),
        min_score=SANS_EFFET,
        seuil_soutien=0.0,
    )

    notes: dict[str, float] = {}
    for i, q in enumerate(questions, start=1):
        reponse = answer(q["question"], chaine)
        if reponse["score_max"] is None:
            print(f"ECHEC : aucune note pour la question {q['id']} (motif {reponse['motif']}).")
            return 1
        notes[q["id"]] = float(reponse["score_max"])
        if i % 10 == 0:
            print(f"  {i} questions sur {len(questions)}")

    groupe_a = [q for q in questions if q["answerable"]]
    groupe_b = [q for q in questions if not q["answerable"] and q["type"] != "dosage"]
    groupe_d = [q for q in questions if not q["answerable"] and q["type"] == "dosage"]
    na = [notes[q["id"]] for q in groupe_a]
    nb = [notes[q["id"]] for q in groupe_b]
    nd = [notes[q["id"]] for q in groupe_d]

    decision = choisir_seuil(na, nb)
    candidat = decision["candidat"]
    faux_refus_ids = [q["id"] for q in groupe_a if notes[q["id"]] < candidat]
    par_type = Counter(q["type"] for q in groupe_b if notes[q["id"]] < candidat)
    refuses_d = sum(n < candidat for n in nd)

    print(f"\nA : {len(na)} questions avec reponse | {resume(na)}")
    print(f"B : {len(nb)} questions sans reponse hors dosage | {resume(nb)}")
    print(f"D : {len(nd)} questions de dosage (a part) | {resume(nd)}")
    print(f"\ncandidat (le plus eleve avec au plus {MAX_FAUX_REFUS} faux refus) : {candidat:.3f}")
    print(
        f"faux refus dans A : {decision['faux_refus']} sur {len(na)}"
        + (f" ({', '.join(faux_refus_ids)})" if faux_refus_ids else "")
    )
    print(
        f"refuses dans B    : {decision['refuses_sans_reponse']} sur {len(nb)} "
        f"(requis : {decision['refuses_requis']})"
    )
    print(f"  par type : {dict(par_type) if par_type else '-'}")
    print(f"refuses dans D    : {refuses_d} sur {len(nd)} (information, hors decision)")
    if decision["adopte"]:
        print(
            f"\nSEUIL ADOPTE : {decision['seuil']:.3f} (reglage de depart, a reverifier en P1.11)"
        )
    else:
        print("\nAUCUN SEUIL ADOPTE : le candidat ne refuse pas assez de questions du groupe B.")

    SORTIE.write_text(
        json.dumps(
            {
                "date": "2026-12-24",
                "regle": {
                    "max_faux_refus": MAX_FAUX_REFUS,
                    "part_min_refuses": PART_MIN_REFUSES,
                },
                "decision": decision,
                "faux_refus_ids": faux_refus_ids,
                "refuses_b_par_type": dict(par_type),
                "refuses_d": refuses_d,
                "notes_a": {q["id"]: notes[q["id"]] for q in groupe_a},
                "notes_b": {q["id"]: notes[q["id"]] for q in groupe_b},
                "notes_d": {q["id"]: notes[q["id"]] for q in groupe_d},
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nResultat ecrit dans {SORTIE.relative_to(RACINE).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
