"""Mesure des trois recherches sur le jeu de questions a termes exacts (P1.6 bis).

REGLE DE REUSSITE, ECRITE AVANT LA MESURE (21 decembre 2026)

Le jeu : 07_rag_genai/eval/exact_terms_v1.json, 42 questions, 3 par fiche de maladie ou de
ravageur (14 fiches). Chaque question contient au moins un terme exact present dans la fiche
attendue (verifie par scripts/check_exact_terms.py avant toute mesure). Le jeu est separe du
jeu de validation et du jeu de test. Le jeu de test reste reserve a P3.9.

Les trois systemes, avec exactement les reglages de P1.6, sans aucun ajustement :
- recherche semantique : modele gte-base dans Chroma ;
- recherche lexicale : BM25, sans liste de mots vides ;
- recherche hybride : fusion par rangs reciproques (Reciprocal Rank Fusion), constante 60,
  poids egaux, 20 passages demandes a chaque recherche, 5 gardes par simple coupe.

Mesures : seule la bonne fiche est notee (pas la section). Taux de reussite parmi les
5 premiers passages (Hit Rate@5) et rang reciproque moyen (Mean Reciprocal Rank, MRR), sur
l'ensemble du jeu, puis separement pour le sous-type "nom_anglais" (10 questions) et le
sous-type "autre_terme" (32 questions). Le rang reciproque de l'hybride est cherche dans la
liste fusionnee (au plus 40 passages).

1. Mesure unique : on lance ce script une fois. Aucun reglage n'est modifie apres avoir vu
   les resultats, ni la constante, ni les poids, ni le nombre de candidats, ni les questions.
2. Jeu sature : si la recherche semantique reussit au point qu'il reste moins de 6 questions
   a gagner (42 moins ses reussites inferieur a 6), un gain de l'hybride ne peut plus etre
   demontre : il faut au moins 6 questions gagnees contre 0 perdue pour que le test des
   signes exact atteigne p = 0,031. On le dit alors tel quel : jeu sature, aucun gain
   demontrable, et on n'ecrit aucune conclusion de gain.
3. Contrat de non-regression : l'hybride perd au plus 1 question sur la fiche et au plus 0,05
   de rang reciproque moyen par rapport a la recherche semantique.
4. Gain demontre seulement si le jeu n'est pas sature ET que le test des signes exact
   (bilateral, seuil de 5 %) entre la recherche semantique et l'hybride donne un ecart en
   faveur de l'hybride ET que le rang reciproque moyen de l'hybride ne baisse pas de plus de
   0,05 par rapport a la semantique. Dans tous les autres cas : gain non demontre. Si le test
   donne un ecart en faveur de la semantique, on le dit : l'hybride fait moins bien.
5. Alarme : si l'hybride fait moins bien sur la fiche que la plus faible des deux autres
   recherches, on suspecte un defaut de notre code et on enquete avant de conclure.
6. Complementarite, sans decision : tableau a quatre cases (reussie ou non parmi les
   5 premiers) entre la lexicale et la semantique, et comparaison du rang de la bonne fiche.
7. Limite ecrite d'avance : ce jeu favorise la recherche par mots par construction, puisque
   les questions contiennent des termes exacts des fiches. Un gain ici montrerait que
   l'hybride aide sur ce type de questions, pas qu'il est meilleur en general. Dix questions
   reposent sur un nom anglais, que les utilisateurs francophones ecrivent rarement : le
   sous-type est rapporte a part pour ne pas gonfler un resultat.
8. Si le contrat est rompu, on le documente et on decide a part, sans retoucher ce jeu.

Pre-requis : l'index Chroma existe et scripts/check_exact_terms.py affiche OK.
Usage : python scripts/measure_exact_terms.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai import store  # noqa: E402
from agrilens.genai.benchmark import SEUIL_P, K, paired_comparison  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402
from agrilens.genai.hybrid import PROFONDEUR, hybrid_search  # noqa: E402
from agrilens.genai.lexical import Bm25Index  # noqa: E402
from agrilens.genai.retrieval_metrics import (  # noqa: E402
    hit_at_k_fiche,
    reciprocal_rank_fiche,
)

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
JEU = RACINE / "07_rag_genai" / "eval" / "exact_terms_v1.json"
SORTIE = RACINE / "07_rag_genai" / "eval" / "exact_terms_p1_6bis.json"
MODELE = "gte-base"
PERTE_MAX_QUESTIONS = 1
PERTE_MAX_MRR = 0.05
GAINS_MINIMUM = 6  # questions a gagner pour que le test des signes puisse conclure
ABSENT = math.inf


def ligne(q: dict, ids_classes: list[str], passage: dict) -> dict:
    classement = [passage[i] for i in ids_classes]
    fiches = q["fiches_attendues"]
    rang = ABSENT
    for position, (doc_id, _section) in enumerate(classement, start=1):
        if doc_id in fiches:
            rang = position
            break
    return {
        "id": q["id"],
        "sous_type": q["sous_type"],
        "hit_fiche": hit_at_k_fiche(classement, fiches, K),
        "rr": reciprocal_rank_fiche(classement, fiches),
        "rang_fiche": None if rang == ABSENT else rang,
        "top5": ids_classes[:K],
    }


def resume(lignes: list[dict]) -> dict:
    n = len(lignes)
    return {
        "n": n,
        "hit_fiche": sum(r["hit_fiche"] for r in lignes),
        "mrr_fiche": sum(r["rr"] for r in lignes) / n if n else 0.0,
    }


def rang(r: dict) -> float:
    return ABSENT if r["rang_fiche"] is None else r["rang_fiche"]


def afficher(nom: str, r: dict) -> None:
    print(
        f"    {nom} : fiche {r['hit_fiche']}/{r['n']} | rang reciproque moyen {r['mrr_fiche']:.3f}"
    )


def main() -> int:
    chunks = chunk_corpus(CORPUS)
    questions = json.loads(JEU.read_text(encoding="utf-8"))["questions"]
    n = len(questions)
    passage = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    print(f"{len(chunks)} passages, {n} questions a termes exacts")

    base = store.open_store(store.build_embeddings(MODELS[MODELE]), INDEX)
    if store.count_chunks(base) != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])

    def rech_semantique(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in store.search(base, question, k=n_passages)]

    def rech_lexicale(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in lexicale.search(question, k=n_passages)]

    sem, lex, hyb = [], [], []
    for q in questions:
        texte = q["question"]
        sem.append(ligne(q, rech_semantique(texte, len(chunks)), passage))
        lex.append(ligne(q, rech_lexicale(texte, len(chunks)), passage))
        fusion = hybrid_search(texte, rech_semantique, rech_lexicale, k=2 * PROFONDEUR)
        hyb.append(ligne(q, [h.chunk_id for h in fusion], passage))

    r_sem, r_lex, r_hyb = resume(sem), resume(lex), resume(hyb)
    print(f"\n[1] Resultats sur les {n} questions")
    afficher("recherche semantique", r_sem)
    afficher("recherche lexicale  ", r_lex)
    afficher("recherche hybride   ", r_hyb)

    print("\n[2] Par sous-type")
    par_type = {}
    for sous_type in ("nom_anglais", "autre_terme"):
        sel = [i for i, q in enumerate(questions) if q["sous_type"] == sous_type]
        par_type[sous_type] = {
            "semantique": resume([sem[i] for i in sel]),
            "lexicale": resume([lex[i] for i in sel]),
            "hybride": resume([hyb[i] for i in sel]),
        }
        print(f"  {sous_type} ({len(sel)} questions)")
        for nom in ("semantique", "lexicale", "hybride"):
            afficher(f"{nom:<10}", par_type[sous_type][nom])

    reste = n - r_sem["hit_fiche"]
    sature = reste < GAINS_MINIMUM
    print("\n[3] Jeu sature ?")
    print(
        f"    questions encore a gagner apres la semantique : {reste}"
        f" (minimum {GAINS_MINIMUM}) -> {'JEU SATURE' if sature else 'non sature'}"
    )

    plus_faible = min(r_sem["hit_fiche"], r_lex["hit_fiche"])
    alarme = r_hyb["hit_fiche"] < plus_faible
    print("\n[4] Alarme (defaut de code probable)")
    print(
        f"    hybride sous la plus faible des deux (fiche {r_hyb['hit_fiche']} contre"
        f" {plus_faible}) : {'OUI' if alarme else 'non'}"
    )

    perte_q = r_sem["hit_fiche"] - r_hyb["hit_fiche"]
    perte_mrr = r_sem["mrr_fiche"] - r_hyb["mrr_fiche"]
    tenu = perte_q <= PERTE_MAX_QUESTIONS and perte_mrr <= PERTE_MAX_MRR + 1e-9
    print("\n[5] Contrat de non-regression")
    print(f"    fiche : perte de {perte_q} question(s), maximum {PERTE_MAX_QUESTIONS}")
    print(f"    rang reciproque moyen : perte de {perte_mrr:.3f}, maximum {PERTE_MAX_MRR}")
    print(f"    VERDICT : {'CONTRAT TENU' if tenu else 'CONTRAT ROMPU'}")

    comp = paired_comparison([r["hit_fiche"] for r in sem], [r["hit_fiche"] for r in hyb])
    ecart = comp["p"] < SEUIL_P
    print("\n[6] Test des signes, semantique contre hybride")
    print(
        f"    semantique seule {comp['seul_a']} | hybride seule {comp['seul_b']}"
        f" | p = {comp['p']:.3f} -> {'ecart demontre' if ecart else 'ecart non prouve'}"
    )

    if sature:
        gain = "jeu sature, aucun gain demontrable"
    elif ecart and comp["seul_b"] > comp["seul_a"] and perte_mrr <= PERTE_MAX_MRR + 1e-9:
        gain = "gain demontre"
    elif ecart and comp["seul_a"] > comp["seul_b"]:
        gain = "l'hybride fait moins bien, ecart demontre"
    else:
        gain = "gain non demontre"
    print(f"\n[7] VERDICT SUR LE GAIN : {gain}")

    paires = list(zip(lex, sem, strict=True))
    cases = {
        "lexicale_seule": sum(a["hit_fiche"] and not b["hit_fiche"] for a, b in paires),
        "semantique_seule": sum(b["hit_fiche"] and not a["hit_fiche"] for a, b in paires),
        "les_deux": sum(a["hit_fiche"] and b["hit_fiche"] for a, b in paires),
        "aucune": sum(not a["hit_fiche"] and not b["hit_fiche"] for a, b in paires),
    }
    lex_mieux = [a["id"] for a, b in paires if rang(a) < rang(b)]
    sem_mieux = [a["id"] for a, b in paires if rang(b) < rang(a)]
    hyb_mieux = [h["id"] for h, s in zip(hyb, sem, strict=True) if rang(h) < rang(s)]
    sem_mieux_hyb = [h["id"] for h, s in zip(hyb, sem, strict=True) if rang(s) < rang(h)]
    print("\n[8] Complementarite (pour comprendre, ne decide de rien)")
    print(
        f"    parmi les 5 premiers (fiche) : lexicale seule {cases['lexicale_seule']}"
        f" | semantique seule {cases['semantique_seule']} | les deux {cases['les_deux']}"
        f" | aucune {cases['aucune']}"
    )
    print(
        f"    rang de la bonne fiche, lexicale contre semantique : lexicale mieux {len(lex_mieux)}"
        f" | semantique mieux {len(sem_mieux)} | egalite {n - len(lex_mieux) - len(sem_mieux)}"
    )
    print(
        f"    rang de la bonne fiche, hybride contre semantique : hybride mieux {len(hyb_mieux)}"
        f" | semantique mieux {len(sem_mieux_hyb)}"
        f" | egalite {n - len(hyb_mieux) - len(sem_mieux_hyb)}"
    )
    perdues = [h["id"] for s, h in zip(sem, hyb, strict=True) if s["hit_fiche"] > h["hit_fiche"]]
    gagnees = [h["id"] for s, h in zip(sem, hyb, strict=True) if h["hit_fiche"] > s["hit_fiche"]]
    print(f"    questions perdues par l'hybride : {perdues or 'aucune'}")
    print(f"    questions gagnees par l'hybride : {gagnees or 'aucune'}")

    SORTIE.write_text(
        json.dumps(
            {
                "n_questions": n,
                "reglages": {"constante": 60, "poids": [1, 1], "profondeur": PROFONDEUR, "k": K},
                "semantique": r_sem,
                "lexicale": r_lex,
                "hybride": r_hyb,
                "par_sous_type": par_type,
                "jeu_sature": sature,
                "alarme": alarme,
                "contrat": {"verdict": "tenu" if tenu else "rompu", "perte_questions": perte_q},
                "test_des_signes": comp,
                "verdict_gain": gain,
                "complementarite": {
                    "quatre_cases_lexicale_semantique": cases,
                    "questions_perdues_par_hybride": perdues,
                    "questions_gagnees_par_hybride": gagnees,
                },
                "questions": {"semantique": sem, "lexicale": lex, "hybride": hyb},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultat ecrit dans {SORTIE.relative_to(RACINE)}")
    return 0 if (tenu and not alarme) else 1


if __name__ == "__main__":
    sys.exit(main())
