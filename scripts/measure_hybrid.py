"""Mesure de la recherche hybride (P1.6) sur les questions de validation.

REGLE DE REUSSITE, ECRITE AVANT LA MESURE (21 decembre 2026)

Ce qu'on mesure : trois systemes, sur les questions de validation avec reponse.
- La recherche semantique : les vecteurs du modele gte-base, stockes dans Chroma (P1.4).
- La recherche lexicale : l'algorithme BM25 (Best Matching 25), sans liste de mots vides
  (version retenue en P1.5).
- La recherche hybride : fusion des deux classements par rangs reciproques (Reciprocal
  Rank Fusion). Reglages fixes d'avance : constante 60, poids egaux, 20 passages demandes a
  chaque recherche, 5 passages gardes par simple coupe. Pas de reranker : il s'inserera
  plus tard entre la fusion et la coupe.

Trois mesures, comme en P1.3 a P1.5 :
- le taux de reussite parmi les 5 premiers passages (Hit Rate@5), pour la fiche puis pour
  la section : la bonne fiche, ou la bonne section, figure-t-elle parmi les 5 premiers ;
- le rang reciproque moyen (Mean Reciprocal Rank, ou MRR) : moyenne de 1 divise par le
  rang du premier passage de la bonne fiche ; il vaut 1 si la bonne fiche est toujours
  premiere. Pour la recherche hybride, le rang est cherche dans la liste fusionnee, qui
  compte au plus 40 passages.

1. Controle de depart : on recalcule la recherche semantique. Elle doit retrouver
   exactement les chiffres de P1.4 (fichier store_contract_p1_4.json), sinon l'index a
   change et on s'arrete avant de conclure quoi que ce soit.
2. Pas de note a atteindre. La recherche semantique est deja a 51 sur 51 sur la validation :
   la recherche hybride ne peut que tenir ou degrader. L'objectif est la non-regression.
3. Contrat de non-regression, global : la recherche hybride perd au plus 1 question sur la
   fiche, au plus 1 sur la section et au plus 0,05 de rang reciproque moyen, par rapport a
   la recherche semantique. Les trois conditions doivent etre tenues en meme temps ; si une
   seule ne l'est pas, le contrat est rompu.
4. Alarme : si la recherche hybride fait moins bien que la plus faible des deux autres sur
   la fiche, on suspecte un defaut dans notre code et on enquete avant de conclure.
   Autre controle de coherence : quand la recherche lexicale ne renvoie rien, les 5 premiers
   passages de la recherche hybride doivent etre exactement ceux de la recherche semantique.
5. Aucun reglage sur la validation. Si le contrat n'est pas tenu, on ne change ni la
   constante, ni les poids, ni le nombre de candidats pour le faire passer.
6. Test des signes exact (bilateral, seuil de 5 %) entre la recherche semantique et la
   recherche hybride : donne a titre d'information, il ne decide de rien. Comme la recherche
   semantique est a 51 sur 51, tous les desaccords sont des pertes de la recherche hybride.
7. Si le contrat est tenu, la recherche hybride est conservee comme candidate pour l'etape
   suivante (reranker sur les 20 candidats fusionnes), avec la mention "gain non demontre".
   S'il est rompu, on documente la regression et on decide a part : abandon, ou nouveau
   reglage essaye sur un nouveau jeu de questions, pas sur la validation.
8. Complementarite, sans decision : pour chaque question, on compare le rang de la bonne
   fiche entre la recherche lexicale et la recherche semantique (et entre l'hybride et la
   semantique). On donne aussi le tableau a quatre cases (reussie ou non parmi les 5
   premiers) : avec une recherche semantique a 51 sur 51, la case "seule la lexicale
   reussit" vaut 0 par construction, donc ce tableau ne peut pas montrer de gain ici.
9. Jeu de test intouche : tout se fait sur la validation. Le jeu de test reste reserve a
   P3.9 (il a deja ete consulte une fois par la v1).
10. Ce que cette mesure ne montre pas : un gain de la recherche hybride. Il faudra pour cela
   des questions a termes exacts (noms de maladies, d'agents pathogenes), ecrites avant de
   voir les resultats de la recherche lexicale ou de la recherche hybride.

Pre-requis : l'index Chroma existe (python scripts/index_corpus.py).
Usage : python scripts/measure_hybrid.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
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
    hit_at_k_section,
    reciprocal_rank_fiche,
)

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
VALIDATION = RACINE / "07_rag_genai" / "eval" / "validation_v2.json"
REFERENCE = RACINE / "07_rag_genai" / "eval" / "store_contract_p1_4.json"
SORTIE = RACINE / "07_rag_genai" / "eval" / "hybrid_p1_6.json"
MODELE = "gte-base"
PERTE_MAX_QUESTIONS = 1  # le contrat tolere au plus une question perdue
PERTE_MAX_MRR = 0.05  # et au plus 0,05 de rang reciproque moyen perdu
ABSENT = math.inf  # rang d'une fiche qu'un classement ne contient pas


def rang_bonne_fiche(classement: list[tuple[str, str]], fiches: list[str]) -> float:
    """Rang (a partir de 1) du premier passage d'une bonne fiche ; infini s'il n'y en a pas."""
    for rang, (doc_id, _section) in enumerate(classement, start=1):
        if doc_id in fiches:
            return rang
    return ABSENT


def ligne_question(q: dict, ids_classes: list[str], passage: dict) -> dict:
    """Mesures d'une question pour un classement donne (liste d'identifiants de passages)."""
    classement = [passage[i] for i in ids_classes]
    fiches, sections = q["fiches_attendues"], q["sections_attendues"]
    rang = rang_bonne_fiche(classement, fiches)
    return {
        "id": q["id"],
        "hit_fiche": hit_at_k_fiche(classement, fiches, K),
        "hit_section": hit_at_k_section(classement, fiches, sections, K),
        "rr": reciprocal_rank_fiche(classement, fiches),
        "rang_fiche": None if rang == ABSENT else rang,
        "n_resultats": len(classement),
        "top5": ids_classes[:K],
    }


def resume(lignes: list[dict]) -> dict:
    n = len(lignes)
    return {
        "hit_fiche": sum(r["hit_fiche"] for r in lignes),
        "hit_section": sum(r["hit_section"] for r in lignes),
        "mrr_fiche": sum(r["rr"] for r in lignes) / n,
    }


def rang(ligne: dict) -> float:
    return ABSENT if ligne["rang_fiche"] is None else ligne["rang_fiche"]


def comparer_rangs(lignes_a: list[dict], lignes_b: list[dict]) -> dict:
    """Combien de questions ou A place la bonne fiche plus haut, plus bas, au meme rang."""
    a_mieux = [x["id"] for x, y in zip(lignes_a, lignes_b, strict=True) if rang(x) < rang(y)]
    b_mieux = [x["id"] for x, y in zip(lignes_a, lignes_b, strict=True) if rang(y) < rang(x)]
    n = len(lignes_a)
    return {
        "a_mieux": len(a_mieux),
        "b_mieux": len(b_mieux),
        "egalite": n - len(a_mieux) - len(b_mieux),
        "ids_a_mieux": a_mieux,
        "ids_b_mieux": b_mieux,
    }


def quatre_cases(lignes_a: list[dict], lignes_b: list[dict]) -> dict:
    """Tableau reussie ou non parmi les 5 premiers (fiche) : A seul, B seul, les deux, aucun."""
    paires = list(zip(lignes_a, lignes_b, strict=True))
    return {
        "a_seul": sum(x["hit_fiche"] and not y["hit_fiche"] for x, y in paires),
        "b_seul": sum(y["hit_fiche"] and not x["hit_fiche"] for x, y in paires),
        "les_deux": sum(x["hit_fiche"] and y["hit_fiche"] for x, y in paires),
        "aucun": sum(not x["hit_fiche"] and not y["hit_fiche"] for x, y in paires),
    }


def chronometrer(fonction) -> tuple[object, float]:
    debut = time.perf_counter()
    resultat = fonction()
    return resultat, (time.perf_counter() - debut) * 1000


def afficher(nom: str, r: dict, n: int) -> None:
    print(
        f"    {nom} : fiche {r['hit_fiche']}/{n} | section {r['hit_section']}/{n}"
        f" | rang reciproque moyen {r['mrr_fiche']:.3f}"
    )


def main() -> int:
    chunks = chunk_corpus(CORPUS)
    toutes = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    questions = [q for q in toutes if q["answerable"]]
    n = len(questions)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["chroma"]
    passage = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    print(f"{len(chunks)} passages, {n} questions avec reponse")

    base = store.open_store(store.build_embeddings(MODELS[MODELE]), INDEX)
    if store.count_chunks(base) != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])

    def rech_semantique(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in store.search(base, question, k=n_passages)]

    def rech_lexicale(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in lexicale.search(question, k=n_passages)]

    rech_semantique(questions[0]["question"], 1)  # premiere requete a blanc (chargement)

    sem, lex, hyb = [], [], []
    temps = {"semantique": [], "lexicale": [], "hybride": []}
    lexique_vide = []  # questions sans aucun resultat lexical
    incoherences = []  # lexique vide mais top 5 hybride different du top 5 semantique
    for q in questions:
        texte = q["question"]
        ids_sem, t_sem = chronometrer(lambda t=texte: rech_semantique(t, len(chunks)))
        ids_lex, t_lex = chronometrer(lambda t=texte: rech_lexicale(t, len(chunks)))
        fusion, t_hyb = chronometrer(
            lambda t=texte: hybrid_search(t, rech_semantique, rech_lexicale, k=2 * PROFONDEUR)
        )
        ids_hyb = [h.chunk_id for h in fusion]
        temps["semantique"].append(t_sem)
        temps["lexicale"].append(t_lex)
        temps["hybride"].append(t_hyb)
        sem.append(ligne_question(q, ids_sem, passage))
        lex.append(ligne_question(q, ids_lex, passage))
        hyb.append(ligne_question(q, ids_hyb, passage))
        if not rech_lexicale(texte, PROFONDEUR):
            lexique_vide.append(q["id"])
            if ids_hyb[:K] != ids_sem[:K]:
                incoherences.append(q["id"])

    r_sem, r_lex, r_hyb = resume(sem), resume(lex), resume(hyb)

    print("\n[0] Controle de depart : la recherche semantique doit egaler P1.4")
    egale = (
        r_sem["hit_fiche"] == reference["hit_fiche"]
        and r_sem["hit_section"] == reference["hit_section"]
        and math.isclose(r_sem["mrr_fiche"], reference["mrr_fiche"], abs_tol=1e-6)
    )
    afficher("recherche semantique", r_sem, n)
    afficher("reference P1.4      ", reference, n)
    if not egale:
        print("    ECHEC : l'index a change depuis P1.4. On s'arrete avant toute conclusion.")
        return 1
    print("    OK : identique a P1.4")

    print("\n[1] Resultats")
    afficher("recherche semantique", r_sem, n)
    afficher("recherche lexicale  ", r_lex, n)
    afficher("recherche hybride   ", r_hyb, n)

    plus_faible = min(r_sem["hit_fiche"], r_lex["hit_fiche"])
    alarme = r_hyb["hit_fiche"] < plus_faible or bool(incoherences)
    print("\n[2] Alarme (defaut de code probable)")
    print(
        f"    hybride sous la plus faible des deux (fiche {r_hyb['hit_fiche']} contre"
        f" {plus_faible}) : {'OUI' if r_hyb['hit_fiche'] < plus_faible else 'non'}"
    )
    print(
        f"    questions sans resultat lexical : {len(lexique_vide)} ;"
        f" top 5 hybride different du top 5 semantique pour elles : {len(incoherences)}"
    )

    pertes = {
        "fiche": r_sem["hit_fiche"] - r_hyb["hit_fiche"],
        "section": r_sem["hit_section"] - r_hyb["hit_section"],
        "mrr": r_sem["mrr_fiche"] - r_hyb["mrr_fiche"],
    }
    conditions = {
        "fiche": pertes["fiche"] <= PERTE_MAX_QUESTIONS,
        "section": pertes["section"] <= PERTE_MAX_QUESTIONS,
        "mrr": pertes["mrr"] <= PERTE_MAX_MRR + 1e-9,
    }
    tenu = all(conditions.values())
    print("\n[3] Contrat de non-regression (les trois conditions en meme temps)")
    print(f"    fiche : perte de {pertes['fiche']} question(s), maximum {PERTE_MAX_QUESTIONS}")
    print(f"    section : perte de {pertes['section']} question(s), maximum {PERTE_MAX_QUESTIONS}")
    print(f"    rang reciproque moyen : perte de {pertes['mrr']:.3f}, maximum {PERTE_MAX_MRR}")
    print(f"    VERDICT : {'CONTRAT TENU' if tenu else 'CONTRAT ROMPU'}")

    print("\n[4] Test des signes, recherche semantique contre recherche hybride (information)")
    signes = {}
    for critere in ("hit_fiche", "hit_section"):
        comp = paired_comparison([r[critere] for r in sem], [r[critere] for r in hyb])
        verdict = "ecart demontre" if comp["p"] < SEUIL_P else "ecart non prouve"
        signes[critere] = {**comp, "verdict": verdict}
        print(
            f"    {critere} : semantique seule {comp['seul_a']} | hybride seule {comp['seul_b']}"
            f" | p = {comp['p']:.3f} -> {verdict}"
        )

    print("\n[5] Complementarite (pour comprendre, ne decide de rien)")
    lex_sem = comparer_rangs(lex, sem)
    hyb_sem = comparer_rangs(hyb, sem)
    cases = quatre_cases(lex, sem)
    print(
        f"    rang de la bonne fiche, lexicale contre semantique : lexicale mieux"
        f" {lex_sem['a_mieux']} | semantique mieux {lex_sem['b_mieux']}"
        f" | egalite {lex_sem['egalite']}"
    )
    print(
        f"    rang de la bonne fiche, hybride contre semantique : hybride mieux"
        f" {hyb_sem['a_mieux']} | semantique mieux {hyb_sem['b_mieux']}"
        f" | egalite {hyb_sem['egalite']}"
    )
    print(
        f"    tableau parmi les 5 premiers (fiche) : lexicale seule {cases['a_seul']}"
        f" | semantique seule {cases['b_seul']} | les deux {cases['les_deux']}"
        f" | aucune {cases['aucun']}"
    )
    perdues = [h["id"] for s, h in zip(sem, hyb, strict=True) if s["hit_fiche"] > h["hit_fiche"]]
    print(f"    questions de la fiche perdues par l'hybride : {perdues or 'aucune'}")
    print(
        f"    questions ou la lexicale devance la semantique : {lex_sem['ids_a_mieux'] or 'aucune'}"
    )

    print("\n[6] Temps par question, en millisecondes (utile avant d'ajouter un reranker)")
    chiffres = {}
    for nom, valeurs in temps.items():
        moyenne, mediane = statistics.mean(valeurs), statistics.median(valeurs)
        chiffres[nom] = {"moyenne": moyenne, "mediane": mediane}
        print(f"    {nom} : moyenne {moyenne:.1f} | mediane {mediane:.1f}")

    SORTIE.write_text(
        json.dumps(
            {
                "n_questions": n,
                "reglages": {"constante": 60, "poids": [1, 1], "profondeur": PROFONDEUR, "k": K},
                "reference_p1_4": reference,
                "semantique": r_sem,
                "lexicale": r_lex,
                "hybride": r_hyb,
                "controle_de_depart": "identique a P1.4",
                "alarme": alarme,
                "contrat": {
                    "verdict": "tenu" if tenu else "rompu",
                    "pertes": pertes,
                    "conditions": conditions,
                },
                "test_des_signes": signes,
                "complementarite": {
                    "lexicale_contre_semantique": lex_sem,
                    "hybride_contre_semantique": hyb_sem,
                    "quatre_cases_lexicale_semantique": cases,
                    "questions_sans_resultat_lexical": lexique_vide,
                },
                "temps_ms": chiffres,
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
