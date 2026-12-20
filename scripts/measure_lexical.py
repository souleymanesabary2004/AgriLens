"""Mesure de la recherche par mots (BM25 seule) de P1.5, sur les questions de validation.

REGLE DE REUSSITE, ECRITE AVANT LA MESURE (19-20 decembre 2026)

Ce qu'on mesure : BM25 seul sur les questions de validation avec reponse, en deux versions.
- Version A : sans mots vides.
- Version B : avec la liste francaise des mots vides de NLTK.
Les deux versions ont exactement la meme normalisation (minuscules, sans accents, sans
ponctuation, mots d'une lettre ignores), sans racinisation. Seule la liste change.
Les passages indexes sont ceux de la recherche par vecteurs (champ texte, 84 passages).
Metriques : Hit Rate@5 fiche, Hit Rate@5 section, MRR fiche (ADR 0002).
Reference (vecteurs seuls, P1.4) : lue dans store_contract_p1_4.json.

1. Pas de note a atteindre : BM25 est un complement, pas un remplacant.
2. Alarme : si la fiche est sous la moitie des questions, on suspecte un defaut dans notre
   code et on enquete avant de conclure.
3. Choix entre A et B, hierarchique : fiche d'abord, puis section, puis MRR. Pour chaque
   indicateur, il y a egalite si l'ecart est d'une question au plus (Hit Rates) ou de
   0,05 au plus (MRR). Le premier indicateur qui n'est pas a egalite tranche. Egalite
   partout : on garde A (plus simple, sans liste a maintenir).
4. Test des signes exact, bilateral, au seuil de 5 %, sur les desaccords entre A et B
   (fiche et section). En dessous de 5 % on peut parler d'ecart
   demontre ; sinon on dit "ecart non prouve". Le choix (point 3) et la demonstration
   (point 4) sont deux choses : on peut garder B en disant que son gain n'est pas prouve.
5. Pas de reglage de BM25 : k1 = 1,5 et b = 0,75 restent fixes.
6. Jeu de test intouche : tout se fait sur la validation. Le jeu de test reste reserve a
   P3.9 (il a deja ete consulte une fois par la v1).
7. Ce que cette mesure ne montre pas : les vecteurs sont deja a 100 % sur la validation,
   donc BM25 seul ne peut pas "ameliorer" quoi que ce soit ici. Le gain du melange se
   jugera en P1.6 (non-regression sur les vecteurs seuls, et si le jeu est sature, de
   nouvelles questions a termes exacts ecrites avant de voir les resultats de BM25).

Pre-requis : pip install nltk, puis python -c "import nltk; nltk.download('stopwords')".
Usage : python scripts/measure_lexical.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai.benchmark import SEUIL_P, K, paired_comparison  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.lexical import Bm25Index, normaliser_mots_vides, tokenize  # noqa: E402
from agrilens.genai.retrieval_metrics import (  # noqa: E402
    hit_at_k_fiche,
    hit_at_k_section,
    reciprocal_rank_fiche,
)

CORPUS = RACINE / "07_rag_genai" / "corpus"
VALIDATION = RACINE / "07_rag_genai" / "eval" / "validation_v2.json"
REFERENCE = RACINE / "07_rag_genai" / "eval" / "store_contract_p1_4.json"
SORTIE = RACINE / "07_rag_genai" / "eval" / "lexical_p1_5.json"
SEUIL_ECART_QUESTIONS = 1  # egalite si l'ecart est d'une question au plus
SEUIL_ECART_MRR = 0.05  # egalite si l'ecart de MRR est de 0,05 au plus


def mesurer(index: Bm25Index, chunks, questions) -> list[dict]:
    """Pour chaque question avec reponse : classement BM25 (scores nuls ecartes)."""
    passage = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    lignes = []
    for q in questions:
        classement = [passage[h.chunk_id] for h in index.search(q["question"], k=len(chunks))]
        fiches, sections = q["fiches_attendues"], q["sections_attendues"]
        lignes.append(
            {
                "id": q["id"],
                "type": q["type"],
                "hit_fiche": hit_at_k_fiche(classement, fiches, K),
                "hit_section": hit_at_k_section(classement, fiches, sections, K),
                "rr": reciprocal_rank_fiche(classement, fiches),
                "n_resultats": len(classement),
                "top5": [f"{d}|{s}" for d, s in classement[:K]],
            }
        )
    return lignes


def resume(lignes: list[dict]) -> dict:
    n = len(lignes)
    return {
        "hit_fiche": sum(r["hit_fiche"] for r in lignes),
        "hit_section": sum(r["hit_section"] for r in lignes),
        "mrr_fiche": sum(r["rr"] for r in lignes) / n,
        "questions_sans_resultat": sum(r["n_resultats"] == 0 for r in lignes),
    }


def choisir(a: dict, b: dict) -> tuple[str, str]:
    """Regle 3 : hierarchique fiche, section, MRR. Retourne (version gardee, raison)."""
    criteres = (
        ("fiche", b["hit_fiche"] - a["hit_fiche"], SEUIL_ECART_QUESTIONS),
        ("section", b["hit_section"] - a["hit_section"], SEUIL_ECART_QUESTIONS),
        ("mrr", b["mrr_fiche"] - a["mrr_fiche"], SEUIL_ECART_MRR),
    )
    for nom, ecart, seuil in criteres:
        if abs(ecart) > seuil:
            return ("B" if ecart > 0 else "A"), f"tranche par {nom} (ecart B - A = {ecart:+.3f})"
    return "A", "egalite sur les trois indicateurs"


def par_type(lignes: list[dict]) -> dict:
    groupes = defaultdict(list)
    for r in lignes:
        groupes[r["type"]].append(r)
    return {
        t: {
            "n": len(rows),
            "hit_fiche": sum(r["hit_fiche"] for r in rows),
            "hit_section": sum(r["hit_section"] for r in rows),
        }
        for t, rows in sorted(groupes.items())
    }


def afficher(nom: str, r: dict, n: int) -> None:
    print(
        f"    {nom} : fiche {r['hit_fiche']}/{n} | section {r['hit_section']}/{n}"
        f" | MRR {r['mrr_fiche']:.3f} | questions sans resultat {r['questions_sans_resultat']}"
    )


def main() -> int:
    import nltk
    from nltk.corpus import stopwords

    brute = stopwords.words("french")
    mots_vides = normaliser_mots_vides(brute)

    chunks = chunk_corpus(CORPUS)
    toutes = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    questions = [q for q in toutes if q["answerable"]]
    n = len(questions)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["chroma"]
    ids = [c.chunk_id for c in chunks]
    textes = [c.texte for c in chunks]

    print(f"{len(chunks)} passages, {n} questions avec reponse")
    print(f"liste NLTK : {len(brute)} mots, {len(mots_vides)} apres normalisation")
    print(f"version de nltk : {nltk.__version__}")
    print("mots de la liste NLTK a surveiller :")
    for mot in ("pas", "ne", "sur", "sans", "non", "plus", "moins", "contre", "ete"):
        print(f"    {mot} : {'dans la liste' if mot in mots_vides else 'absent'}")

    lignes_a = mesurer(Bm25Index(ids, textes), chunks, questions)
    lignes_b = mesurer(Bm25Index(ids, textes, mots_vides=mots_vides), chunks, questions)
    a, b = resume(lignes_a), resume(lignes_b)

    print("\n[1] Resultats BM25 seul")
    afficher("A (sans mots vides)  ", a, n)
    afficher("B (liste NLTK)       ", b, n)
    print(
        f"    reference vecteurs (P1.4) : fiche {reference['hit_fiche']}/{n}"
        f" | section {reference['hit_section']}/{n} | MRR {reference['mrr_fiche']:.3f}"
    )

    alarme_seuil = math.ceil(n / 2)
    alarme = a["hit_fiche"] < alarme_seuil or b["hit_fiche"] < alarme_seuil
    print(f"\n[2] Alarme (fiche sous {alarme_seuil}/{n}) : {'OUI, enqueter' if alarme else 'non'}")

    gardee, raison = choisir(a, b)
    print(f"\n[3] Choix hierarchique : version {gardee} ({raison})")

    print("\n[4] Test des signes sur les desaccords A et B")
    tests = {}
    for critere in ("hit_fiche", "hit_section"):
        comp = paired_comparison([r[critere] for r in lignes_a], [r[critere] for r in lignes_b])
        verdict = "ecart demontre" if comp["p"] < SEUIL_P else "ecart non prouve"
        tests[critere] = {**comp, "verdict": verdict}
        print(
            f"    {critere} : A seul {comp['seul_a']} | B seul {comp['seul_b']}"
            f" | p = {comp['p']:.3f} -> {verdict}"
        )

    echecs_a = [r["id"] for r in lignes_a if not r["hit_fiche"]]
    echecs_b = [r["id"] for r in lignes_b if not r["hit_fiche"]]
    print("\n[5] Pour comprendre (ne decide de rien)")
    print(f"    questions ratees sur la fiche, A : {echecs_a or 'aucune'}")
    print(f"    questions ratees sur la fiche, B : {echecs_b or 'aucune'}")
    print("    par type de question (fiche et section, A) :")
    for t, g in par_type(lignes_a).items():
        print(f"        {t} : {g['hit_fiche']}/{g['n']} fiche, {g['hit_section']}/{g['n']} section")
    avec_ete = sum("ete" in tokenize(t) for t in textes)
    print(f'    passages contenant le mot "ete" (retire en B) : {avec_ete} sur {len(chunks)}')

    SORTIE.write_text(
        json.dumps(
            {
                "n_questions": n,
                "nltk_version": nltk.__version__,
                "liste_nltk_normalisee": sorted(mots_vides),
                "reference_vecteurs_p1_4": reference,
                "A_sans_mots_vides": a,
                "B_liste_nltk": b,
                "alarme": alarme,
                "choix": {"version": gardee, "raison": raison},
                "test_des_signes": tests,
                "par_type_A": par_type(lignes_a),
                "par_type_B": par_type(lignes_b),
                "questions": {"A": lignes_a, "B": lignes_b},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultat ecrit dans {SORTIE.relative_to(RACINE)}")
    return 1 if alarme else 0


if __name__ == "__main__":
    sys.exit(main())
