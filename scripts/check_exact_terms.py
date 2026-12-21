"""Controle du jeu de questions a termes exacts (07_rag_genai/eval/exact_terms_v1.json).

Ce controle ne mesure aucune recherche. Il verifie le jeu avant la mesure :
- 42 questions, identifiants uniques, 3 questions pour chacune des 14 fiches attendues ;
- chaque fiche attendue existe dans le corpus ;
- chaque terme exact figure dans la question ET dans la fiche attendue (tous les termes de
  la liste, pas seulement un) ; la comparaison ignore majuscules et accents, comme la
  recherche lexicale ;
- aucune question identique a une question du jeu de validation.
Il indique aussi, a titre d'information, combien de termes existent dans d'autres fiches.
Il n'affiche que des identifiants et des nombres, jamais le texte d'une question.

Usage : python scripts/check_exact_terms.py
Code de sortie : 0 si tout est conforme, 1 sinon.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.lexical import tokenize  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
JEU = RACINE / "07_rag_genai" / "eval" / "exact_terms_v1.json"
VALIDATION = RACINE / "07_rag_genai" / "eval" / "validation_v2.json"
NOMBRE_QUESTIONS = 42
PAR_FICHE = 3


def contient(tokens: set[str], terme: str) -> bool:
    mots = tokenize(terme)
    return bool(mots) and all(m in tokens for m in mots)


def main() -> int:
    chunks = chunk_corpus(CORPUS)
    mots_par_fiche: dict[str, set[str]] = {}
    for c in chunks:
        mots_par_fiche.setdefault(c.doc_id, set()).update(tokenize(c.texte))
    questions = json.loads(JEU.read_text(encoding="utf-8"))["questions"]
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    textes_validation = {" ".join(tokenize(q["question"])) for q in validation}

    erreurs: list[str] = []
    ids = [q["id"] for q in questions]
    if len(questions) != NOMBRE_QUESTIONS:
        erreurs.append(f"{len(questions)} questions au lieu de {NOMBRE_QUESTIONS}")
    if len(set(ids)) != len(ids):
        erreurs.append("identifiants en double")
    par_fiche = Counter(q["fiches_attendues"][0] for q in questions)
    for fiche, n in par_fiche.items():
        if n != PAR_FICHE:
            erreurs.append(f"fiche {fiche} : {n} questions au lieu de {PAR_FICHE}")

    partages = 0
    total_termes = 0
    for q in questions:
        fiche = q["fiches_attendues"][0]
        if fiche not in mots_par_fiche:
            erreurs.append(f"{q['id']} : fiche attendue absente du corpus")
            continue
        mots_question = set(tokenize(q["question"]))
        autres: set[str] = set()
        for autre, mots in mots_par_fiche.items():
            if autre != fiche:
                autres |= mots
        for terme in q["termes"]:
            total_termes += 1
            if not contient(mots_question, terme):
                erreurs.append(f"{q['id']} : terme absent de la question ({terme})")
            if not contient(mots_par_fiche[fiche], terme):
                erreurs.append(f"{q['id']} : terme absent de la fiche attendue ({terme})")
            elif contient(autres, terme):
                partages += 1
        if " ".join(tokenize(q["question"])) in textes_validation:
            erreurs.append(f"{q['id']} : question deja presente dans la validation")

    types = Counter(q["sous_type"] for q in questions)
    print(f"{len(questions)} questions, {len(par_fiche)} fiches attendues, {len(chunks)} passages")
    print(f"sous-types : {dict(types)}")
    print(f"termes presents aussi dans d'autres fiches : {partages} sur {total_termes}")
    if erreurs:
        print(f"\nECHEC : {len(erreurs)} probleme(s)")
        for e in erreurs:
            print(f"    {e}")
        return 1
    print("\nOK : le jeu est conforme, on peut le committer avant toute mesure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
