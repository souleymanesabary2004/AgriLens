"""Controle de l'assemblage (P1.10c-1) : reclasseur eteint, on doit retrouver P1.6.

REGLE DE REUSSITE, ECRITE AVANT LA MESURE (24 decembre 2026)

Ce qu'on controle : la chaine de pipeline.py (build_chain), branchee sur les VRAIS outils de
recherche (index Chroma, BM25), avec l'interrupteur use_reranker eteint, redonne la recherche
hybride de P1.6. Aucun modele de langage n'est appele : un faux modele repond toujours la phrase
de refus, car seuls les passages choisis comptent ici. Aucun reclasseur n'est charge.

Questions : les 51 questions de validation avec reponse (07_rag_genai/eval/validation_v2.json).
Le jeu de test reste reserve a P3.9 : il n'est pas touche. Une seule mesure : aucun reglage n'est
modifie apres avoir vu le resultat.

Le controle est reussi si, et seulement si, les quatre conditions sont vraies :
1. pour chacune des 51 questions, les 5 passages rendus par la chaine sont identiques, dans le
   meme ordre, a ceux de hybrid_search(question, ..., k=5) ;
2. le nombre de questions dont la bonne fiche est dans les 5 premiers passages egale la valeur
   hit_fiche de P1.6 (lue dans hybrid_p1_6.json, pas recopiee) ;
3. le nombre de questions dont la bonne section est dans les 5 premiers passages egale la valeur
   hit_section de P1.6 (idem) ;
4. le faux modele est appele exactement une fois par question (51 fois), et la reponse
   indique reranker faux et seuil_applique faux pour chaque question.

Si une seule condition echoue : on s'arrete, on enquete, aucune conclusion n'est ecrite.
Le rang reciproque moyen de P1.6 n'est pas rejoue ici : il se calcule sur une liste plus
profonde que les 5 passages rendus par la chaine (il a ete verifie en P1.7).

Affichage : uniquement des identifiants et des nombres, jamais le texte d'une question.

Pre-requis : l'index Chroma existe (index_corpus.py) et hybrid_p1_6.json est present.
Usage : python scripts/check_pipeline_control.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai import store  # noqa: E402
from agrilens.genai.benchmark import K  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402
from agrilens.genai.hybrid import hybrid_search  # noqa: E402
from agrilens.genai.lexical import Bm25Index  # noqa: E402
from agrilens.genai.pipeline import K_FINAL, answer, build_chain  # noqa: E402
from agrilens.genai.prompt import REFUSAL  # noqa: E402
from agrilens.genai.retrieval_metrics import hit_at_k_fiche, hit_at_k_section  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
EVAL = RACINE / "07_rag_genai" / "eval"
VALIDATION = EVAL / "validation_v2.json"
REFERENCE_P1_6 = EVAL / "hybrid_p1_6.json"
MODELE_EMBEDDING = "gte-base"


class FauxModeleDeRefus:
    """Repond toujours la phrase de refus et compte ses appels."""

    def __init__(self) -> None:
        self.appels = 0

    def generate(self, system: str, user: str) -> dict:
        self.appels += 1
        return {"text": REFUSAL, "model": "faux-modele-de-refus"}


def main() -> int:
    if K != K_FINAL:
        print(f"ECHEC : K du banc ({K}) different de K_FINAL du pipeline ({K_FINAL}).")
        return 1
    chunks = chunk_corpus(CORPUS)
    passage = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    textes = {c.chunk_id: c.texte for c in chunks}
    questions = [
        q
        for q in json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
        if q["answerable"]
    ]
    reference = json.loads(REFERENCE_P1_6.read_text(encoding="utf-8"))["hybride"]
    print(f"{len(chunks)} passages, {len(questions)} questions de validation avec reponse")

    base = store.open_store(store.build_embeddings(MODELS[MODELE_EMBEDDING]), INDEX)
    if store.count_chunks(base) != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])

    def rech_semantique(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in store.search(base, question, k=n_passages)]

    def rech_lexicale(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in lexicale.search(question, k=n_passages)]

    faux_modele = FauxModeleDeRefus()
    chaine = build_chain(
        rechercher_vecteurs=rech_semantique,
        rechercher_mots=rech_lexicale,
        textes=textes,
        scorer=None,
        llm=faux_modele,
        min_score=0.0,
        seuil_soutien=0.5,
        use_reranker=False,
    )

    differentes: list[str] = []
    mal_etiquetees: list[str] = []
    hit_fiche = hit_section = 0
    for q in questions:
        reponse = answer(q["question"], chaine)
        attendu = [
            h.chunk_id for h in hybrid_search(q["question"], rech_semantique, rech_lexicale, k=K)
        ]
        if reponse["passages"] != attendu:
            differentes.append(q["id"])
        if reponse["reranker"] is not False or reponse["seuil_applique"] is not False:
            mal_etiquetees.append(q["id"])
        classement = [passage[i] for i in reponse["passages"]]
        hit_fiche += bool(hit_at_k_fiche(classement, q["fiches_attendues"], K))
        hit_section += bool(
            hit_at_k_section(classement, q["fiches_attendues"], q["sections_attendues"], K)
        )

    n = len(questions)
    conditions = {
        "1. memes passages que hybrid_search(k=5), question par question": not differentes,
        "2. bonne fiche dans les 5 : egale a P1.6": hit_fiche == reference["hit_fiche"],
        "3. bonne section dans les 5 : egale a P1.6": hit_section == reference["hit_section"],
        "4. un appel du faux modele par question, reranker et seuil non appliques": (
            faux_modele.appels == n and not mal_etiquetees
        ),
    }
    print(f"\npassages identiques a hybrid_search : {n - len(differentes)} sur {n}")
    print(f"bonne fiche dans les 5     : {hit_fiche} sur {n} (P1.6 : {reference['hit_fiche']})")
    print(f"bonne section dans les 5   : {hit_section} sur {n} (P1.6 : {reference['hit_section']})")
    print(f"appels du faux modele      : {faux_modele.appels} (attendu : {n})")
    if differentes:
        print("questions aux passages differents :", ", ".join(differentes))
    if mal_etiquetees:
        print("questions mal etiquetees :", ", ".join(mal_etiquetees))
    print()
    for nom, reussi in conditions.items():
        print(("OK     " if reussi else "ECHEC  ") + nom)
    if all(conditions.values()):
        print(
            "\nCONTROLE REUSSI : reclasseur eteint, la chaine redonne la recherche hybride de P1.6."
        )
        return 0
    print("\nCONTROLE ECHOUE : on s'arrete et on enquete, aucune conclusion.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
