"""Mesure de la qualite du reranker retenu (P1.7), sur la validation et les termes exacts.

REGLE DE REUSSITE, ECRITE AVANT LA MESURE (22 decembre 2026)

Ce qu'on compare, sur exactement les memes questions et les memes 20 candidats :
- AVANT : la recherche hybride seule (P1.6), ses 20 candidats dans l'ordre de la fusion ;
- APRES : les memes 20 candidats reclasses par le reranker retenu (ADR 0006,
  antoinelouis/crossencoder-me5-small-mmarcoFR, revision figee), puis les 5 premiers gardes.
Les deux jeux de questions : les 51 questions de validation avec reponse
(07_rag_genai/eval/validation_v2.json) et les 42 questions a termes exacts
(07_rag_genai/eval/exact_terms_v1.json), soit 93 questions. Le jeu de test reste reserve a
P3.9 : il n'est pas touche. Une seule mesure : aucun reglage (nombre de candidats, modele,
questions) n'est modifie apres avoir vu les resultats.

Mesures (la fiche est la bonne fiche ; la section n'est notee que sur la validation, le jeu a
termes exacts n'ayant pas de section attendue) :
- taux de reussite parmi les 5 premiers passages (Hit Rate@5), pour la fiche, puis pour la
  section ;
- taux de reussite en premiere position (Hit@1) : la bonne fiche est-elle le premier passage ;
- rang reciproque moyen (Mean Reciprocal Rank, MRR), cherche dans la liste des 20 candidats ;
- le rang de la bonne fiche dans la liste des 20, avant et apres, question par question.

1. Controle de depart : la recherche hybride seule, recalculee ici, doit redonner exactement les
   chiffres de P1.6 (hybrid_p1_6.json) et de P1.6 bis (exact_terms_p1_6bis.json), sinon on
   s'arrete avant toute conclusion.
2. Contrat de non-regression, jeu par jeu : le reranker perd au plus 1 question sur la fiche
   (parmi les 5 premiers), au plus 1 sur la section (validation seulement) et au plus 0,05 de
   rang reciproque moyen, par rapport a la recherche hybride seule. Si une seule condition n'est
   pas tenue, le contrat est rompu : on le dit et on decide a part, sans retoucher cette mesure.
3. Mesure principale : le rang de la bonne fiche, question par question, sur les 93 questions
   reunies : combien montent, combien descendent, combien ne bougent pas.
4. Jeu sature : si moins de 6 questions peuvent encore monter (la bonne fiche n'est pas deja en
   premiere position avant le reranking), un gain ne peut plus etre demontre : il faut au moins
   6 montees contre 0 descente pour que le test des signes exact atteigne p = 0,031. On le dit
   alors tel quel et on n'ecrit aucune conclusion de gain.
5. Gain demontre seulement si le jeu n'est pas sature ET que le contrat est tenu sur les deux
   jeux ET que le test des signes exact (bilateral, seuil de 5 %) sur les montees et les
   descentes donne un ecart ET qu'il y a plus de montees que de descentes. Si l'ecart est en
   faveur de la recherche hybride seule, on dit que le reranker fait moins bien. Dans tous les
   autres cas : gain non demontre.
6. Alarme : si le reranker ne renvoie pas exactement les memes 20 passages (un passage perdu ou
   ajoute), on suspecte un defaut de notre code et on enquete avant de conclure.
7. Temps : le temps du reranker par question (20 couples), sur cette machine, mediane et
   maximum, rapporte tel quel. Une question d'echauffement, non chronometree, est faite avant.
8. Affichage : uniquement des identifiants et des nombres, jamais le texte d'une question de
   validation.
9. Limites ecrites d'avance : les deux jeux sont deja presque satures avant le reranking (rang
   reciproque moyen de l'ordre de 0,94 et 0,98), donc un verdict "gain non demontre" ou "jeu
   sature" est probable ; il ne dirait rien de la qualite du reranker sur des questions plus
   difficiles. Le modele a ete entraine sur des questions generales traduites, pas sur des
   fiches agricoles.

Pre-requis : l'index Chroma existe, les resultats de P1.6 et de P1.6 bis sont presents.
Usage : python scripts/measure_rerank.py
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
from agrilens.genai.benchmark import SEUIL_P, K  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.cross_encoder import CrossEncoderScorer  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402
from agrilens.genai.hybrid import PROFONDEUR, hybrid_search  # noqa: E402
from agrilens.genai.lexical import Bm25Index  # noqa: E402
from agrilens.genai.rerank import rerank  # noqa: E402
from agrilens.genai.retrieval_metrics import (  # noqa: E402
    hit_at_k_fiche,
    hit_at_k_section,
    reciprocal_rank_fiche,
    sign_test_p_value,
)

CORPUS = RACINE / "07_rag_genai" / "corpus"
INDEX = RACINE / "07_rag_genai" / "index"
EVAL = RACINE / "07_rag_genai" / "eval"
VALIDATION = EVAL / "validation_v2.json"
TERMES_EXACTS = EVAL / "exact_terms_v1.json"
REFERENCE_P1_6 = EVAL / "hybrid_p1_6.json"
REFERENCE_P1_6BIS = EVAL / "exact_terms_p1_6bis.json"
SORTIE = EVAL / "rerank_p1_7.json"
MODELE_EMBEDDING = "gte-base"
PERTE_MAX_QUESTIONS = 1
PERTE_MAX_MRR = 0.05
GAINS_MINIMUM = 6  # montees necessaires pour que le test des signes puisse conclure
ABSENT = math.inf


def rang_fiche(ids: list[str], fiches: list[str], passage: dict) -> float:
    """Rang (a partir de 1) du premier passage d'une bonne fiche ; infini s'il n'y en a pas."""
    for rang, chunk_id in enumerate(ids, start=1):
        if passage[chunk_id][0] in fiches:
            return rang
    return ABSENT


def ligne(q: dict, ids: list[str], passage: dict, avec_section: bool) -> dict:
    """Mesures d'une question pour un classement (liste d'identifiants de passages)."""
    classement = [passage[i] for i in ids]
    fiches = q["fiches_attendues"]
    rang = rang_fiche(ids, fiches, passage)
    resultat = {
        "id": q["id"],
        "hit_fiche": hit_at_k_fiche(classement, fiches, K),
        "hit_1": rang == 1,
        "rr": reciprocal_rank_fiche(classement, fiches),
        "rang_fiche": None if rang == ABSENT else rang,
        "top5": ids[:K],
    }
    if avec_section:
        resultat["hit_section"] = hit_at_k_section(classement, fiches, q["sections_attendues"], K)
    return resultat


def resume(lignes: list[dict], avec_section: bool) -> dict:
    n = len(lignes)
    sortie = {
        "n": n,
        "hit_fiche": sum(r["hit_fiche"] for r in lignes),
        "hit_1": sum(r["hit_1"] for r in lignes),
        "mrr_fiche": sum(r["rr"] for r in lignes) / n,
    }
    if avec_section:
        sortie["hit_section"] = sum(r["hit_section"] for r in lignes)
    return sortie


def rang(r: dict) -> float:
    return ABSENT if r["rang_fiche"] is None else r["rang_fiche"]


def afficher(nom: str, r: dict) -> None:
    section = f" | section {r['hit_section']}/{r['n']}" if "hit_section" in r else ""
    en_tete = f" | en tete {r['hit_1']}/{r['n']}" if "hit_1" in r else ""
    print(
        f"    {nom} : fiche {r['hit_fiche']}/{r['n']}{section}{en_tete}"
        f" | rang reciproque moyen {r['mrr_fiche']:.3f}"
    )


def egale(mesure: dict, reference: dict) -> bool:
    cles = [c for c in ("hit_fiche", "hit_section") if c in mesure and c in reference]
    return all(mesure[c] == reference[c] for c in cles) and math.isclose(
        mesure["mrr_fiche"], reference["mrr_fiche"], abs_tol=1e-6
    )


def contrat(avant: dict, apres: dict) -> dict:
    pertes = {
        "fiche": avant["hit_fiche"] - apres["hit_fiche"],
        "mrr": avant["mrr_fiche"] - apres["mrr_fiche"],
    }
    conditions = {
        "fiche": pertes["fiche"] <= PERTE_MAX_QUESTIONS,
        "mrr": pertes["mrr"] <= PERTE_MAX_MRR + 1e-9,
    }
    if "hit_section" in avant:
        pertes["section"] = avant["hit_section"] - apres["hit_section"]
        conditions["section"] = pertes["section"] <= PERTE_MAX_QUESTIONS
    return {"pertes": pertes, "conditions": conditions, "tenu": all(conditions.values())}


def main() -> int:
    chunks = chunk_corpus(CORPUS)
    passage = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    textes = {c.chunk_id: c.texte for c in chunks}
    jeux = {
        "validation": (
            [
                q
                for q in json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
                if q["answerable"]
            ],
            True,
        ),
        "termes_exacts": (
            json.loads(TERMES_EXACTS.read_text(encoding="utf-8"))["questions"],
            False,
        ),
    }
    references = {
        "validation": json.loads(REFERENCE_P1_6.read_text(encoding="utf-8"))["hybride"],
        "termes_exacts": json.loads(REFERENCE_P1_6BIS.read_text(encoding="utf-8"))["hybride"],
    }
    total = sum(len(q) for q, _ in jeux.values())
    print(f"{len(chunks)} passages, {total} questions ({len(jeux['validation'][0])} validation)")

    base = store.open_store(store.build_embeddings(MODELS[MODELE_EMBEDDING]), INDEX)
    if store.count_chunks(base) != len(chunks):
        print("ECHEC : l'index ne contient pas tous les passages (relancer index_corpus.py)")
        return 1
    lexicale = Bm25Index([c.chunk_id for c in chunks], [c.texte for c in chunks])

    def rech_semantique(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in store.search(base, question, k=n_passages)]

    def rech_lexicale(question: str, n_passages: int) -> list[str]:
        return [h.chunk_id for h in lexicale.search(question, k=n_passages)]

    debut = time.perf_counter()
    scorer = CrossEncoderScorer()
    print(f"modele charge en {time.perf_counter() - debut:.1f} s : {scorer.modele}")
    print(f"revision : {scorer.revision}")
    scorer("question d'echauffement", ["passage un", "passage deux"])  # non chronometre

    avant, apres, complet, temps, alarmes = {}, {}, {}, {}, []
    for nom, (questions, avec_section) in jeux.items():
        avant[nom], apres[nom], complet[nom], temps[nom] = [], [], [], []
        for q in questions:
            texte = q["question"]
            fusion = hybrid_search(texte, rech_semantique, rech_lexicale, k=2 * PROFONDEUR)
            ids_40 = [h.chunk_id for h in fusion]
            candidats = ids_40[:PROFONDEUR]
            debut = time.perf_counter()
            reclasses = rerank(texte, candidats, textes, scorer, k=len(candidats))
            temps[nom].append((time.perf_counter() - debut) * 1000)
            ids_apres = [h.chunk_id for h in reclasses]
            if sorted(ids_apres) != sorted(candidats):
                alarmes.append(q["id"])
            complet[nom].append(ligne(q, ids_40, passage, avec_section))
            avant[nom].append(ligne(q, candidats, passage, avec_section))
            apres[nom].append(ligne(q, ids_apres, passage, avec_section))

    print("\n[0] Controle de depart : la recherche hybride seule doit egaler P1.6 et P1.6 bis")
    for nom, (_, avec_section) in jeux.items():
        mesure = resume(complet[nom], avec_section)
        afficher(f"{nom:<13} recalcule", mesure)
        afficher(f"{nom:<13} reference", {**references[nom], "n": mesure["n"]})
        if not egale(mesure, references[nom]):
            print("    ECHEC : la recherche hybride ne redonne pas les chiffres connus. Arret.")
            return 1
    print("    OK : identique aux mesures precedentes")

    r_avant = {nom: resume(avant[nom], jeux[nom][1]) for nom in jeux}
    r_apres = {nom: resume(apres[nom], jeux[nom][1]) for nom in jeux}
    print("\n[1] Resultats, dans la liste des 20 candidats (avant = hybride seule)")
    for nom in jeux:
        print(f"  {nom} ({r_avant[nom]['n']} questions)")
        afficher("avant (hybride seule)   ", r_avant[nom])
        afficher("apres (avec reranker)   ", r_apres[nom])

    toutes_avant = [r for nom in jeux for r in avant[nom]]
    toutes_apres = [r for nom in jeux for r in apres[nom]]
    peuvent_monter = sum(1 for r in toutes_avant if rang(r) != 1)
    sature = peuvent_monter < GAINS_MINIMUM
    print("\n[2] Jeu sature ?")
    print(
        f"    questions dont la bonne fiche n'est pas deja en tete : {peuvent_monter}"
        f" (minimum {GAINS_MINIMUM}) -> {'JEU SATURE' if sature else 'non sature'}"
    )

    contrats = {nom: contrat(r_avant[nom], r_apres[nom]) for nom in jeux}
    tenu = all(c["tenu"] for c in contrats.values())
    print("\n[3] Contrat de non-regression, jeu par jeu")
    for nom, c in contrats.items():
        p = c["pertes"]
        detail = f"fiche {-p['fiche']:+d}, "
        detail += f"section {-p['section']:+d}, " if "section" in p else ""
        detail += f"rang reciproque moyen {-p['mrr']:+.3f}"
        print(f"    {nom} : variation de {detail} -> {'tenu' if c['tenu'] else 'ROMPU'}")
    print(f"    VERDICT : {'CONTRAT TENU' if tenu else 'CONTRAT ROMPU'}")

    montees = [(a["id"], rang(a), rang(b)) for a, b in zip(toutes_avant, toutes_apres, strict=True)]
    hausses = [(i, x, y) for i, x, y in montees if y < x]
    baisses = [(i, x, y) for i, x, y in montees if y > x]
    egalite = len(montees) - len(hausses) - len(baisses)
    p_valeur = sign_test_p_value(len(hausses), len(baisses))
    ecart = p_valeur < SEUIL_P
    print(f"\n[4] Rang de la bonne fiche, question par question ({total} questions)")
    print(
        f"    montent {len(hausses)} | descendent {len(baisses)} | inchangees {egalite}"
        f" | test des signes p = {p_valeur:.3f} -> {'ecart demontre' if ecart else 'non prouve'}"
    )

    if sature:
        gain = "jeu sature, aucun gain demontrable"
    elif tenu and ecart and len(hausses) > len(baisses):
        gain = "gain demontre"
    elif ecart and len(baisses) > len(hausses):
        gain = "le reranker fait moins bien, ecart demontre"
    else:
        gain = "gain non demontre"
    print(f"\n[5] VERDICT SUR LE GAIN : {gain}")

    def fmt(x: float) -> str:
        return "absente" if x == ABSENT else str(int(x))

    print("\n[6] Questions dont le rang change (identifiant : avant -> apres)")
    print(f"    montent : {[f'{i}: {fmt(x)} -> {fmt(y)}' for i, x, y in hausses] or 'aucune'}")
    print(f"    descendent : {[f'{i}: {fmt(x)} -> {fmt(y)}' for i, x, y in baisses] or 'aucune'}")

    print("\n[7] Alarme (defaut de code probable)")
    print(f"    questions ou les 20 passages ne sont pas les memes : {alarmes or 'aucune'}")

    print("\n[8] Temps du reranker par question (20 couples), en millisecondes")
    tous_temps = [t for nom in jeux for t in temps[nom]]
    chiffres = {
        "mediane": statistics.median(tous_temps),
        "moyenne": statistics.mean(tous_temps),
        "maximum": max(tous_temps),
    }
    print(
        f"    mediane {chiffres['mediane']:.0f} | moyenne {chiffres['moyenne']:.0f}"
        f" | maximum {chiffres['maximum']:.0f}"
    )

    SORTIE.write_text(
        json.dumps(
            {
                "n_questions": total,
                "modele": scorer.modele,
                "revision": scorer.revision,
                "reglages": {"candidats": PROFONDEUR, "k": K, "longueur_max": scorer.longueur_max},
                "avant": r_avant,
                "apres": r_apres,
                "jeu_sature": sature,
                "questions_pouvant_monter": peuvent_monter,
                "contrat": {
                    "verdict": "tenu" if tenu else "rompu",
                    "par_jeu": contrats,
                },
                "rangs": {
                    "montent": len(hausses),
                    "descendent": len(baisses),
                    "inchangees": egalite,
                    "p": p_valeur,
                    "ids_montent": [i for i, _, _ in hausses],
                    "ids_descendent": [i for i, _, _ in baisses],
                },
                "verdict_gain": gain,
                "alarme": alarmes,
                "temps_ms": chiffres,
                "questions": {"avant": avant, "apres": apres},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultat ecrit dans {SORTIE.relative_to(RACINE)}")
    return 0 if (tenu and not alarmes) else 1


if __name__ == "__main__":
    sys.exit(main())
