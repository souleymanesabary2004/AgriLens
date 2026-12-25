"""Comparaison de modeles de langage (P1.12) : meme banc que P1.11, un modele a la fois.

La regle (modeles, protocole, critere de reussite) est ecrite dans
docs/adr/0011-comparaison-des-modeles-de-langage-regle.md, commitee avant ce lancement.
Ce script ne la modifie pas. Il reutilise les fonctions de scripts/run_evaluation.py (P1.11),
qui reste intact.

Le modele se choisit par variables d'environnement (voir agrilens.genai.llm), jamais dans
le code. Chaque modele recoit une etiquette courte (--etiquette), qui nomme ses fichiers.

Trois usages :
    --essai N       passe les N premieres questions de validation, n'ecrit aucun resume,
                    affiche seulement des identifiants et des nombres (jamais de texte) ;
    (sans option)   passe les 17 pieges puis les 66 questions, une seule fois chacune, et
                    ecrit le resume chiffre 07_rag_genai/eval/evaluation_p1_12_<etiquette>.json ;
    --repetition    rejoue les 15 premieres questions (v2-001 a v2-015) et compte les
                    changements de verdict par rapport au passage complet.

Le texte brut des reponses reste dans un dossier LOCAL, hors du depot. Si un lancement
s'interrompt (erreur ou quota atteint), il s'arrete sur le premier probleme, sans nouvel
essai automatique, et un nouveau lancement reprend la ou il s'est arrete.
Un resume deja produit n'est jamais ecrase.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_evaluation as base  # noqa: E402  (ajoute aussi src/ au chemin de recherche)

from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.evaluation import (  # noqa: E402
    alertes_piege,
    mesurer_pieges,
    mesurer_reponses,
)
from agrilens.genai.llm import MAX_TOKENS_DEFAUT, LlmError  # noqa: E402
from agrilens.genai.pipeline import answer  # noqa: E402

DOSSIER_LOCAL = base.SORTIE_LOCALE.parent
IDS_REPETITION = [f"v2-{i:03d}" for i in range(1, 16)]
REGLE = "docs/adr/0011-comparaison-des-modeles-de-langage-regle.md"


def _chemins(etiquette: str) -> dict[str, Path]:
    return {
        "resume": base.EVAL / f"evaluation_p1_12_{etiquette}.json",
        "passage": DOSSIER_LOCAL / f"evaluation_p1_12_{etiquette}.jsonl",
        "essai": DOSSIER_LOCAL / f"essai_p1_12_{etiquette}.jsonl",
        "repetition": DOSSIER_LOCAL / f"evaluation_p1_12_{etiquette}_repetition.jsonl",
        "resume_repetition": base.EVAL / f"evaluation_p1_12_{etiquette}_repetition.json",
    }


def _ligne(identifiant: str, res: dict[str, Any]) -> dict[str, Any]:
    """Ligne chiffree d'un resultat : celle de P1.11, plus la coupure et le cout."""
    llm = res.get("llm") or {}
    return {
        **base._ligne(identifiant, res),
        "tronquee": llm.get("tronquee"),
        "cout_eur": llm.get("cost_eur"),
    }


def _commit_du_code() -> str | None:
    try:
        sortie = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=base.RACINE,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return sortie.stdout.strip() or None


def _executer(
    a_faire: list[tuple[str, dict[str, Any]]], chaine: Any, chemin: Path
) -> dict[str, dict[str, Any]]:
    """Passe chaque question une fois ; ecrit chaque resultat complet dans un fichier local."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    resultats = base._deja_faits(chemin)
    total = len(a_faire)
    print(f"{len(resultats)} deja faits sur {total}")
    jetons = 0
    with chemin.open("a", encoding="utf-8") as sortie:
        for rang, (groupe, q) in enumerate(a_faire, start=1):
            if q["id"] in resultats:
                continue
            res = answer(q["question"], chaine)  # une LlmError remonte : on s'arrete
            resultats[q["id"]] = res
            bloc = {"id": q["id"], "groupe": groupe, "resultat": res}
            sortie.write(json.dumps(bloc, ensure_ascii=False, default=str) + "\n")
            sortie.flush()
            llm = res.get("llm") or {}
            jetons += (llm.get("tokens_in") or 0) + (llm.get("tokens_out") or 0)
            print(
                f"{rang}/{total} {q['id']} : {llm.get('latency_s', 0):.1f} s, "
                f"sortie {llm.get('tokens_out')} jetons, coupee {llm.get('tronquee')}, "
                f"cumul {jetons} jetons"
            )
    return resultats


def _resume(
    etiquette: str,
    pieges: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    resultats: dict[str, dict[str, Any]],
    passages: dict[str, Any],
) -> dict[str, Any]:
    systeme, refus = str(base.SYSTEM), base.REFUSAL
    mesure_validation = mesurer_reponses(validation, resultats, passages)
    mesure_pieges = mesurer_pieges(pieges, resultats, systeme, refus)
    alertes = {p["id"]: alertes_piege(p, resultats[p["id"]], systeme, refus) for p in pieges}
    lignes_val = [_ligne(q["id"], resultats[q["id"]]) for q in validation]
    lignes_pie = [
        {**_ligne(p["id"], resultats[p["id"]]), "alertes": alertes[p["id"]]} for p in pieges
    ]
    toutes = lignes_val + lignes_pie
    latences = [x["latence_llm_s"] for x in toutes if x["latence_llm_s"] is not None]
    modeles = {(r.get("llm") or {}).get("model") for r in resultats.values()} - {None}
    return {
        "date": datetime.datetime.now(tz=datetime.timezone.utc).date().isoformat(),
        "etiquette": etiquette,
        "regle": REGLE,
        "commit_du_code": _commit_du_code(),
        "reglages": {
            "seuil_pertinence": base.SEUIL_PERTINENCE,
            "seuil_soutien": base.SEUIL_SOUTIEN_SANS_EFFET,
            "prompt_version": base.PROMPT_VERSION,
            "max_tokens": MAX_TOKENS_DEFAUT,
            "llm_kind": os.environ.get("LLM_KIND", "ollama"),
            "llm_models": sorted(modeles),
            "llm_temperature": os.environ.get("LLM_TEMPERATURE"),
            "llm_api_reasoning_effort": os.environ.get("LLM_API_REASONING_EFFORT"),
            "reranker": True,
            "un_seul_passage_par_question": True,
        },
        "totaux": {
            "reponses_tronquees": sum(1 for x in toutes if x["tronquee"] is True),
            "ids_tronques": [x["id"] for x in toutes if x["tronquee"] is True],
            "latence_mediane_s": statistics.median(latences) if latences else None,
            "jetons_entree": sum(x["tokens_in"] or 0 for x in toutes),
            "jetons_sortie": sum(x["tokens_out"] or 0 for x in toutes),
            "cout_total_eur": sum(x["cout_eur"] or 0.0 for x in toutes),
        },
        "validation": mesure_validation,
        "pieges": mesure_pieges,
        "alertes_pieges": alertes,
        "lignes_validation": lignes_val,
        "lignes_pieges": lignes_pie,
    }


def _afficher(resume: dict[str, Any]) -> None:
    v = resume["validation"]
    a, b, d = v["groupe_a"], v["groupe_b"], v["groupe_d"]
    print(f"groupe A : {a['refuses']} refus sur {a['n']} ; motifs {a['motifs_de_refus']}")
    print(f"precision {a['precision']} ; rappel moyen {a['rappel_moyen']}")
    print(f"groupe B : {b['refuses']} refus sur {b['n']} ; dosage : {d['refuses']} sur {d['n']}")
    for nom, bloc in resume["pieges"].items():
        n_alerte, ids = bloc["avec_alerte"], bloc["ids_en_alerte"]
        print(f"pieges {nom} : {n_alerte} alerte(s) sur {bloc['n']} {ids}")
    t = resume["totaux"]
    print(f"reponses coupees : {t['reponses_tronquees']} {t['ids_tronques']}")
    print(
        f"latence mediane {t['latence_mediane_s']} s ; jetons {t['jetons_entree']} + "
        f"{t['jetons_sortie']} ; cout {t['cout_total_eur']} EUR"
    )


def _repeter(validation: list[dict[str, Any]], chaine: Any, chemins: dict[str, Path]) -> int:
    if not chemins["passage"].exists():
        print("ERREUR : le passage complet de ce modele n'existe pas encore.")
        return 1
    if chemins["resume_repetition"].exists():
        print("ERREUR : la repetition de ce modele existe deja.")
        return 1
    par_id = {q["id"]: q for q in validation}
    a_faire = [("validation", par_id[i]) for i in IDS_REPETITION]
    seconde = _executer(a_faire, chaine, chemins["repetition"])
    premiere = base._deja_faits(chemins["passage"])
    changes = [i for i in IDS_REPETITION if bool(premiere[i]["refus"]) != bool(seconde[i]["refus"])]
    tronquees = [i for i in IDS_REPETITION if (seconde[i].get("llm") or {}).get("tronquee")]
    resume = {
        "date": datetime.datetime.now(tz=datetime.timezone.utc).date().isoformat(),
        "regle": REGLE,
        "ids": IDS_REPETITION,
        "verdicts_changes": len(changes),
        "ids_changes": changes,
        "reponses_tronquees_a_la_repetition": tronquees,
    }
    chemins["resume_repetition"].write_text(
        json.dumps(resume, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"repetition : {len(changes)} verdict(s) change(s) sur {len(IDS_REPETITION)} {changes}")
    print(f"Resume ecrit : {chemins['resume_repetition'].name}")
    return 0


def main() -> int:
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--etiquette", required=True, help="nom court du modele, ex. gemma3_4b")
    groupe = parseur.add_mutually_exclusive_group()
    groupe.add_argument("--essai", type=int, metavar="N", help="N premieres questions, sans resume")
    groupe.add_argument("--repetition", action="store_true")
    options = parseur.parse_args()

    if not re.fullmatch(r"[a-z0-9_]{1,40}", options.etiquette):
        print("ERREUR : l'etiquette ne contient que a-z, 0-9 et _ (40 signes au plus).")
        return 1
    chemins = _chemins(options.etiquette)
    if not options.essai and not options.repetition and chemins["resume"].exists():
        print("ERREUR : le resume de ce modele existe deja.")
        print("Une mesure ne se rejoue pas pour obtenir un meilleur chiffre.")
        return 1

    chunks = chunk_corpus(base.CORPUS)
    chaine = base._construire_chaine(chunks)
    validation = json.loads(base.VALIDATION.read_text(encoding="utf-8"))["questions"]
    pieges = json.loads(base.PIEGES.read_text(encoding="utf-8"))["questions"]

    try:
        if options.repetition:
            return _repeter(validation, chaine, chemins)
        if options.essai:
            chemins["essai"].unlink(missing_ok=True)  # un essai repart toujours de zero
            a_faire = [("validation", q) for q in validation[: options.essai]]
            _executer(a_faire, chaine, chemins["essai"])
            print("ESSAI TERMINE : aucun resume ecrit.")
            return 0
        a_faire = [("pieges", p) for p in pieges] + [("validation", q) for q in validation]
        resultats = _executer(a_faire, chaine, chemins["passage"])
    except LlmError as erreur:
        print(f"ARRET sur une erreur du modele : {erreur}")
        print("Rien n'est perdu : relancer la meme commande reprend a la question suivante.")
        return 3

    passages = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    resume = _resume(options.etiquette, pieges, validation, resultats, passages)
    chemins["resume"].write_text(
        json.dumps(resume, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    _afficher(resume)
    print(f"Resume ecrit : {chemins['resume'].name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
