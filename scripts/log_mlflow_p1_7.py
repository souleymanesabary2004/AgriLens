"""Enregistre dans MLflow les mesures P1.7 : temps des deux rerankers et qualite du reranker.

Ce script ne refait AUCUNE mesure : il lit les fichiers de resultats deja ecrits par
scripts/measure_reranker_latency.py et scripts/measure_rerank.py, et cree un run MLflow par
mesure. Il ne charge aucun modele. Les fichiers JSON restent la source ; MLflow sert a les
retrouver et a les comparer dans une meme interface.

Runs crees (experience "p1-7-reranker") :
- p1-7-latence-gte-multilingual-reranker-base et p1-7-latence-crossencoder-me5-small-mmarcoFR :
  temps de 20 couples (question, passage), regle ecrite avant la mesure ;
- p1-7-hybride-seule-validation, p1-7-avec-reranker-validation,
  p1-7-hybride-seule-termes-exacts et p1-7-avec-reranker-termes-exacts : qualite avant et apres
  reranking, si le fichier rerank_p1_7.json existe.

Chaque run garde en etiquette le commit qui contient la regle ecrite avant la mesure.
Relancer le script ne cree pas de doublon : un run qui existe deja est ignore.

Usage : python scripts/log_mlflow_p1_7.py
La base MLflow (mlflow.db) et ses fichiers (mlartifacts) ne sont pas versionnes dans Git.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

EVAL = RACINE / "07_rag_genai" / "eval"
LATENCE_GTE = EVAL / "reranker_latency_p1_7_gte-multilingual-reranker-base.json"
LATENCE_ME5 = EVAL / "reranker_latency_p1_7_crossencoder-me5-small-mmarcoFR.json"
QUALITE = EVAL / "rerank_p1_7.json"
EXPERIENCE = "p1-7-reranker"
BASE_MLFLOW = RACINE / "mlflow.db"
ARTEFACTS_MLFLOW = RACINE / "mlartifacts" / EXPERIENCE
COMMIT_REGLE_LATENCE = "737a2da"


def commit_du_fichier(chemin: str) -> str:
    """Dernier commit qui a modifie un fichier (la regle est dans son en-tete)."""
    try:
        sortie = subprocess.run(
            ["git", "log", "-1", "--format=%h", "--", chemin],
            cwd=RACINE,
            capture_output=True,
            text=True,
            check=True,
        )
        return sortie.stdout.strip() or "inconnu"
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def nombres(resume: dict) -> dict[str, float]:
    """Garde seulement les nombres d'un resume (les listes et les textes sont ignores)."""
    return {
        cle: float(valeur)
        for cle, valeur in resume.items()
        if isinstance(valeur, int | float) and not isinstance(valeur, bool)
    }


def runs_latence() -> list[dict]:
    runs = []
    for fichier, decision in (
        (LATENCE_GTE, "ecarte : seuil de 2 secondes depasse"),
        (LATENCE_ME5, "retenu par la regle (modele de repli)"),
    ):
        mesure = json.loads(fichier.read_text(encoding="utf-8"))
        infos, reglage, temps = mesure["infos"], mesure["reglage"], mesure["temps"]
        runs.append(
            {
                "nom": f"p1-7-latence-{infos['modele'].split('/')[-1]}",
                "parametres": {
                    "modele": infos["modele"],
                    "revision": infos["revision"],
                    "paires": reglage["paires"],
                    "questions": reglage["questions"],
                    "repetitions": reglage["repetitions"],
                    "longueur_max": reglage["longueur_max"],
                    "seuil_s": reglage["seuil_s"],
                    "fils_de_calcul": infos["threads_torch"],
                },
                "metriques": {
                    "mediane_s": temps["mediane_s"],
                    "moyenne_s": temps["moyenne_s"],
                    "min_s": temps["min_s"],
                    "max_s": temps["max_s"],
                    "chargement_s": infos["chargement_s"],
                    "longueur_moyenne_jetons": mesure["longueur_moyenne_jetons"],
                },
                "etiquettes": {
                    "etape": "P1.7",
                    "adr": "0006",
                    "commit_regle_ecrite_avant_mesure": COMMIT_REGLE_LATENCE,
                    "decision": decision,
                },
                "fichier": fichier,
            }
        )
    return runs


def runs_qualite() -> list[dict]:
    """Runs avant/apres reranking, seulement si le fichier de resultats existe."""
    if not QUALITE.exists():
        return []
    mesure = json.loads(QUALITE.read_text(encoding="utf-8"))
    commit = commit_du_fichier("scripts/measure_rerank.py")
    etiquettes = {
        "etape": "P1.7",
        "adr": "0006",
        "commit_regle_ecrite_avant_mesure": commit,
        "contrat": mesure["contrat"]["verdict"],
        "jeu_sature": str(mesure["jeu_sature"]),
        "verdict_gain": mesure["verdict_gain"],
        "revision_modele": mesure["revision"],
    }
    commun = {
        "modele": mesure["modele"],
        "revision": mesure["revision"],
        "candidats": mesure["reglages"]["candidats"],
        "k": mesure["reglages"]["k"],
        "longueur_max": mesure["reglages"]["longueur_max"],
    }
    libelles = {"validation": "validation", "termes_exacts": "termes-exacts"}
    runs = []
    for jeu, libelle in libelles.items():
        for cle, nom in (("avant", "hybride-seule"), ("apres", "avec-reranker")):
            resume = mesure[cle][jeu]
            metriques = nombres(resume)
            if cle == "apres":
                metriques["temps_reranker_mediane_ms"] = mesure["temps_ms"]["mediane"]
                metriques["temps_reranker_max_ms"] = mesure["temps_ms"]["maximum"]
            runs.append(
                {
                    "nom": f"p1-7-{nom}-{libelle}",
                    "parametres": {**commun, "jeu": jeu, "n_questions": resume["n"]},
                    "metriques": metriques,
                    "etiquettes": etiquettes,
                    "fichier": QUALITE,
                }
            )
    return runs


def main() -> int:
    for chemin in (LATENCE_GTE, LATENCE_ME5):
        if not chemin.exists():
            print(f"ECHEC : {chemin.relative_to(RACINE)} est introuvable.")
            return 1

    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + BASE_MLFLOW.as_posix())
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE, artifact_location=ARTEFACTS_MLFLOW.as_uri())
    mlflow.set_experiment(EXPERIENCE)

    crees = 0
    for run in [*runs_latence(), *runs_qualite()]:
        existants = mlflow.search_runs(
            experiment_names=[EXPERIENCE], filter_string=f"tags.mlflow.runName = '{run['nom']}'"
        )
        if len(existants) > 0:
            print(f"    deja enregistre, ignore : {run['nom']}")
            continue
        with mlflow.start_run(run_name=run["nom"]):
            mlflow.log_params(run["parametres"])
            mlflow.log_metrics(run["metriques"])
            mlflow.set_tags(run["etiquettes"])
            mlflow.log_artifact(str(run["fichier"]))
        crees += 1
        print(f"    enregistre : {run['nom']}")
    print(f"\n{crees} run(s) cree(s) dans l'experience {EXPERIENCE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
