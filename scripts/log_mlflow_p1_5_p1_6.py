"""Enregistre dans MLflow les mesures P1.5 (recherche lexicale) et P1.6 (recherche hybride).

Ce script ne refait AUCUNE mesure : il lit les deux fichiers de resultats deja ecrits par
scripts/measure_lexical.py et scripts/measure_hybrid.py, et cree un run MLflow par systeme
mesure. Il ne charge aucun modele. Les fichiers JSON restent la source ; MLflow sert a les
retrouver et a les comparer dans une meme interface.

Runs crees (experience "p1-recherche-lexicale-hybride") :
- p1-5-lexicale-A-sans-mots-vides et p1-5-lexicale-B-liste-nltk (regle ecrite avant la mesure) ;
- p1-6-semantique, p1-6-lexicale et p1-6-hybride (regle ecrite avant la mesure).

Chaque run garde en etiquette le commit qui contient la regle ecrite avant la mesure.
Relancer le script ne cree pas de doublon : un run qui existe deja est ignore.

Usage : python scripts/log_mlflow_p1_5_p1_6.py
La base MLflow (mlflow.db) et ses fichiers (mlartifacts) ne sont pas versionnes dans Git.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

EVAL = RACINE / "07_rag_genai" / "eval"
LEXICALE = EVAL / "lexical_p1_5.json"
HYBRIDE = EVAL / "hybrid_p1_6.json"
EXPERIENCE = "p1-recherche-lexicale-hybride"
BASE_MLFLOW = RACINE / "mlflow.db"
ARTEFACTS_MLFLOW = RACINE / "mlartifacts" / EXPERIENCE
COMMIT_REGLE_P1_5 = "df93238"
COMMIT_REGLE_P1_6 = "a5bd188"


def metriques_numeriques(resume: dict) -> dict[str, float]:
    """Garde seulement les nombres d'un resume (les listes et les textes sont ignores)."""
    return {
        cle: float(valeur)
        for cle, valeur in resume.items()
        if isinstance(valeur, int | float) and not isinstance(valeur, bool)
    }


def construire_runs() -> list[dict]:
    lexicale = json.loads(LEXICALE.read_text(encoding="utf-8"))
    hybride = json.loads(HYBRIDE.read_text(encoding="utf-8"))
    n1, n2 = lexicale["n_questions"], hybride["n_questions"]
    reglages_p1_6 = hybride["reglages"]
    commun_p1_6 = {
        "n_questions": n2,
        "k": reglages_p1_6["k"],
        "constante_fusion": reglages_p1_6["constante"],
        "profondeur": reglages_p1_6["profondeur"],
        "poids": str(reglages_p1_6["poids"]),
    }
    etiquettes_p1_6 = {
        "etape": "P1.6",
        "commit_regle_ecrite_avant_mesure": COMMIT_REGLE_P1_6,
        "contrat": hybride["contrat"]["verdict"],
        "gain": "non demontre",
    }
    etiquettes_p1_5 = {
        "etape": "P1.5",
        "adr": "0005",
        "commit_regle_ecrite_avant_mesure": COMMIT_REGLE_P1_5,
        "version_retenue": lexicale["choix"]["version"],
    }
    return [
        {
            "nom": "p1-5-lexicale-A-sans-mots-vides",
            "parametres": {"n_questions": n1, "k1": 1.5, "b": 0.75, "mots_vides": "aucun"},
            "metriques": metriques_numeriques(lexicale["A_sans_mots_vides"]),
            "etiquettes": etiquettes_p1_5,
            "fichier": LEXICALE,
        },
        {
            "nom": "p1-5-lexicale-B-liste-nltk",
            "parametres": {
                "n_questions": n1,
                "k1": 1.5,
                "b": 0.75,
                "mots_vides": f"liste francaise NLTK {lexicale['nltk_version']}",
            },
            "metriques": metriques_numeriques(lexicale["B_liste_nltk"]),
            "etiquettes": etiquettes_p1_5,
            "fichier": LEXICALE,
        },
        {
            "nom": "p1-6-semantique",
            "parametres": {**commun_p1_6, "systeme": "semantique gte-base dans Chroma"},
            "metriques": metriques_numeriques(hybride["semantique"]),
            "etiquettes": etiquettes_p1_6,
            "fichier": HYBRIDE,
        },
        {
            "nom": "p1-6-lexicale",
            "parametres": {**commun_p1_6, "systeme": "lexicale BM25 sans mots vides"},
            "metriques": metriques_numeriques(hybride["lexicale"]),
            "etiquettes": etiquettes_p1_6,
            "fichier": HYBRIDE,
        },
        {
            "nom": "p1-6-hybride",
            "parametres": {**commun_p1_6, "systeme": "hybride par rangs reciproques"},
            "metriques": {
                **metriques_numeriques(hybride["hybride"]),
                "temps_moyen_ms": hybride["temps_ms"]["hybride"]["moyenne"],
            },
            "etiquettes": etiquettes_p1_6,
            "fichier": HYBRIDE,
        },
    ]


def main() -> int:
    for chemin in (LEXICALE, HYBRIDE):
        if not chemin.exists():
            print(f"ECHEC : {chemin.relative_to(RACINE)} est introuvable.")
            return 1

    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + BASE_MLFLOW.as_posix())
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE, artifact_location=ARTEFACTS_MLFLOW.as_uri())
    mlflow.set_experiment(EXPERIENCE)

    crees = 0
    for run in construire_runs():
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
