"""P1.3 - benchmark d'un modele d'embeddings (protocole de l'ADR 0002) avec suivi MLflow.

Usage : python scripts/run_embedding_benchmark.py minilm --label run1

Un lancement = un modele = un run MLflow. Les resultats sont aussi ecrits en JSON et en CSV
dans 07_rag_genai/eval/embedding_benchmark/ : ces fichiers sont versionnes dans Git, alors que
la base MLflow (mlflow.db) ne l'est pas.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agrilens.genai.benchmark import K, run_benchmark  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.embeddings import (  # noqa: E402
    INSTRUCTION_TACHE,
    MODELS,
    encode_documents,
    encode_queries,
    load_model,
)

CORPUS = ROOT / "07_rag_genai" / "corpus"
VALIDATION = ROOT / "07_rag_genai" / "eval" / "validation_v2.json"
DOSSIER_SORTIE = "07_rag_genai/eval/embedding_benchmark"
SORTIE = ROOT / DOSSIER_SORTIE
EXPERIENCE = "p1-embedding-benchmark"
BASE_MLFLOW = ROOT / "mlflow.db"
ARTEFACTS_MLFLOW = ROOT / "mlartifacts" / EXPERIENCE
BATCH_DOCS = 16


def _git(*args: str) -> str | None:
    try:
        sortie = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return sortie.stdout.strip()


def _sha256(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def _nom_metrique(texte: str) -> str:
    """MLflow n'accepte que lettres, chiffres, _ - . espace et / dans un nom de metrique."""
    return re.sub(r"[^A-Za-z0-9_.\- /]", "_", texte)


def _versions() -> dict[str, str]:
    return {
        paquet: version(paquet) for paquet in ("torch", "transformers", "sentence-transformers")
    }


def ecrire_resultats(spec_name: str, label: str, resultat: dict, meta: dict) -> list[Path]:
    SORTIE.mkdir(parents=True, exist_ok=True)
    base = f"{spec_name}_{label}"

    chemin_json = SORTIE / f"{base}.json"
    contenu = {"meta": meta, **resultat}
    chemin_json.write_text(json.dumps(contenu, ensure_ascii=False, indent=2), encoding="utf-8")

    chemin_csv = SORTIE / f"{base}_questions.csv"
    colonnes = ["id", "type", "langue", "hit_fiche", "hit_section", "rr", "latence_ms", "top5"]
    with chemin_csv.open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=colonnes)
        ecrivain.writeheader()
        for ligne in resultat["per_question"]:
            ecrivain.writerow({**ligne, "top5": " ; ".join(ligne["top5"])})
    return [chemin_json, chemin_csv]


def enregistrer_mlflow(spec, label: str, resultat: dict, meta: dict, fichiers: list[Path]) -> str:
    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + BASE_MLFLOW.as_posix())
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE, artifact_location=ARTEFACTS_MLFLOW.as_uri())
    mlflow.set_experiment(EXPERIENCE)

    s = resultat["summary"]
    n = s["n_questions"]
    metriques = {
        "hit_fiche": s["hit_fiche"],
        "hit_fiche_taux": s["hit_fiche"] / n,
        "hit_section": s["hit_section"],
        "hit_section_taux": s["hit_section"] / n,
        "mrr_fiche": s["mrr_fiche"],
        "latence_mediane_ms": s["latence_mediane_ms"],
        "indexation_mediane_s": s["indexation_mediane_s"],
        "dimensions": s["dimensions"],
        "chargement_s": meta["chargement_s"],
    }
    for groupe, valeurs in s["par_groupe"].items():
        nom = _nom_metrique(groupe)
        metriques[f"hit_fiche_{nom}"] = valeurs["hit_fiche"]
        metriques[f"hit_section_{nom}"] = valeurs["hit_section"]

    parametres = {
        "modele": spec.name,
        "depot": spec.repo,
        "revision": spec.revision,
        "label": label,
        "format_calcul": meta["format_calcul"],
        "appareil": "cpu",
        "lot_passages": BATCH_DOCS,
        "k": K,
        "n_passages": meta["n_passages"],
        "n_questions": n,
        "instruction": INSTRUCTION_TACHE,
        "prefixe_question": spec.query_prefix,
        "prefixe_passage": spec.doc_prefix,
        "trust_remote_code": spec.trust_remote_code,
        **{f"version_{p}": v for p, v in meta["versions"].items()},
    }
    etiquettes = {
        "etape": "P1.3",
        "adr": "0002",
        "git_commit": meta["git_commit"] or "inconnu",
        "git_dirty": str(meta["git_dirty"]),
        "validation_sha256": meta["validation_sha256"],
    }

    with mlflow.start_run(run_name=f"{spec.name}-{label}") as run:
        mlflow.log_params(parametres)
        mlflow.log_metrics(metriques)
        mlflow.set_tags(etiquettes)
        for fichier in fichiers:
            mlflow.log_artifact(str(fichier))
        return run.info.run_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modele", choices=sorted(MODELS))
    ap.add_argument("--label", default="run1", help="nom de l'essai (run1, run2...)")
    a = ap.parse_args()
    spec = MODELS[a.modele]

    chunks = chunk_corpus(CORPUS)
    questions = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]

    print(f"Modele : {spec.name} ({spec.repo}) | essai : {a.label}")
    debut = time.perf_counter()
    modele = load_model(spec)
    chargement = time.perf_counter() - debut
    print(f"Chargement : {chargement:.1f} s")

    resultat = run_benchmark(
        chunks,
        questions,
        encode_documents=lambda textes: encode_documents(modele, spec, textes, BATCH_DOCS),
        encode_query=lambda question: encode_queries(modele, spec, [question])[0],
    )

    meta = {
        "modele": spec.name,
        "label": a.label,
        "chargement_s": chargement,
        "format_calcul": str(next(modele.parameters()).dtype),
        "n_passages": len(chunks),
        "versions": _versions(),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", ".", f":(exclude){DOSSIER_SORTIE}")),
        "validation_sha256": _sha256(VALIDATION),
    }
    fichiers = ecrire_resultats(spec.name, a.label, resultat, meta)
    run_id = enregistrer_mlflow(spec, a.label, resultat, meta, fichiers)

    s = resultat["summary"]
    n = s["n_questions"]
    print(f"Hit Rate@{K} fiche   : {s['hit_fiche']}/{n} ({s['hit_fiche'] / n:.1%})")
    print(f"Hit Rate@{K} section : {s['hit_section']}/{n} ({s['hit_section'] / n:.1%})")
    print(f"MRR fiche          : {s['mrr_fiche']:.3f}")
    print(f"Latence mediane    : {s['latence_mediane_ms']:.0f} ms par question")
    print(f"Indexation mediane : {s['indexation_mediane_s']:.1f} s pour {len(chunks)} passages")
    print(f"Format de calcul   : {meta['format_calcul']} | dimensions : {s['dimensions']}")
    if meta["git_dirty"]:
        print("ATTENTION : des fichiers sont modifies et non commites (git_dirty = True).")
    print(f"Run MLflow : {run_id}")
    print(f"Fichiers   : {SORTIE}")


if __name__ == "__main__":
    main()
