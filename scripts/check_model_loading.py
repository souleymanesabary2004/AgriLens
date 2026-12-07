"""Charge un modele d'embeddings et verifie qu'il produit des vecteurs valides.

Verifie : chargement, dimension, forme, normalisation, valeurs invalides,
longueur max declaree et temps de calcul. Aucune mesure de qualite.
Telecharge les poids du modele au premier lancement (cache Hugging Face).
Rien n'est ecrit dans le projet.

Usage : python scripts/check_model_loading.py minilm
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.embeddings import (  # noqa: E402
    MODELS,
    encode_documents,
    encode_queries,
    format_queries,
    load_model,
)

CORPUS = ROOT / "07_rag_genai" / "corpus"

QUESTIONS_EXEMPLES = [
    "Mes feuilles de tomate ont des taches brunes, que faire ?",
    "How do I recognise late blight on tomato leaves?",
]


def ascii_sur(texte: str) -> str:
    """Rend un texte affichable dans n'importe quel terminal Windows."""
    return texte.encode("ascii", "replace").decode("ascii")


def verifier(vecteurs: np.ndarray, nom: str) -> None:
    """Affiche forme, type, normes et valeurs invalides d'un tableau de vecteurs."""
    normes = np.linalg.norm(vecteurs, axis=1)
    invalides = int(np.sum(~np.isfinite(vecteurs)))
    print(f"[{nom}] forme {vecteurs.shape}, type {vecteurs.dtype}")
    print(f"[{nom}] normes : min {normes.min():.4f}, max {normes.max():.4f}")
    print(f"[{nom}] valeurs invalides (NaN ou infini) : {invalides}")


def main(nom: str) -> None:
    spec = MODELS[nom]
    print(f"Modele : {spec.repo}")
    print(f"Revision : {spec.revision}")

    debut = time.perf_counter()
    model = load_model(spec)
    print(f"Chargement : {time.perf_counter() - debut:.1f} s")
    print(f"Longueur max declaree par le modele : {model.max_seq_length} tokens")
    print(f"Format de calcul : {next(model.parameters()).dtype}")

    chunks = chunk_corpus(CORPUS)
    textes = [chunk.texte for chunk in chunks]
    debut = time.perf_counter()
    passages = encode_documents(model, spec, textes)
    duree = time.perf_counter() - debut
    par_passage = duree / len(textes) * 1000
    print(f"{len(textes)} passages encodes en {duree:.1f} s ({par_passage:.0f} ms par passage)")
    verifier(passages, "passages")

    questions = encode_queries(model, spec, QUESTIONS_EXEMPLES)
    verifier(questions, "questions")
    print("Texte envoye au modele pour la 1re question :")
    print(repr(format_queries(spec, QUESTIONS_EXEMPLES)[0]))

    print("Coup d'oeil (pas une mesure) : les 3 passages les plus proches")
    scores = questions @ passages.T
    for i, question in enumerate(QUESTIONS_EXEMPLES):
        print(f"  Question : {question}")
        for j in np.argsort(-scores[i])[:3]:
            chunk = chunks[j]
            ligne = f"    {scores[i, j]:.3f}  {chunk.titre} / {chunk.section}"
            print(ascii_sur(ligne))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modele", choices=sorted(MODELS), help="nom court du modele")
    main(parser.parse_args().modele)
