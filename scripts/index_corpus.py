"""Construit l'index ChromaDB du corpus (P1.4).

Lit les fiches du corpus, les decoupe (chunking.py), calcule les vecteurs avec
gte-base via LangChain (store.py) et les ecrit dans 07_rag_genai/index.
L'index est regenerable : on peut le supprimer et relancer ce script.

Usage : python scripts/index_corpus.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai import store  # noqa: E402
from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.embeddings import MODELS  # noqa: E402

DOSSIER_CORPUS = RACINE / "07_rag_genai" / "corpus"
DOSSIER_INDEX = RACINE / "07_rag_genai" / "index"
MODELE = "gte-base"


def main() -> None:
    spec = MODELS[MODELE]
    chunks = chunk_corpus(DOSSIER_CORPUS)
    print(f"{len(chunks)} passages lus dans {DOSSIER_CORPUS.relative_to(RACINE)}")

    debut = time.perf_counter()
    embeddings = store.build_embeddings(spec)
    print(f"modele {spec.name} charge en {time.perf_counter() - debut:.1f} s")

    base = store.open_store(embeddings, DOSSIER_INDEX)
    debut = time.perf_counter()
    total = store.index_chunks(base, chunks)
    print(f"{total} passages stockes dans {DOSSIER_INDEX.relative_to(RACINE)}")
    print(f"indexation en {time.perf_counter() - debut:.1f} s")


if __name__ == "__main__":
    main()
