"""Verifie que les fiches et sections attendues de validation_v2.json existent dans les chunks.

Un nom de fiche ou de section mal ecrit ne leve aucune erreur : la mesure compterait
simplement zero reussite. Ce controle rend l'ecart visible avant le benchmark.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agrilens.genai.chunking import chunk_corpus  # noqa: E402

CORPUS = ROOT / "07_rag_genai" / "corpus"
VALIDATION = ROOT / "07_rag_genai" / "eval" / "validation_v2.json"


def main() -> None:
    chunks = chunk_corpus(CORPUS)
    fiches = {c.doc_id for c in chunks}
    paires = {(c.doc_id, c.section) for c in chunks}

    data = json.loads(VALIDATION.read_text(encoding="utf-8"))
    questions = [q for q in data["questions"] if q["answerable"]]

    print(f"Passages : {len(chunks)} | fiches : {len(fiches)} | questions : {len(questions)}")

    fiches_inconnues = []
    sections_inconnues = []
    for q in questions:
        for f in q["fiches_attendues"]:
            if f not in fiches:
                fiches_inconnues.append((q["id"], f))
        for s in q["sections_attendues"]:
            if not any((f, s) in paires for f in q["fiches_attendues"]):
                sections_inconnues.append((q["id"], s))

    print("Fiches attendues introuvables :", ascii(fiches_inconnues))
    print("Sections attendues introuvables :", ascii(sections_inconnues))

    sans_fiche = [q["id"] for q in questions if not q["fiches_attendues"]]
    sans_section = [q["id"] for q in questions if not q["sections_attendues"]]
    print("Questions sans fiche attendue :", sans_fiche)
    print("Questions sans section attendue :", sans_section)

    sections = sorted({c.section for c in chunks})
    print("Sections presentes dans les passages :", ascii(sections))


if __name__ == "__main__":
    main()
