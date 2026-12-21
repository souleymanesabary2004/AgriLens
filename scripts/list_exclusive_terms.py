"""Liste, pour chaque fiche, les mots qui n'existent que dans cette fiche du corpus.

Sert a preparer le jeu de questions a termes exacts (P1.6 bis) : une question contient un
terme que seule la fiche attendue possede (nom d'une maladie, d'un agent pathogene, d'un
virus, d'un insecte). Le script affiche seulement des mots et leur nombre d'apparitions,
jamais de phrases, et ne modifie aucun fichier.

Un mot est dit exclusif s'il apparait dans une seule fiche. Pour chaque fiche, on garde les
mots exclusifs les plus frequents (au moins 4 lettres, sans chiffres).

Usage : python scripts/list_exclusive_terms.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai.chunking import chunk_corpus  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
MOT = re.compile(
    r"[a-z\u00e0\u00e2\u00e4\u00e7\u00e9\u00e8\u00ea\u00eb\u00ee\u00ef\u00f4\u00f6\u00f9\u00fb\u00fc\u0153'-]{4,}"
)
NOMBRE_PAR_FICHE = 18


def main() -> int:
    chunks = chunk_corpus(CORPUS)
    comptes: dict[str, Counter] = defaultdict(Counter)
    for c in chunks:
        comptes[c.doc_id].update(MOT.findall(c.texte.casefold()))
    fiches_par_mot: dict[str, set[str]] = defaultdict(set)
    for doc_id, compteur in comptes.items():
        for mot in compteur:
            fiches_par_mot[mot].add(doc_id)
    print(f"{len(comptes)} fiches, {len(chunks)} passages\n")
    for doc_id in sorted(comptes):
        exclusifs = [(m, n) for m, n in comptes[doc_id].items() if len(fiches_par_mot[m]) == 1]
        exclusifs.sort(key=lambda mn: (-mn[1], mn[0]))
        mots = " ".join(f"{m}({n})" for m, n in exclusifs[:NOMBRE_PAR_FICHE])
        print(f"{doc_id} : {mots or 'aucun mot exclusif'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
