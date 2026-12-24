"""Verifie que le champ sources survit au stockage dans la base de recherche.

Dans store.py, les sources d'un passage sont collees en un seul texte avec
SEPARATEUR_SOURCES. Pour afficher plus tard une liste de sources, on redecoupe ce
texte au meme separateur. Cela ne marche que si aucune source ne contient deja le
separateur, et si aucune source n'est vide.

Controle fait ici, sur les vrais passages du corpus :
1. combien de passages ont au moins une source ;
2. aucune source ne contient le separateur ;
3. aucune source n'est vide ;
4. coller puis redecouper redonne exactement la liste de depart, pour chaque passage.

Le script n'affiche que des nombres et des identifiants de passages, jamais de texte.
"""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai.chunking import chunk_corpus  # noqa: E402
from agrilens.genai.store import SEPARATEUR_SOURCES  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"


def main() -> int:
    chunks = chunk_corpus(CORPUS)
    avec_sources = 0
    contient_separateur: list[str] = []
    source_vide: list[str] = []
    aller_retour_faux: list[str] = []

    for c in chunks:
        sources = list(c.sources)
        if sources:
            avec_sources += 1
        if any(SEPARATEUR_SOURCES in s for s in sources):
            contient_separateur.append(c.chunk_id)
        if any(not s.strip() for s in sources):
            source_vide.append(c.chunk_id)
        colle = SEPARATEUR_SOURCES.join(sources)
        redecoupe = colle.split(SEPARATEUR_SOURCES) if colle else []
        if redecoupe != sources:
            aller_retour_faux.append(c.chunk_id)

    print(f"passages : {len(chunks)}")
    print(f"passages avec au moins une source : {avec_sources}")
    print(f"passages dont une source contient le separateur : {len(contient_separateur)}")
    print(f"passages avec une source vide : {len(source_vide)}")
    print(f"passages dont l'aller-retour colle/redecoupe est faux : {len(aller_retour_faux)}")
    for nom, ids in (
        ("contient le separateur", contient_separateur),
        ("source vide", source_vide),
        ("aller-retour faux", aller_retour_faux),
    ):
        if ids:
            print(f"ids ({nom}) : {', '.join(ids[:10])}")

    ok = not (contient_separateur or source_vide or aller_retour_faux)
    print("VERIFICATION REUSSIE" if ok else "VERIFICATION ECHOUEE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
