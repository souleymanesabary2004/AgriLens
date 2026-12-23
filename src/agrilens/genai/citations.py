"""Verification des citations (P1.9) : garde-fou applique APRES la generation.

Le prompt demande au modele de citer ses sources, mais une consigne n'est pas une garantie.
Ce fichier controle, avec du code, le texte rendu par le modele. C'est une fonction pure :
meme entree, meme sortie, sans reseau ni modele ni fichier.

Ce que le controle PROUVE : chaque identifiant cite existe parmi les passages donnes au
modele (citation valide), et la reponse en contient au moins un.
Ce qu'il NE prouve PAS : qu'une phrase est soutenue par le passage cite (citation fidele),
ni que chaque phrase est citee. La fidelite se verifie a la main sur un echantillon (P1.12).

Regle stricte : tout crochet qui n'est pas un identifiant connu (identifiant invente ou
tronque, ou simple "[1]") rend la reponse invalide. Cela peut produire de faux refus : leur
part se mesure (P1.11).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from agrilens.genai.prompt import REFUSAL

CITATION = re.compile(r"\[([^\[\]]*)\]")

MOTIF_OK = "ok"
MOTIF_REFUS_DU_MODELE = "refus_du_modele"
MOTIF_AUCUNE_CITATION = "aucune_citation"
MOTIF_CITATION_INCONNUE = "citation_inconnue"


def extraire_citations(texte: str) -> list[str]:
    """Les contenus des crochets, sans espaces en bord, dans l'ordre, sans doublon ni vide."""
    trouvees = (m.strip() for m in CITATION.findall(texte))
    return list(dict.fromkeys(c for c in trouvees if c))


def _normaliser(texte: str) -> str:
    """Pour reconnaitre la phrase de refus malgre guillemets, apostrophe courbe ou espaces."""
    texte = texte.replace("\u2019", "'").replace("\u00ab", " ").replace("\u00bb", " ")
    return " ".join(texte.replace('"', " ").split()).casefold()


def verifier_citations(texte: str, identifiants_valides: Iterable[str]) -> dict[str, Any]:
    """Controle un texte de reponse. Rend ok, motif, citations, valides, invalides.

    ok est vrai seulement si la reponse cite au moins un passage et si TOUS les crochets
    sont des identifiants fournis au modele. Si le texte contient la phrase de refus, le
    motif est ``refus_du_modele`` (ok faux) : le modele a refuse, meme s'il a ajoute une citation.
    """
    connus = set(identifiants_valides)
    if _normaliser(REFUSAL) in _normaliser(texte):
        return {
            "ok": False,
            "motif": MOTIF_REFUS_DU_MODELE,
            "citations": [],
            "valides": [],
            "invalides": [],
        }
    citations = extraire_citations(texte)
    valides = [c for c in citations if c in connus]
    invalides = [c for c in citations if c not in connus]
    if invalides:
        motif = MOTIF_CITATION_INCONNUE
    elif not valides:
        motif = MOTIF_AUCUNE_CITATION
    else:
        motif = MOTIF_OK
    return {
        "ok": motif == MOTIF_OK,
        "motif": motif,
        "citations": citations,
        "valides": valides,
        "invalides": invalides,
    }
