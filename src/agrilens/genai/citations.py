"""Verification des citations (P1.9) : garde-fou applique APRES la generation.

Le prompt demande au modele de citer ses sources, mais une consigne n'est pas une garantie.
Ce fichier controle, avec du code, le texte rendu par le modele. C'est une fonction pure :
meme entree, meme sortie, sans reseau ni modele ni fichier.

Ce que le controle PROUVE : chaque identifiant cite existe parmi les passages donnes au
modele (citation valide), et la reponse en contient au moins un.
Ce qu'il NE prouve PAS : qu'une phrase est soutenue par le passage cite (citation fidele),
ni que chaque phrase est citee. La fidelite se verifie a la main sur un echantillon (P1.11).
La fonction soutien_lexical (en bas du fichier) en donne un indicateur automatique, faible.

Regle stricte : tout crochet qui n'est pas un identifiant connu (identifiant invente ou
tronque, ou simple "[1]") rend la reponse invalide. Cela peut produire de faux refus : leur
part se mesure (P1.11).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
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


# --- Soutien lexical (indicateur automatique, faible) -------------------------------------

LONGUEUR_MIN_MOT = 4
MOT = re.compile(r"[a-z0-9]+")


def _mots_pleins(texte: str) -> set[str]:
    """Mots du texte, sans accent ni majuscule, sans crochets ni leur contenu.

    On garde les mots de 4 lettres ou plus et les nombres : cela ecarte les petits mots
    outils (le, la, de, et...) sans liste de mots vides. Un pluriel en s est ramene au
    singulier (cabosses -> cabosse) pour ne pas compter deux mots differents.
    """
    sans_crochets = CITATION.sub(" ", texte)
    decompose = unicodedata.normalize("NFD", sans_crochets.casefold())
    sans_accent = "".join(c for c in decompose if not unicodedata.combining(c))
    mots = set()
    for mot in MOT.findall(sans_accent):
        if len(mot) > LONGUEUR_MIN_MOT and mot.endswith("s"):
            mot = mot[:-1]
        if len(mot) >= LONGUEUR_MIN_MOT or mot.isdigit():
            mots.add(mot)
    return mots


def soutien_lexical(texte: str, passages: Mapping[str, str], seuil: float) -> dict[str, Any]:
    """Part des mots de la reponse que l'on retrouve dans les passages cites.

    Indicateur FAIBLE, pas une preuve : une paraphrase fidele peut avoir un score bas (faux
    refus), une phrase fausse qui reprend des mots du passage peut avoir un score haut.
    Le seuil est un parametre : sa valeur se mesure en P1.11, elle n'est pas fixee ici.

    ``passages`` associe chaque identifiant a son texte. Seuls les passages dont
    l'identifiant est cite dans ``texte`` comptent ; un identifiant inconnu est ignore.
    Rend ok, score, seuil, mots_reponse, mots_retrouves, passages_cites. ok est faux si la
    reponse n'a aucun mot plein ou ne cite aucun passage connu.
    """
    if not 0.0 <= seuil <= 1.0:
        raise ValueError("seuil doit etre compris entre 0 et 1")
    cites = [c for c in extraire_citations(texte) if c in passages]
    mots_reponse = _mots_pleins(texte)
    mots_passages: set[str] = set()
    for identifiant in cites:
        mots_passages |= _mots_pleins(passages[identifiant])
    retrouves = mots_reponse & mots_passages
    score = len(retrouves) / len(mots_reponse) if mots_reponse else 0.0
    return {
        "ok": bool(mots_reponse) and bool(cites) and score >= seuil,
        "score": score,
        "seuil": seuil,
        "mots_reponse": len(mots_reponse),
        "mots_retrouves": len(retrouves),
        "passages_cites": cites,
    }
