"""Choix du seuil de pertinence a partir des notes du reclasseur (P1.10d).

Le seuil de pertinence est une note minimale : si la meilleure note du reclasseur, pour une
question, est strictement inferieure au seuil, la chaine refuse sans appeler le modele de langage.

La regle ci-dessous est ecrite et validee AVANT de regarder les notes (24 decembre 2026) :

1. On part de deux groupes de notes, la meilleure note de chaque question :
   - le groupe A : les questions dont le corpus contient la reponse ;
   - le groupe B : les questions sans reponse dans le corpus, hors questions de dosage.
2. Candidat : le seuil le plus eleve, pris parmi les notes observees du groupe A, qui refuse
   au plus ``max_faux_refus`` questions du groupe A (valeur de depart : 1).
3. Adoption : le candidat n'est adopte que s'il refuse au moins la moitie du groupe B
   (``part_min``, arrondie vers le haut). Sinon aucun seuil n'est adopte.

Les deux tolerances (1 faux refus, la moitie du groupe B) sont des choix de depart, fixes avant
la mesure pour ne pas etre ajustes apres coup. Un seuil pris sur une note observee est fragile
quand les groupes sont petits : il est a reverifier sur un jeu plus grand (P1.11).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

MAX_FAUX_REFUS = 1
PART_MIN_REFUSES = 0.5


def _verifier(notes: Sequence[float], nom: str) -> None:
    if not notes:
        raise ValueError(f"{nom} est vide")
    if not all(math.isfinite(n) for n in notes):
        raise ValueError(f"{nom} contient une note non finie")


def choisir_seuil(
    notes_avec_reponse: Sequence[float],
    notes_sans_reponse: Sequence[float],
    *,
    max_faux_refus: int = MAX_FAUX_REFUS,
    part_min: float = PART_MIN_REFUSES,
) -> dict:
    """Applique la regle ci-dessus et rend le candidat, l'adoption et les effectifs.

    Une question est refusee si sa note est strictement inferieure au seuil (une note egale
    au seuil passe). ``seuil`` vaut None quand le candidat n'est pas adopte.
    """
    _verifier(notes_avec_reponse, "notes_avec_reponse")
    _verifier(notes_sans_reponse, "notes_sans_reponse")
    if max_faux_refus < 0:
        raise ValueError("max_faux_refus doit etre positif ou nul")
    if not 0.0 <= part_min <= 1.0:
        raise ValueError("part_min doit etre entre 0 et 1")

    candidat = next(
        c
        for c in sorted(set(notes_avec_reponse), reverse=True)
        if sum(n < c for n in notes_avec_reponse) <= max_faux_refus
    )
    faux_refus = sum(n < candidat for n in notes_avec_reponse)
    refuses = sum(n < candidat for n in notes_sans_reponse)
    requis = math.ceil(part_min * len(notes_sans_reponse))
    adopte = refuses >= requis
    return {
        "candidat": candidat,
        "adopte": adopte,
        "seuil": candidat if adopte else None,
        "faux_refus": faux_refus,
        "n_avec_reponse": len(notes_avec_reponse),
        "refuses_sans_reponse": refuses,
        "n_sans_reponse": len(notes_sans_reponse),
        "refuses_requis": requis,
    }
