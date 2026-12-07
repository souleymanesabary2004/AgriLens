"""Mesures de qualite de la recherche (retrieval), figees par l'ADR 0002.

Un classement est la liste des passages triee du plus proche au plus eloigne de la question.
Chaque passage est represente par le couple (doc_id, section). Ces fonctions ne chargent
aucun modele : elles sont testables sans rien telecharger, y compris dans la CI.
"""

from collections.abc import Sequence
from math import comb

import numpy as np

Passage = tuple[str, str]  # (doc_id de la fiche, nom de la section)


def rank_by_score(scores: np.ndarray) -> np.ndarray:
    """Indices des passages du meilleur score au moins bon.

    Le tri est stable : a score egal, le passage qui vient en premier dans le corpus passe
    devant. Le resultat ne depend donc pas du hasard.
    """
    return np.argsort(-scores, kind="stable")


def hit_at_k_fiche(ranking: Sequence[Passage], fiches_attendues: Sequence[str], k: int = 5) -> bool:
    """Vrai si au moins un des k premiers passages appartient a une fiche attendue."""
    return any(doc_id in fiches_attendues for doc_id, _ in ranking[:k])


def hit_at_k_section(
    ranking: Sequence[Passage],
    fiches_attendues: Sequence[str],
    sections_attendues: Sequence[str],
    k: int = 5,
) -> bool:
    """Vrai si un des k premiers passages est dans une fiche attendue ET une section attendue."""
    return any(
        doc_id in fiches_attendues and section in sections_attendues
        for doc_id, section in ranking[:k]
    )


def reciprocal_rank_fiche(ranking: Sequence[Passage], fiches_attendues: Sequence[str]) -> float:
    """1 / rang du premier passage d'une fiche attendue (rang 1 = premier). 0.0 si aucun."""
    for rang, (doc_id, _) in enumerate(ranking, start=1):
        if doc_id in fiches_attendues:
            return 1.0 / rang
    return 0.0


def sign_test_p_value(only_a: int, only_b: int) -> float:
    """Test des signes exact, bilateral, sous l'hypothese que les deux modeles se valent.

    only_a : questions reussies par A seul. only_b : questions reussies par B seul.
    Les questions reussies ou ratees par les deux ne comptent pas (aucune information).
    Sous l'hypothese, chaque desaccord tombe de chaque cote avec la probabilite 1/2.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    queue = sum(comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * queue / 2**n)
