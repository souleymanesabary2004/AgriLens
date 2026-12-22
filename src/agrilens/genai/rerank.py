"""Reranking du RAG v2 (P1.7) : un modele relit les candidats et les reordonne.

La recherche hybride (P1.6) renvoie 20 candidats. Un reranker (cross-encoder) lit chaque
couple (question, passage) ensemble et rend une note de pertinence. Il est plus lent qu'une
recherche par vecteurs mais plus precis pour trier un petit nombre de candidats.

Place dans la chaine : recherche hybride (20 candidats) -> reranking -> coupe a 5 passages.

Le modele est une fonction qu'on fournit : ``scorer(question, passages) -> notes`` (une note
par passage, plus grande = plus pertinent). Ce fichier ne depend donc d'aucune bibliotheque
de modeles : il se teste avec un faux modele, y compris dans la CI. Le vrai modele est dans
un autre fichier (decision : ADR 0006).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

Scorer = Callable[[str, Sequence[str]], Sequence[float]]


@dataclass(frozen=True)
class RerankedHit:
    """Un passage apres reranking : sa note et son rang avant reranking (1 = premier)."""

    chunk_id: str
    score: float
    rang_avant: int


def rerank(
    question: str,
    chunk_ids: Sequence[str],
    textes: Mapping[str, str],
    scorer: Scorer,
    k: int = 5,
) -> list[RerankedHit]:
    """Reordonne ``chunk_ids`` par la note du modele et garde les ``k`` premiers.

    ``chunk_ids`` est le classement d'entree, du meilleur au moins bon (par exemple la
    sortie de la recherche hybride). A note egale, le passage le mieux classe a l'entree
    passe devant. Un identifiant repete n'est compte qu'une fois (a son premier rang).
    Une liste vide donne une liste vide, sans appeler le modele.
    """
    if k < 1:
        raise ValueError("k doit etre au moins 1")
    uniques = list(dict.fromkeys(chunk_ids))
    if not uniques:
        return []
    manquants = [c for c in uniques if c not in textes]
    if manquants:
        raise KeyError(f"texte absent pour {len(manquants)} passage(s), par exemple {manquants[0]}")

    notes = list(scorer(question, [textes[c] for c in uniques]))
    if len(notes) != len(uniques):
        raise ValueError(f"le modele a rendu {len(notes)} notes pour {len(uniques)} passages")
    if any(not math.isfinite(n) for n in notes):
        raise ValueError("le modele a rendu une note qui n'est pas un nombre fini")

    classes = sorted(
        (
            RerankedHit(c, float(n), rang)
            for rang, (c, n) in enumerate(zip(uniques, notes, strict=True), 1)
        ),
        key=lambda h: (-h.score, h.rang_avant),
    )
    return classes[:k]
