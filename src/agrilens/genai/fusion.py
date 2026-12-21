"""Fusion de classements par rangs (RRF, Reciprocal Rank Fusion) du RAG v2 (P1.6).

Les recherches par vecteurs et par mots donnent chacune un classement des passages,
mais leurs scores ne sont pas comparables (une distance cosinus d'un cote, un score de
mots de l'autre). Le RRF ne regarde que les rangs : pour chaque classement ou il
apparait, un passage recoit ``poids / (c + rang)``, et les valeurs s'additionnent.

Decision (ADR 0005) : cette fonction est ecrite dans notre code au lieu d'utiliser
``EnsembleRetriever`` de LangChain, qui est dans le code ancien (``langchain-classic``).
Elle a ete comparee a ``EnsembleRetriever`` sur 5 000 paires de classements tires au
hasard : meme ordre dans tous les cas.

Aucune dependance : la CI peut importer et tester ce fichier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

# Constante du RRF (Cormack, Clarke et Buettcher, 2009).
RRF_C = 60


@dataclass(frozen=True)
class FusedHit:
    """Un passage apres fusion : score RRF et rang dans chaque classement d'origine."""

    chunk_id: str
    score: float
    rangs: tuple[int | None, ...]


def reciprocal_rank_fusion(
    classements: Sequence[Sequence[str]],
    poids: Sequence[float] | None = None,
    c: int = RRF_C,
) -> list[FusedHit]:
    """Fusionne plusieurs classements de ``chunk_id`` (Reciprocal Rank Fusion).

    Chaque passage recoit, pour chaque classement ou il apparait, la valeur
    ``poids / (c + rang)`` (le rang commence a 1) ; les valeurs s'additionnent.
    Seuls les rangs comptent, donc on peut fusionner des scores d'echelles
    differentes (distance cosinus et score BM25). A score egal, le passage vu
    en premier dans les classements passe devant. Un identifiant repete dans un
    meme classement n'est compte qu'une fois (a son premier rang).
    """
    if c <= 0:
        raise ValueError("c doit etre strictement positif")
    if poids is None:
        poids = [1.0] * len(classements)
    if len(poids) != len(classements):
        raise ValueError("il faut un poids par classement")
    if any(p < 0 for p in poids) or not any(p > 0 for p in poids):
        raise ValueError("les poids doivent etre positifs, avec au moins un non nul")

    rangs_par_classement: list[dict[str, int]] = []
    for classement in classements:
        rangs: dict[str, int] = {}
        for position, chunk_id in enumerate(classement, start=1):
            rangs.setdefault(chunk_id, position)
        rangs_par_classement.append(rangs)

    ordre_vu: dict[str, int] = {}
    for classement in classements:
        for chunk_id in classement:
            ordre_vu.setdefault(chunk_id, len(ordre_vu))

    fusion = []
    for chunk_id in ordre_vu:
        rangs = tuple(r.get(chunk_id) for r in rangs_par_classement)
        score = sum(p / (c + r) for p, r in zip(poids, rangs, strict=True) if r is not None)
        fusion.append(FusedHit(chunk_id, score, rangs))
    fusion.sort(key=lambda h: (-round(h.score, 12), ordre_vu[h.chunk_id]))
    return fusion
