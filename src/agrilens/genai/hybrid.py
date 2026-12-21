"""Recherche hybride du RAG v2 (P1.6) : vecteurs + mots exacts, fusionnes par rangs.

La recherche hybride est une recette en trois temps, pour une question donnee :
1. demander aux vecteurs leurs ``profondeur`` meilleurs passages ;
2. demander a BM25 ses ``profondeur`` meilleurs passages (scores nuls ecartes) ;
3. fusionner les deux classements avec le RRF et garder les ``k`` premiers.

Les deux recherches sont des fonctions qu'on fournit (question, nombre de passages)
-> liste d'identifiants de passages, du meilleur au moins bon. Ce fichier ne depend
donc ni de Chroma ni de BM25 : il se teste avec de fausses recherches, y compris dans
la CI. Les adaptateurs vers Chroma et vers ``Bm25Index`` sont dans le script de mesure.

Reglages fixes a l'avance (litterature, jamais ajustes sur la validation) : constante
du RRF 60, poids egaux, 20 passages demandes a chaque recherche.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agrilens.genai.fusion import RRF_C, FusedHit, reciprocal_rank_fusion

PROFONDEUR = 20  # passages demandes a chacune des deux recherches
Recherche = Callable[[str, int], Sequence[str]]


def hybrid_search(
    question: str,
    rechercher_vecteurs: Recherche,
    rechercher_mots: Recherche,
    k: int = 5,
    profondeur: int = PROFONDEUR,
    poids: Sequence[float] | None = None,
    c: int = RRF_C,
) -> list[FusedHit]:
    """Les ``k`` meilleurs passages apres fusion des vecteurs et des mots.

    Si une des deux recherches ne renvoie rien (par exemple BM25 quand aucun mot de la
    question n'existe dans le corpus), le resultat est celui de l'autre, dans le meme
    ordre : l'hybride ne peut pas faire pire que la recherche qui reste.
    """
    if k < 1 or profondeur < 1:
        raise ValueError("k et profondeur doivent etre au moins 1")
    classement_vecteurs = list(rechercher_vecteurs(question, profondeur))
    classement_mots = list(rechercher_mots(question, profondeur))
    fusion = reciprocal_rank_fusion([classement_vecteurs, classement_mots], poids=poids, c=c)
    return fusion[:k]
