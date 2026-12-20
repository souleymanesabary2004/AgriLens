"""Recherche par mots exacts (BM25) du RAG v2 (P1.5).

Decision (ADR 0005) : cette brique est ecrite dans notre code, avec la seule
dependance ``rank-bm25``, au lieu de ``BM25Retriever`` de LangChain :

- BM25Retriever est dans langchain-community, paquet qui n'est plus maintenu ;
- il renvoie toujours k passages, meme quand aucun mot de la question n'existe
  dans le corpus (tous les scores valent 0) : ici ces passages sont ecartes ;
- son pretraitement par defaut decoupe sur les espaces, sans minuscules ni
  accents, ce qui ne convient pas au francais.

Ce fichier contient deux choses :

- ``tokenize`` : decoupe un texte en mots comparables (minuscules, sans accents),
  avec en option le retrait des mots vides (``MOTS_VIDES_FR``) ;
- ``Bm25Index`` : classe les passages selon les mots de la question.

La fusion avec la recherche par vecteurs (recherche hybride) est une etape
separee (P1.6) et n'est pas dans ce fichier.

Aucun import lourd : la CI peut importer ce fichier. Seul ``rank_bm25`` est
importe, au moment de construire un ``Bm25Index``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

# Reglages classiques de BM25 (valeurs par defaut de rank_bm25).
K1 = 1.5
B = 0.75

_MOT = re.compile(r"[a-z0-9]{2,}")

# Mots vides francais (option, desactivee par defaut), ecrits sans accents car ils
# sont compares apres la normalisation. Choix volontaires :
# - les mots de negation et d'opposition (pas, sans, ne, non, plus, moins, contre)
#   sont GARDES : "sans traitement" et "pas de traitement" changent le sens ;
# - les mots de lieu et de temps (sur, sous, avant, apres, ete...) sont GARDES :
#   "ete" est aussi la saison, importante en agriculture.
MOTS_VIDES_FR = frozenset(
    {
        # articles et determinants
        "le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "ce", "ces",
        "cet", "cette", "son", "sa", "ses", "leur", "leurs", "mon", "mes", "ton",
        "tes", "notre", "nos", "votre", "vos",
        # pronoms
        "il", "elle", "ils", "elles", "on", "nous", "vous", "je", "tu", "qui", "que",
        "quoi", "dont", "se", "ca", "cela", "ceci", "celui", "celle", "ceux", "celles",
        # prepositions et conjonctions simples
        "et", "ou", "mais", "donc", "or", "ni", "car", "si", "en", "dans", "par",
        "pour", "avec", "chez", "entre", "vers", "comme", "lorsque", "alors", "ainsi",
        # etre et avoir (formes courantes)
        "est", "sont", "etre", "etait", "sera", "fut", "ont", "avoir", "avait",
        # mots de question
        "comment", "quel", "quelle", "quels", "quelles", "quand", "pourquoi",
    }
)  # fmt: skip
_LIGATURES = str.maketrans({"\u0153": "oe", "\u00e6": "ae"})


def tokenize(texte: str, mots_vides: frozenset[str] | None = None) -> list[str]:
    """Decoupe un texte en mots : minuscules, sans accents, sans ponctuation.

    Les accents sont retires (e accent aigu devient e) et les ligatures
    (oe, ae) sont developpees. Les mots d'une seule lettre (l', d', a...) sont
    ignores : "Rouille du Ble, a l'oeuf !" donne ["rouille", "du", "ble", "oeuf"].
    Si ``mots_vides`` est fourni (par exemple MOTS_VIDES_FR), ces mots sont retires :
    la meme liste doit servir pour les passages et pour la question.
    """
    bas = texte.casefold().translate(_LIGATURES)
    decompose = unicodedata.normalize("NFKD", bas)
    sans_accents = "".join(c for c in decompose if not unicodedata.combining(c))
    mots = _MOT.findall(sans_accents)
    if mots_vides:
        mots = [m for m in mots if m not in mots_vides]
    return mots


@dataclass(frozen=True)
class LexicalHit:
    """Un passage retrouve par la recherche par mots."""

    chunk_id: str
    score: float


class Bm25Index:
    """Classement BM25 des passages pour une question.

    Un mot rare du corpus pese plus qu'un mot courant, et un mot repete aide
    de moins en moins. Les passages dont le score est nul (aucun mot de la
    question) ne sont jamais renvoyes.
    """

    def __init__(
        self,
        chunk_ids: Sequence[str],
        textes: Sequence[str],
        k1: float = K1,
        b: float = B,
        mots_vides: frozenset[str] | None = None,
    ) -> None:
        if len(chunk_ids) != len(textes):
            raise ValueError("chunk_ids et textes doivent avoir la meme longueur")
        if not chunk_ids:
            raise ValueError("corpus vide")
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("chunk_ids contient des doublons")
        from rank_bm25 import BM25Okapi

        self._ids = list(chunk_ids)
        self._mots_vides = mots_vides
        self._bm25 = BM25Okapi([tokenize(t, mots_vides) for t in textes], k1=k1, b=b)

    def search(self, question: str, k: int = 5) -> list[LexicalHit]:
        """Les ``k`` meilleurs passages, du plus au moins pertinent (scores > 0 seulement)."""
        mots = tokenize(question, self._mots_vides)
        if not mots:
            return []
        scores = self._bm25.get_scores(mots)
        ordre = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [LexicalHit(self._ids[i], float(scores[i])) for i in ordre[:k] if scores[i] > 0]
