"""Tests de la fusion RRF (P1.6), avec de faux classements : aucune dependance."""

import math

import pytest

from agrilens.genai.fusion import RRF_C, reciprocal_rank_fusion


def test_rrf_exemple_chiffre():
    vecteurs = ["p1", "p2", "p3"]
    mots = ["q1", "q2", "p1"]
    fusion = reciprocal_rank_fusion([vecteurs, mots])
    scores = {h.chunk_id: h.score for h in fusion}
    assert scores["p1"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["p2"] == pytest.approx(1 / 62)
    assert scores["q1"] == pytest.approx(1 / 61)
    assert fusion[0].chunk_id == "p1"
    assert fusion[0].rangs == (1, 3)
    assert [h.chunk_id for h in fusion] == ["p1", "q1", "p2", "q2", "p3"]
    assert [h.rangs for h in fusion if h.chunk_id == "q1"] == [(None, 1)]


def test_rrf_exemple_de_la_conversation():
    """A, B, C, D, E en vecteurs ; C, A, F en BM25 : A et C devant, F entre, E sort du top 5."""
    fusion = reciprocal_rank_fusion([list("ABCDE"), list("CAF")])
    assert [h.chunk_id for h in fusion] == list("ACBFDE")
    scores = {h.chunk_id: round(h.score, 4) for h in fusion}
    assert scores == {"A": 0.0325, "C": 0.0323, "B": 0.0161, "F": 0.0159, "D": 0.0156, "E": 0.0154}
    assert "F" in [h.chunk_id for h in fusion[:5]]
    assert "E" not in [h.chunk_id for h in fusion[:5]]


def test_rrf_poids():
    fusion = reciprocal_rank_fusion([["a"], ["b"]], poids=[1.0, 3.0])
    assert [h.chunk_id for h in fusion] == ["b", "a"]
    assert fusion[0].score == pytest.approx(3 / (RRF_C + 1))


def test_rrf_identifiant_repete_compte_une_fois():
    fusion = reciprocal_rank_fusion([["a", "b", "a"]])
    assert [h.chunk_id for h in fusion] == ["a", "b"]
    assert fusion[0].score == pytest.approx(1 / 61)


def test_rrf_listes_vides():
    assert reciprocal_rank_fusion([[], []]) == []
    assert [h.chunk_id for h in reciprocal_rank_fusion([["a"], []])] == ["a"]


def test_rrf_egalite_departagee_par_ordre_de_premiere_apparition():
    fusion = reciprocal_rank_fusion([["x"], ["y"]])
    assert [h.chunk_id for h in fusion] == ["x", "y"]
    assert math.isclose(fusion[0].score, fusion[1].score)


@pytest.mark.parametrize(
    ("poids", "c"),
    [([1.0], 60), ([1.0, -1.0], 60), ([0.0, 0.0], 60), (None, 0), (None, -5)],
)
def test_rrf_parametres_invalides(poids, c):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], poids=poids, c=c)
