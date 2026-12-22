"""Tests du reranking (P1.7), avec un faux modele : aucune dependance."""

import pytest

from agrilens.genai.rerank import rerank

TEXTES = {c: f"texte {c}" for c in "ABCDEF"}


def faux_modele(notes_par_passage):
    """Faux modele : la note d'un passage est lue dans un dictionnaire, via son texte."""

    def scorer(question, passages):
        return [notes_par_passage[p.removeprefix("texte ")] for p in passages]

    return scorer


def ids(resultat):
    return [h.chunk_id for h in resultat]


def test_reordonne_par_note_decroissante():
    res = rerank("q", list("ABC"), TEXTES, faux_modele({"A": 0.1, "B": 0.9, "C": 0.5}), k=3)
    assert ids(res) == ["B", "C", "A"]


def test_garde_les_k_premiers_apres_reordonnancement():
    notes = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4, "E": 0.5, "F": 0.6}
    res = rerank("q", list("ABCDEF"), TEXTES, faux_modele(notes), k=2)
    assert ids(res) == ["F", "E"]


def test_rang_avant_est_conserve():
    res = rerank("q", list("ABC"), TEXTES, faux_modele({"A": 0.1, "B": 0.9, "C": 0.5}), k=3)
    assert [h.rang_avant for h in res] == [2, 3, 1]


def test_notes_egales_gardent_l_ordre_d_entree():
    res = rerank("q", list("ABC"), TEXTES, faux_modele({"A": 1.0, "B": 1.0, "C": 1.0}), k=3)
    assert ids(res) == ["A", "B", "C"]


def test_k_plus_grand_que_la_liste():
    res = rerank("q", list("AB"), TEXTES, faux_modele({"A": 0.2, "B": 0.1}), k=5)
    assert ids(res) == ["A", "B"]


def test_liste_vide_n_appelle_pas_le_modele():
    def interdit(question, passages):
        raise AssertionError("le modele ne doit pas etre appele")

    assert rerank("q", [], TEXTES, interdit) == []


def test_identifiant_repete_compte_une_fois():
    res = rerank("q", list("ABA"), TEXTES, faux_modele({"A": 0.5, "B": 0.1}), k=5)
    assert ids(res) == ["A", "B"]


def test_le_modele_recoit_les_textes_dans_l_ordre_d_entree():
    recus = []

    def espion(question, passages):
        recus.append((question, list(passages)))
        return [0.0] * len(passages)

    rerank("ma question", list("CA"), TEXTES, espion)
    assert recus == [("ma question", ["texte C", "texte A"])]


def test_texte_absent_leve_une_erreur_claire():
    with pytest.raises(KeyError, match="texte absent"):
        rerank("q", ["A", "Z"], TEXTES, faux_modele({"A": 1.0}))


def test_nombre_de_notes_incorrect():
    with pytest.raises(ValueError, match="notes pour"):
        rerank("q", list("AB"), TEXTES, lambda question, passages: [0.1])


@pytest.mark.parametrize("mauvaise", [float("nan"), float("inf"), float("-inf")])
def test_note_non_finie_refusee(mauvaise):
    with pytest.raises(ValueError, match="nombre fini"):
        rerank("q", list("AB"), TEXTES, lambda question, passages: [0.1, mauvaise])


def test_k_invalide():
    with pytest.raises(ValueError, match="k doit"):
        rerank("q", list("A"), TEXTES, faux_modele({"A": 1.0}), k=0)


def test_une_meilleure_note_remonte_la_bonne_fiche():
    # Cas type : la bonne fiche est au rang 4 apres la fusion, le modele la remonte en tete.
    notes = {"A": 0.2, "B": 0.3, "C": 0.1, "D": 0.95, "E": 0.05}
    res = rerank("q", list("ABCDE"), TEXTES, faux_modele(notes), k=3)
    assert res[0].chunk_id == "D"
    assert res[0].rang_avant == 4
