"""Tests de la recherche hybride (P1.6), avec de fausses recherches : aucune dependance."""

import pytest

from agrilens.genai.hybrid import PROFONDEUR, hybrid_search


def faux(classement):
    """Fausse recherche : renvoie toujours ce classement, tronque a n passages."""

    def rechercher(question, n):
        return classement[:n]

    return rechercher


def ids(resultat):
    return [h.chunk_id for h in resultat]


def test_exemple_de_la_conversation():
    resultat = hybrid_search("q", faux(list("ABCDE")), faux(list("CAF")), k=5)
    assert ids(resultat) == list("ACBFD")


def test_k_tronque_le_resultat():
    resultat = hybrid_search("q", faux(list("ABCDE")), faux(list("CAF")), k=2)
    assert ids(resultat) == ["A", "C"]


def test_sans_resultat_bm25_on_retrouve_exactement_les_vecteurs():
    vecteurs = list("ABCDE")
    resultat = hybrid_search("q", faux(vecteurs), faux([]), k=5)
    assert ids(resultat) == vecteurs


def test_sans_resultat_vecteurs_on_retrouve_exactement_bm25():
    mots = list("XYZ")
    assert ids(hybrid_search("q", faux([]), faux(mots), k=5)) == mots


def test_les_deux_vides_donnent_une_liste_vide():
    assert hybrid_search("q", faux([]), faux([])) == []


def test_profondeur_transmise_aux_deux_recherches():
    demandes = []

    def espion(nom):
        def rechercher(question, n):
            demandes.append((nom, question, n))
            return []

        return rechercher

    hybrid_search("ma question", espion("v"), espion("m"), profondeur=7)
    assert demandes == [("v", "ma question", 7), ("m", "ma question", 7)]
    hybrid_search("q", espion("v"), espion("m"))
    assert demandes[-2:] == [("v", "q", PROFONDEUR), ("m", "q", PROFONDEUR)]


def test_un_passage_trouve_par_les_deux_passe_devant():
    """c est 3e en vecteurs et 2e en mots : 1/63 + 1/62 depasse tout passage vu une seule fois."""
    resultat = hybrid_search("q", faux(["a", "b", "c"]), faux(["z", "c"]), k=4)
    assert ids(resultat) == ["c", "a", "z", "b"]
    assert resultat[0].rangs == (3, 2)


def test_poids_donne_la_priorite_a_une_recherche():
    resultat = hybrid_search("q", faux(["a"]), faux(["b"]), poids=[1.0, 3.0], k=2)
    assert ids(resultat) == ["b", "a"]


@pytest.mark.parametrize(("k", "profondeur"), [(0, 20), (5, 0), (-1, 20)])
def test_parametres_invalides(k, profondeur):
    with pytest.raises(ValueError):
        hybrid_search("q", faux(["a"]), faux(["b"]), k=k, profondeur=profondeur)
