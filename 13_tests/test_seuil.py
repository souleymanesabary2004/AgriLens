"""Tests de la regle de choix du seuil (P1.10d), sur des notes inventees."""

import math

import pytest

from agrilens.genai.seuil import choisir_seuil

AVEC = [5.0, 6.0, 7.0, 8.0, 9.0]


def test_candidat_et_adoption_quand_les_groupes_se_separent():
    r = choisir_seuil(AVEC, [1.0, 2.0, 3.0, 4.0])
    assert r["candidat"] == 6.0
    assert r["adopte"] is True
    assert r["seuil"] == 6.0
    assert r["faux_refus"] == 1
    assert r["refuses_sans_reponse"] == 4


def test_non_adopte_quand_le_groupe_sans_reponse_a_de_bonnes_notes():
    r = choisir_seuil(AVEC, [8.0, 9.0, 10.0, 4.0])
    assert r["candidat"] == 6.0
    assert r["adopte"] is False
    assert r["seuil"] is None
    assert r["refuses_sans_reponse"] == 1


def test_tolerance_zero_faux_refus_prend_la_plus_petite_note():
    r = choisir_seuil(AVEC, [1.0, 2.0], max_faux_refus=0)
    assert r["candidat"] == 5.0
    assert r["faux_refus"] == 0


def test_note_egale_au_seuil_n_est_pas_refusee():
    r = choisir_seuil(AVEC, [6.0, 6.0, 1.0, 1.0])
    assert r["candidat"] == 6.0
    assert r["refuses_sans_reponse"] == 2


def test_egalites_dans_le_groupe_avec_reponse():
    r = choisir_seuil([5.0, 5.0, 5.0, 9.0], [1.0])
    assert r["candidat"] == 5.0
    assert r["faux_refus"] == 0


def test_moitie_arrondie_vers_le_haut():
    sans_onze_dont_cinq_bas = [0.0] * 5 + [99.0] * 6
    sans_onze_dont_six_bas = [0.0] * 6 + [99.0] * 5
    assert choisir_seuil(AVEC, sans_onze_dont_cinq_bas)["refuses_requis"] == 6
    assert choisir_seuil(AVEC, sans_onze_dont_cinq_bas)["adopte"] is False
    assert choisir_seuil(AVEC, sans_onze_dont_six_bas)["adopte"] is True


def test_notes_negatives_acceptees():
    r = choisir_seuil([-3.0, -2.0, -1.0], [-9.0, -8.0])
    assert r["candidat"] == -2.0
    assert r["adopte"] is True


def test_groupes_vides_refuses():
    with pytest.raises(ValueError):
        choisir_seuil([], [1.0])
    with pytest.raises(ValueError):
        choisir_seuil(AVEC, [])


def test_note_non_finie_refusee():
    with pytest.raises(ValueError):
        choisir_seuil([1.0, math.nan], [1.0])
    with pytest.raises(ValueError):
        choisir_seuil(AVEC, [math.inf])


def test_reglages_invalides():
    with pytest.raises(ValueError):
        choisir_seuil(AVEC, [1.0], max_faux_refus=-1)
    with pytest.raises(ValueError):
        choisir_seuil(AVEC, [1.0], part_min=1.5)
