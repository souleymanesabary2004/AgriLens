"""Tests des mesures de retrieval : petits cas dont la reponse est connue a la main."""

import numpy as np
import pytest

from agrilens.genai.retrieval_metrics import (
    hit_at_k_fiche,
    hit_at_k_section,
    rank_by_score,
    reciprocal_rank_fiche,
    sign_test_p_value,
)

# Classement de 7 passages : (fiche, section), du plus proche au plus eloigne
CLASSEMENT = [
    ("mildiou", "Symptomes"),
    ("oidium", "Symptomes"),
    ("oidium", "Conditions favorables"),
    ("rouille", "Symptomes"),
    ("mildiou", "Prevention"),
    ("tomate", "Symptomes"),
    ("tomate", "Prevention"),
]


def test_rank_by_score_ordre_decroissant():
    scores = np.array([0.1, 0.9, 0.5])
    assert rank_by_score(scores).tolist() == [1, 2, 0]


def test_rank_by_score_egalite_ordre_du_corpus():
    scores = np.array([0.5, 0.9, 0.5, 0.5])
    assert rank_by_score(scores).tolist() == [1, 0, 2, 3]


def test_hit_fiche_dans_les_5_premiers():
    assert hit_at_k_fiche(CLASSEMENT, ["rouille"]) is True


def test_hit_fiche_hors_des_5_premiers():
    assert hit_at_k_fiche(CLASSEMENT, ["tomate"]) is False


def test_hit_fiche_k_change_le_resultat():
    assert hit_at_k_fiche(CLASSEMENT, ["tomate"], k=6) is True


def test_hit_fiche_plusieurs_fiches_attendues():
    assert hit_at_k_fiche(CLASSEMENT, ["tomate", "oidium"]) is True


def test_hit_section_bonne_fiche_et_bonne_section():
    assert hit_at_k_section(CLASSEMENT, ["oidium"], ["Conditions favorables"]) is True


def test_hit_section_bonne_fiche_mauvaise_section():
    assert hit_at_k_section(CLASSEMENT, ["rouille"], ["Prevention"]) is False


def test_hit_section_bonne_section_mauvaise_fiche():
    assert hit_at_k_section(CLASSEMENT, ["tomate"], ["Symptomes"]) is False


def test_hit_section_exige_la_meme_ligne():
    # mildiou/Symptomes est au rang 1 et oidium/Prevention n'existe pas : pas de melange
    assert hit_at_k_section(CLASSEMENT, ["oidium"], ["Prevention"]) is False


def test_mrr_rang_1():
    assert reciprocal_rank_fiche(CLASSEMENT, ["mildiou"]) == 1.0


def test_mrr_rang_2():
    assert reciprocal_rank_fiche(CLASSEMENT, ["oidium"]) == 0.5


def test_mrr_rang_4():
    assert reciprocal_rank_fiche(CLASSEMENT, ["rouille"]) == 0.25


def test_mrr_premiere_des_fiches_attendues():
    assert reciprocal_rank_fiche(CLASSEMENT, ["rouille", "oidium"]) == 0.5


def test_mrr_fiche_absente():
    assert reciprocal_rank_fiche(CLASSEMENT, ["inconnue"]) == 0.0


# Valeurs de la table de l'ADR 0002
@pytest.mark.parametrize(
    ("only_a", "only_b", "attendu"),
    [
        (3, 1, 0.625),
        (5, 2, 0.453125),
        (8, 2, 0.109375),
        (10, 2, 0.03857421875),
        (9, 1, 0.021484375),
        (12, 4, 0.076812744140625),
        (13, 3, 0.021270751953125),
    ],
)
def test_sign_test_table_adr(only_a, only_b, attendu):
    assert sign_test_p_value(only_a, only_b) == pytest.approx(attendu)


def test_sign_test_symetrique():
    assert sign_test_p_value(9, 1) == sign_test_p_value(1, 9)


def test_sign_test_aucun_desaccord():
    assert sign_test_p_value(0, 0) == 1.0


def test_sign_test_egalite_parfaite():
    assert sign_test_p_value(4, 4) == 1.0
