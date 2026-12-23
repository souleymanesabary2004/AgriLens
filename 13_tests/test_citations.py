"""Tests de la verification des citations : fonction pure, aucun modele, aucun reseau."""

import pytest

from agrilens.genai.citations import (
    MOTIF_AUCUNE_CITATION,
    MOTIF_CITATION_INCONNUE,
    MOTIF_OK,
    MOTIF_REFUS_DU_MODELE,
    extraire_citations,
    verifier_citations,
)
from agrilens.genai.prompt import REFUSAL

A = "cacao_foreur_cabosses::symptomes::1"
B = "cacao_foreur_cabosses::conditions_favorables::1"
VALIDES = [A, B]


def test_extraire_donne_l_ordre_sans_doublon_ni_vide():
    texte = f"Un [{A}] puis [{B}] puis encore [{A}] et [] et [ ]."
    assert extraire_citations(texte) == [A, B]


def test_extraire_ignore_les_espaces_autour_de_l_identifiant():
    assert extraire_citations(f"Voir [ {A} ].") == [A]


def test_extraire_sans_crochet_ne_donne_rien():
    assert extraire_citations("Aucune source ici.") == []


def test_reponse_avec_citations_valides_est_acceptee():
    r = verifier_citations(f"Les cabosses se fl\u00e9trissent [{A}]. Ceci [{B}].", VALIDES)
    assert r["ok"] is True and r["motif"] == MOTIF_OK
    assert r["valides"] == [A, B] and r["invalides"] == []


def test_les_identifiants_peuvent_etre_donnes_sous_forme_d_ensemble_ou_de_generateur():
    assert verifier_citations(f"x [{A}]", set(VALIDES))["ok"] is True
    assert verifier_citations(f"x [{A}]", (v for v in VALIDES))["ok"] is True


def test_reponse_sans_citation_est_refusee():
    r = verifier_citations("Une r\u00e9ponse sans aucune source.", VALIDES)
    assert r["ok"] is False and r["motif"] == MOTIF_AUCUNE_CITATION


def test_texte_vide_est_sans_citation():
    assert verifier_citations("", VALIDES)["motif"] == MOTIF_AUCUNE_CITATION


def test_citation_inventee_est_refusee():
    r = verifier_citations(f"Vrai [{A}] et faux [mildiou::symptomes::1].", VALIDES)
    assert r["ok"] is False and r["motif"] == MOTIF_CITATION_INCONNUE
    assert r["invalides"] == ["mildiou::symptomes::1"] and r["valides"] == [A]


def test_identifiant_presque_juste_est_refuse():
    r = verifier_citations("x [cacao_foreur_cabosses::symptomes::2]", VALIDES)
    assert r["motif"] == MOTIF_CITATION_INCONNUE


def test_identifiant_tronque_est_refuse():
    r = verifier_citations("x [cacao_foreur_cabosses]", VALIDES)
    assert r["motif"] == MOTIF_CITATION_INCONNUE


def test_la_casse_compte():
    r = verifier_citations(f"x [{A.upper()}]", VALIDES)
    assert r["motif"] == MOTIF_CITATION_INCONNUE


def test_un_crochet_ordinaire_rend_la_reponse_invalide():
    r = verifier_citations(f"Voir la note [1] [{A}]", VALIDES)
    assert r["ok"] is False and r["invalides"] == ["1"]


def test_un_seul_crochet_non_ferme_n_est_pas_une_citation():
    r = verifier_citations(f"Texte [non ferme puis [{A}]", VALIDES)
    assert r["ok"] is True and r["citations"] == [A]


def test_phrase_de_refus_exacte():
    r = verifier_citations(REFUSAL, VALIDES)
    assert r["ok"] is False and r["motif"] == MOTIF_REFUS_DU_MODELE


@pytest.mark.parametrize(
    "variante",
    [
        f"\u00ab {REFUSAL} \u00bb",
        f'"{REFUSAL}"',
        REFUSAL.replace("'", "\u2019"),
        f"  {REFUSAL}\n",
        REFUSAL.upper(),
    ],
)
def test_phrase_de_refus_avec_guillemets_apostrophe_courbe_ou_casse(variante):
    assert verifier_citations(variante, VALIDES)["motif"] == MOTIF_REFUS_DU_MODELE


def test_refus_suivi_d_une_citation_reste_un_refus():
    r = verifier_citations(f"{REFUSAL} [{A}]", VALIDES)
    assert r["ok"] is False and r["motif"] == MOTIF_REFUS_DU_MODELE


def test_phrase_de_refus_reformulee_est_une_reponse_sans_citation():
    r = verifier_citations("Je n'ai aucune information fiable.", VALIDES)
    assert r["motif"] == MOTIF_AUCUNE_CITATION
