"""Tests du soutien lexical : fonction pure, aucun modele, aucun reseau."""

import pytest

from agrilens.genai.citations import soutien_lexical

A = "cacao_foreur_cabosses::symptomes::1"
B = "cacao_foreur_cabosses::conditions_favorables::1"
PASSAGES = {
    A: "Les cabosses attaqu\u00e9es se fl\u00e9trissent et pr\u00e9sentent de petits trous de sortie.",
    B: "Le foreur prosp\u00e8re par temps chaud et humide, surtout en saison des pluies.",
}


def test_phrase_reprise_du_passage_a_un_score_de_un():
    r = soutien_lexical(f"Les cabosses attaqu\u00e9es se fl\u00e9trissent [{A}].", PASSAGES, 0.5)
    assert r["score"] == 1.0 and r["ok"] is True
    assert r["passages_cites"] == [A]


def test_phrase_sans_rapport_est_refusee():
    r = soutien_lexical(
        f"Le tracteur n\u00e9cessite une r\u00e9vision annuelle [{A}].", PASSAGES, 0.5
    )
    assert r["score"] < 0.5 and r["ok"] is False


def test_seuls_les_passages_cites_comptent():
    texte = f"Le foreur prosp\u00e8re par temps chaud et humide [{A}]."
    assert soutien_lexical(texte, PASSAGES, 0.5)["ok"] is False
    texte_b = f"Le foreur prosp\u00e8re par temps chaud et humide [{B}]."
    assert soutien_lexical(texte_b, PASSAGES, 0.5)["ok"] is True


def test_accents_et_majuscules_sont_ignores():
    r = soutien_lexical(f"LES CABOSSES ATTAQUEES SE FLETRISSENT [{A}]", PASSAGES, 0.9)
    assert r["score"] == 1.0


def test_pluriel_et_singulier_sont_rapproches():
    r = soutien_lexical(f"La cabosse attaqu\u00e9e [{A}]", PASSAGES, 0.9)
    assert r["score"] == 1.0


def test_les_mots_de_l_identifiant_ne_comptent_pas():
    r = soutien_lexical(f"[{A}]", PASSAGES, 0.0)
    assert r["mots_reponse"] == 0 and r["ok"] is False


def test_petits_mots_outils_sont_ecartes():
    r = soutien_lexical(f"le la de et un une [{A}]", PASSAGES, 0.0)
    assert r["mots_reponse"] == 0


def test_identifiant_inconnu_est_ignore_et_rend_ok_faux():
    r = soutien_lexical("Les cabosses se fl\u00e9trissent [inconnu::x::1].", PASSAGES, 0.0)
    assert r["passages_cites"] == [] and r["ok"] is False


def test_un_nombre_est_un_mot_plein():
    passages = {A: "Traiter 15 jours avant la r\u00e9colte."}
    assert soutien_lexical(f"15 jours [{A}]", passages, 1.0)["ok"] is True
    assert soutien_lexical(f"20 jours [{A}]", passages, 1.0)["ok"] is False


def test_seuil_hors_de_zero_un_est_refuse():
    with pytest.raises(ValueError):
        soutien_lexical(f"x [{A}]", PASSAGES, 1.5)
    with pytest.raises(ValueError):
        soutien_lexical(f"x [{A}]", PASSAGES, -0.1)


def test_la_fonction_ne_modifie_pas_ses_entrees_et_est_deterministe():
    copie = dict(PASSAGES)
    texte = f"Les cabosses se fl\u00e9trissent [{A}]."
    assert soutien_lexical(texte, PASSAGES, 0.5) == soutien_lexical(texte, PASSAGES, 0.5)
    assert PASSAGES == copie
