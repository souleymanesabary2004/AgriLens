"""Tests de l assemblage du pipeline : faux outils, aucun modele, aucun reseau."""

import math

import pytest
from langchain_core.runnables import Runnable

from agrilens.genai.hybrid import hybrid_search
from agrilens.genai.pipeline import answer, build_chain
from agrilens.genai.prompt import PROMPT_VERSION, REFUSAL

TEXTES = {
    f"fiche::sec::{n}": t
    for n, t in enumerate(
        [
            "Les cabosses attaqu\u00e9es se fl\u00e9trissent et pr\u00e9sentent de petits trous.",
            "Le foreur prosp\u00e8re par temps chaud et humide en saison des pluies.",
            "La r\u00e9colte se fait quand les cabosses sont m\u00fbres.",
            "Le s\u00e9chage des f\u00e8ves dure plusieurs jours au soleil.",
            "La fermentation des f\u00e8ves se fait en caisses couvertes.",
            "Le sol doit rester humide mais bien drain\u00e9.",
            "Les arbres \u00e2g\u00e9s produisent moins de cabosses.",
            "L'ombrage prot\u00e8ge les jeunes plants du soleil.",
        ],
        1,
    )
}
IDS = list(TEXTES)
P1 = IDS[0]
P2 = IDS[1]


class FauxLlm:
    def __init__(self, texte):
        self.texte = texte
        self.appels = []

    def generate(self, system, user):
        self.appels.append((system, user))
        return {"text": self.texte, "latency_s": 0.1, "model": "faux", "cost_eur": 0.0}


def chaine(llm, notes=None, min_score=0.0, seuil_soutien=0.5, **options):
    notes = notes or {P1: 5.0, P2: 3.0}

    def scorer(question, passages):
        return [notes.get(i, -9.0) for p in passages for i in IDS if TEXTES[i] == p]

    return build_chain(
        rechercher_vecteurs=lambda q, n: IDS[:n],
        rechercher_mots=lambda q, n: list(reversed(IDS))[:n],
        textes=TEXTES,
        scorer=scorer,
        llm=llm,
        min_score=min_score,
        seuil_soutien=seuil_soutien,
        **options,
    )


def test_la_chaine_est_un_maillon_langchain():
    assert isinstance(chaine(FauxLlm("x")), Runnable)


def test_bonne_reponse_acceptee():
    llm = FauxLlm(f"Les cabosses attaqu\u00e9es se fl\u00e9trissent [{P1}].")
    r = answer("Comment reconna\u00eetre le foreur ?", chaine(llm))
    assert r["refus"] is False and r["motif"] == "ok"
    assert r["reponse"].startswith("Les cabosses") and r["citations"] == [P1]
    assert len(llm.appels) == 1 and r["prompt_version"] == PROMPT_VERSION
    assert r["llm"]["model"] == "faux" and "text" not in r["llm"]
    assert set(r["durees_s"]) == {"recherche", "reclassement", "seuil", "generation", "controle"}


def test_seuil_non_atteint_refuse_sans_appeler_le_modele():
    llm = FauxLlm(f"x [{P1}]")
    r = answer("q", chaine(llm, min_score=10.0))
    assert r["refus"] is True and r["motif"] == "seuil" and r["reponse"] == REFUSAL
    assert llm.appels == [] and "generation" not in r["durees_s"]
    assert r["score_max"] == 5.0


def test_aucun_candidat_refuse_sans_appeler_le_modele():
    llm = FauxLlm("x")
    ch = build_chain(
        rechercher_vecteurs=lambda q, n: [],
        rechercher_mots=lambda q, n: [],
        textes=TEXTES,
        scorer=lambda q, p: [],
        llm=llm,
        min_score=0.0,
        seuil_soutien=0.5,
    )
    r = answer("q", ch)
    assert r["motif"] == "aucun_passage" and r["refus"] is True and llm.appels == []


def test_refus_du_modele_est_rendu_comme_refus():
    r = answer("q", chaine(FauxLlm(REFUSAL)))
    assert r["refus"] is True and r["motif"] == "refus_du_modele" and r["reponse"] == REFUSAL


def test_citation_inconnue_donne_un_refus():
    r = answer("q", chaine(FauxLlm("Les cabosses se fl\u00e9trissent [inventee::x::9].")))
    assert r["refus"] is True and r["motif"] == "citation_inconnue"


def test_reponse_sans_citation_donne_un_refus():
    r = answer("q", chaine(FauxLlm("Les cabosses se fl\u00e9trissent.")))
    assert r["refus"] is True and r["motif"] == "aucune_citation"


def test_soutien_lexical_insuffisant_donne_un_refus():
    llm = FauxLlm(f"Le tracteur n\u00e9cessite une r\u00e9vision annuelle [{P1}].")
    r = answer("q", chaine(llm))
    assert r["refus"] is True and r["motif"] == "soutien_insuffisant"
    assert r["soutien"]["score"] < 0.5 and r["llm"] is not None


def test_seuls_les_cinq_meilleurs_passages_vont_au_modele():
    notes = {i: float(n) for n, i in enumerate(IDS)}  # le dernier a la meilleure note
    llm = FauxLlm(f"x [{IDS[-1]}]")
    r = answer("q", chaine(llm, notes=notes))
    user = llm.appels[0][1]
    assert r["passages"] == list(reversed(IDS))[:5]
    assert all(f"[{i}]" in user for i in r["passages"])
    assert all(f"[{i}]" not in user for i in IDS[:3])


def test_question_vide_est_refusee_sans_rien_appeler():
    llm = FauxLlm("x")
    with pytest.raises(ValueError):
        answer("   ", chaine(llm))
    assert llm.appels == []


@pytest.mark.parametrize(
    "options",
    [
        {"min_score": math.nan},
        {"seuil_soutien": 1.5},
        {"k_final": 0},
        {"k_final": 5, "k_candidats": 3},
    ],
)
def test_reglages_invalides_sont_refuses_a_la_construction(options):
    with pytest.raises(ValueError):
        chaine(FauxLlm("x"), **options)


def test_erreur_du_modele_n_est_pas_cachee():
    class Casse:
        def generate(self, system, user):
            raise RuntimeError("panne")

    with pytest.raises(RuntimeError):
        answer("q", chaine(Casse()))


def recherches():
    return (lambda q, n: IDS[:n]), (lambda q, n: list(reversed(IDS))[:n])


def chaine_sans_reclasseur(llm, **options):
    vecteurs, mots = recherches()

    def interdit(question, passages):
        raise AssertionError("le reclasseur ne doit pas etre appele")

    return build_chain(
        rechercher_vecteurs=vecteurs,
        rechercher_mots=mots,
        textes=TEXTES,
        scorer=interdit,
        llm=llm,
        min_score=options.pop("min_score", 0.0),
        seuil_soutien=0.5,
        use_reranker=False,
        **options,
    )


def test_controle_reclasseur_eteint_redonne_la_recherche_hybride_de_p1_6():
    vecteurs, mots = recherches()
    attendu = [h.chunk_id for h in hybrid_search("q", vecteurs, mots, k=5)]
    llm = FauxLlm(f"x [{attendu[0]}]")
    r = answer("q", chaine_sans_reclasseur(llm))
    assert r["passages"] == attendu


def test_l_interrupteur_change_vraiment_les_passages():
    notes = {i: float(n) for n, i in enumerate(IDS)}  # le dernier a la meilleure note
    allume = answer("q", chaine(FauxLlm(f"x [{IDS[-1]}]"), notes=notes))
    eteint = answer("q", chaine_sans_reclasseur(FauxLlm(f"x [{IDS[0]}]")))
    assert allume["passages"] != eteint["passages"]


def test_reclasseur_eteint_n_est_jamais_appele_et_n_applique_pas_de_seuil():
    llm = FauxLlm(f"Les cabosses attaqu\u00e9es se fl\u00e9trissent [{P1}].")
    r = answer("q", chaine_sans_reclasseur(llm, min_score=1e9))
    assert r["reranker"] is False and r["seuil_applique"] is False
    assert r["score_max"] is None and len(llm.appels) == 1
    assert "reclassement" not in r["durees_s"] and "seuil" not in r["durees_s"]


def test_reclasseur_allume_applique_le_seuil_et_le_dit():
    llm = FauxLlm(f"Les cabosses attaqu\u00e9es se fl\u00e9trissent [{P1}].")
    r = answer("q", chaine(llm))
    assert r["reranker"] is True and r["seuil_applique"] is True


def test_reclasseur_allume_sans_scorer_est_refuse():
    vecteurs, mots = recherches()
    with pytest.raises(ValueError):
        build_chain(
            rechercher_vecteurs=vecteurs,
            rechercher_mots=mots,
            textes=TEXTES,
            scorer=None,
            llm=FauxLlm("x"),
            min_score=0.0,
            seuil_soutien=0.5,
        )
