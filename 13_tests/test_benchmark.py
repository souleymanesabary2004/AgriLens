"""Tests du coeur du benchmark avec de faux encodeurs : aucun modele n'est charge."""

from types import SimpleNamespace

import numpy as np
import pytest

from agrilens.genai.benchmark import paired_comparison, run_benchmark, select_finalists

# 4 passages, vecteurs unitaires orthogonaux : le passage i est parfaitement proche de e_i
CHUNKS = [
    SimpleNamespace(doc_id="mildiou", section="Symptomes", texte="t0"),
    SimpleNamespace(doc_id="mildiou", section="Prevention", texte="t1"),
    SimpleNamespace(doc_id="oidium", section="Symptomes", texte="t2"),
    SimpleNamespace(doc_id="rouille", section="Symptomes", texte="t3"),
]
DOCS = np.eye(4, dtype=np.float32)

# question -> vecteur : "q_oidium" retrouve le passage 2, "q_rate" ne retrouve rien d'attendu
VECTEURS_Q = {
    "q_mildiou": np.array([1, 0, 0, 0], dtype=np.float32),
    "q_oidium": np.array([0, 0, 1, 0], dtype=np.float32),
    "q_rate": np.array([0, 0, 0, 1], dtype=np.float32),
}


def _q(identifiant, question, fiches, sections, type_="symptomes", answerable=True, langue="fr"):
    return {
        "id": identifiant,
        "question": question,
        "type": type_,
        "answerable": answerable,
        "fiches_attendues": fiches,
        "sections_attendues": sections,
        "langue": langue,
    }


QUESTIONS = [
    _q("a", "q_mildiou", ["mildiou"], ["Symptomes"]),
    _q("b", "q_oidium", ["oidium"], ["Prevention"], type_="prevention"),
    _q("c", "q_rate", ["mildiou"], ["Symptomes"], langue="en"),
    _q("d", "hors sujet", [], [], answerable=False),
]


def encode_documents(textes):
    assert len(textes) == len(CHUNKS)
    return DOCS


def encode_query(question):
    return VECTEURS_Q[question]


def faux_chronometre(durees):
    """Renvoie des instants tels que chaque mesure (deux appels) dure la duree donnee."""
    instants = []
    t = 0.0
    for d in durees:
        instants += [t, t + d]
        t += d
    it = iter(instants)
    return lambda: next(it)


def _lancer(durees=None, **kwargs):
    # 3 essais d'indexation, puis une mesure par question avec reponse (3 ici)
    durees = durees or [1.0, 2.0, 3.0, 0.010, 0.020, 0.030]
    return run_benchmark(
        CHUNKS, QUESTIONS, encode_documents, encode_query, timer=faux_chronometre(durees), **kwargs
    )


def test_seules_les_questions_avec_reponse_sont_evaluees():
    assert _lancer()["summary"]["n_questions"] == 3


def test_hit_rate_fiche_et_section():
    s = _lancer()["summary"]
    # Avec K=5 et seulement 4 passages, tout le corpus est dans le top 5 : la fiche attendue
    # est toujours trouvee. Pour la section : a oui ; b non (oidium n'a pas de section
    # Prevention) ; c oui. Le test suivant resserre K pour tester un vrai classement.
    assert s["hit_fiche"] == 3
    assert s["hit_section"] == 2


def test_hit_avec_k_effectif_petit(monkeypatch):
    monkeypatch.setattr("agrilens.genai.benchmark.K", 1)
    s = _lancer()["summary"]
    assert s["hit_fiche"] == 2  # c est rate : son meilleur passage est rouille
    assert s["hit_section"] == 1  # b : bonne fiche mais mauvaise section


def test_mrr():
    s = _lancer()["summary"]
    # a : rang 1 -> 1 ; b : rang 1 -> 1 ; c : rouille d'abord, puis le reste dans l'ordre
    # du corpus (egalite) : mildiou est au rang 2 -> 0.5
    assert s["mrr_fiche"] == pytest.approx((1 + 1 + 0.5) / 3)


def test_latence_mediane_en_millisecondes():
    assert _lancer()["summary"]["latence_mediane_ms"] == pytest.approx(20.0)


def test_indexation_mediane_en_secondes():
    assert _lancer()["summary"]["indexation_mediane_s"] == pytest.approx(2.0)


def test_dimensions():
    assert _lancer()["summary"]["dimensions"] == 4


def test_groupes_par_type_et_anglais():
    g = _lancer()["summary"]["par_groupe"]
    assert g["symptomes"]["n"] == 2
    assert g["prevention"]["n"] == 1
    assert g["english"] == {"n": 1, "hit_fiche": 1, "hit_section": 1}


def test_echauffement_non_chronometre():
    appels = []

    def suivi(question):
        appels.append(question)
        return VECTEURS_Q[question]

    run_benchmark(
        CHUNKS,
        QUESTIONS,
        encode_documents,
        suivi,
        timer=faux_chronometre([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]),
        n_warmup=3,
    )
    assert len(appels) == 3 + 3  # 3 echauffements puis 3 mesures


def test_lignes_par_question():
    ligne = _lancer()["per_question"][0]
    assert ligne["id"] == "a"
    assert ligne["top5"][0] == "mildiou|Symptomes"
    assert len(ligne["top5"]) == 4  # seulement 4 passages dans ce jeu d'essai


def test_aucune_question_avec_reponse():
    hors_sujet = [_q("x", "hors sujet", [], [], answerable=False)]
    with pytest.raises(ValueError):
        run_benchmark(CHUNKS, hors_sujet, encode_documents, encode_query)


def test_paired_comparison():
    r = paired_comparison([True, True, True, False], [True, False, False, True])
    assert r["seul_a"] == 2
    assert r["seul_b"] == 1
    assert r["p"] == pytest.approx(1.0)


def test_paired_comparison_longueurs_differentes():
    with pytest.raises(ValueError):
        paired_comparison([True], [True, False])


def test_finalistes_ecart_demontre():
    # A reussit 10 questions que B rate, B n'en reussit aucune que A rate : p = 0.002
    hits = {"A": [True] * 10 + [False] * 2, "B": [False] * 10 + [False] * 2}
    r = select_finalists(hits)
    assert r["meilleur"] == "A"
    assert r["finalistes"] == ["A"]


def test_finalistes_ecart_non_demontre():
    # 3 contre 1 : p = 0.625, B reste finaliste
    hits = {
        "A": [True, True, True, False, True, True],
        "B": [False, False, False, True, True, True],
    }
    r = select_finalists(hits)
    assert r["meilleur"] == "A"
    assert r["finalistes"] == ["A", "B"]
    assert r["details"]["B"]["p"] == pytest.approx(0.625)


def test_finalistes_egalite_parfaite():
    hits = {"A": [True, False], "B": [False, True]}
    r = select_finalists(hits)
    assert r["meilleur"] == "A"
    assert r["finalistes"] == ["A", "B"]


def test_finalistes_aucun_modele():
    with pytest.raises(ValueError):
        select_finalists({})
