"""Tests de la recherche par mots exacts (BM25), P1.5.

Le decoupage en mots n'a besoin d'aucun paquet externe : il tourne partout, CI
comprise. Les tests de Bm25Index ont besoin de rank-bm25 : ils sont ignores la
ou le paquet est absent.
"""

import pytest

from agrilens.genai.lexical import Bm25Index, normaliser_mots_vides, tokenize

CORPUS = {
    "rouille": "Rouille jaune du bl\u00e9 : pustules jaunes sur les feuilles",
    "oidium": "O\u00efdium de la vigne : feutrage blanc sur les feuilles",
    "mildiou": "Mildiou de la pomme de terre : taches brunes sur les feuilles",
    "septoriose": "Septoriose du bl\u00e9 : taches brunes allong\u00e9es",
    "azote": "Carence en azote du ma\u00efs : jaunissement des feuilles",
}


def index_test() -> Bm25Index:
    pytest.importorskip("rank_bm25")
    return Bm25Index(list(CORPUS), list(CORPUS.values()))


# --- decoupage en mots -------------------------------------------------------


def test_tokenize_minuscules_accents_ponctuation():
    assert tokenize("Rouille du Bl\u00e9, \u00e0 l'\u0153uf !") == ["rouille", "du", "ble", "oeuf"]


def test_tokenize_chiffres_gardes_et_texte_vide():
    assert tokenize("pH 6,5") == ["ph"]
    assert tokenize("bl\u00e9 42") == ["ble", "42"]
    assert tokenize("") == []
    assert tokenize("  ! ? ") == []


# --- mots vides --------------------------------------------------------------

MOTS_VIDES_TEST = frozenset({"le", "la", "les", "de", "du", "des", "sur", "et"})


def test_tokenize_sans_mots_vides_par_defaut():
    assert tokenize("la rouille du bl\u00e9") == ["la", "rouille", "du", "ble"]


def test_tokenize_avec_mots_vides():
    assert tokenize("la rouille du bl\u00e9", MOTS_VIDES_TEST) == ["rouille", "ble"]


def test_normaliser_mots_vides_accents_majuscules_et_lettres_seules():
    liste = ["\u00e9t\u00e9", "M\u00caME", "\u00e0", "l", "qu", "\u00e9taient"]
    assert normaliser_mots_vides(liste) == frozenset({"ete", "meme", "qu", "etaient"})


def test_liste_normalisee_retire_les_mots_accentues_des_passages():
    brute = normaliser_mots_vides(["\u00e9t\u00e9"])
    assert tokenize("En \u00e9t\u00e9, le bl\u00e9", brute) == ["en", "le", "ble"]


# --- BM25 ----------------------------------------------------------------------


def test_bm25_mot_rare_place_le_bon_passage_en_premier():
    index = index_test()
    assert index.search("pustules")[0].chunk_id == "rouille"
    assert index.search("o\u00efdium")[0].chunk_id == "oidium"


def test_bm25_insensible_aux_accents_et_aux_majuscules():
    index = index_test()
    ids = {h.chunk_id for h in index.search("BLE")}
    assert ids == {"rouille", "septoriose"}


def test_bm25_aucun_mot_connu_ne_renvoie_rien():
    """Le piege de BM25Retriever : ici, pas de passage au score nul."""
    index = index_test()
    assert index.search("zzzz inconnu") == []
    assert index.search("") == []
    assert index.search("?!") == []


def test_bm25_scores_positifs_decroissants_et_k_respecte():
    index = index_test()
    hits = index.search("feuilles bl\u00e9 taches", k=3)
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_bm25_resultat_deterministe():
    index = index_test()
    assert index.search("feuilles") == index.search("feuilles")


def test_bm25_construction_invalide():
    pytest.importorskip("rank_bm25")
    with pytest.raises(ValueError, match="longueur"):
        Bm25Index(["a", "b"], ["un texte"])
    with pytest.raises(ValueError, match="vide"):
        Bm25Index([], [])
    with pytest.raises(ValueError, match="doublons"):
        Bm25Index(["a", "a"], ["un texte", "autre texte"])


def test_bm25_avec_mots_vides_une_question_de_mots_vides_ne_renvoie_rien():
    pytest.importorskip("rank_bm25")
    index = Bm25Index(list(CORPUS), list(CORPUS.values()), mots_vides=MOTS_VIDES_TEST)
    assert index.search("le de la") == []
    assert index.search("pustules")[0].chunk_id == "rouille"


def test_bm25_mots_vides_appliques_aux_passages_et_a_la_question():
    pytest.importorskip("rank_bm25")
    avec = Bm25Index(list(CORPUS), list(CORPUS.values()), mots_vides=MOTS_VIDES_TEST)
    sans = Bm25Index(list(CORPUS), list(CORPUS.values()))
    assert [h.chunk_id for h in sans.search("de")] != []
    assert avec.search("de") == []
