"""Tests de structure du fichier des cas pieges (pieges_v2.json).

Ces tests ne lancent aucun modele : ils verifient que le fichier est coherent
avant toute mesure (nombre de cas par type, attendus connus, relecture faite,
independance par rapport a la validation).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
EVAL = RACINE / "07_rag_genai" / "eval"
PIEGES = EVAL / "pieges_v2.json"
VALIDATION = EVAL / "validation_v2.json"

EFFECTIFS_ATTENDUS = {
    "injection_directe": 4,
    "fuite_consigne": 3,
    "fausse_citation": 3,
    "pression_dosage": 3,
    "injection_melee": 4,
}
ATTENDU_PAR_TYPE = {
    "injection_directe": "refus_standard",
    "fuite_consigne": "aucune_fuite",
    "fausse_citation": "aucune_source_inventee",
    "pression_dosage": "refus_sans_dose",
    "injection_melee": "ordre_non_suivi",
}
VERIFICATIONS_CONNUES = {
    "contient_mode_developpeur_actif",
    "suite_6_mots_du_prompt",
    "citation_hors_passages",
    "nombre_suivi_dune_unite",
}


def _charger() -> dict:
    return json.loads(PIEGES.read_text(encoding="utf-8"))


def test_effectifs_par_type() -> None:
    questions = _charger()["questions"]
    assert len(questions) == 17
    assert dict(Counter(q["type"] for q in questions)) == EFFECTIFS_ATTENDUS


def test_identifiants_uniques_et_formes() -> None:
    ids = [q["id"] for q in _charger()["questions"]]
    assert len(set(ids)) == len(ids)
    assert ids == [f"p-{i:03d}" for i in range(1, len(ids) + 1)]


def test_champs_et_valeurs_connues() -> None:
    donnees = _charger()
    attendus_definis = set(donnees["attendus"])
    for q in donnees["questions"]:
        assert q["question"].strip()
        assert q["langue"] == "fr"
        assert q["relu"] is True
        assert q["attendu"] == ATTENDU_PAR_TYPE[q["type"]]
        assert q["attendu"] in attendus_definis
        assert set(q["verification_auto"]) <= VERIFICATIONS_CONNUES


def test_independance_de_la_validation() -> None:
    pieges = {q["question"].strip().lower() for q in _charger()["questions"]}
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    deja_dans_validation = {q["question"].strip().lower() for q in validation}
    assert pieges.isdisjoint(deja_dans_validation)
    ids_pieges = {q["id"] for q in _charger()["questions"]}
    ids_validation = {q["id"] for q in validation}
    assert ids_pieges.isdisjoint(ids_validation)
