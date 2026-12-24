"""Verifie que chaque reglage mesure correspond a son fichier de resultat."""

import json
import math
from pathlib import Path

from agrilens.genai.reglages import SEUIL_PERTINENCE, SOURCE_SEUIL_PERTINENCE
from agrilens.genai.seuil import choisir_seuil

RACINE = Path(__file__).resolve().parents[1]


def _resultat() -> dict:
    return json.loads((RACINE / SOURCE_SEUIL_PERTINENCE).read_text(encoding="utf-8"))


def test_seuil_est_un_nombre_fini():
    assert math.isfinite(SEUIL_PERTINENCE)


def test_seuil_egal_a_celui_du_fichier_de_resultat():
    decision = _resultat()["decision"]
    assert decision["adopte"] is True
    assert SEUIL_PERTINENCE == decision["seuil"]


def test_decision_recalculee_depuis_les_notes_enregistrees():
    resultat = _resultat()
    regle = resultat["regle"]
    recalcule = choisir_seuil(
        list(resultat["notes_a"].values()),
        list(resultat["notes_b"].values()),
        max_faux_refus=regle["max_faux_refus"],
        part_min=regle["part_min_refuses"],
    )
    assert recalcule == resultat["decision"]
