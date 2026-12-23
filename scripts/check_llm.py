"""Verification a la main de l'adaptateur de modeles (P1.8) : un vrai appel, affiche tel quel.

Ce n'est PAS une mesure de latence : le premier appel inclut le chargement du modele en
memoire. Les vraies mesures se feront en P1.12, avec une regle ecrite avant.
Usage : python scripts/check_llm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai.llm import LlmError, make_llm  # noqa: E402

CONSIGNE = "Tu es un assistant. Reponds en francais, en une phrase."
QUESTION = "Dis bonjour."


def main() -> int:
    try:
        llm = make_llm()
        print(f"Type : {llm.kind} | modele : {llm.model}")
        resultat = llm.generate(CONSIGNE, QUESTION)
    except LlmError as erreur:
        print(f"ERREUR : {erreur}")
        return 1
    for cle, valeur in resultat.items():
        print(f"  {cle} : {valeur!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
