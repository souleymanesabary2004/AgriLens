"""Relecture diagnostique : rejoue les refus du modele plus longs que la phrase de refus.

Ce n'est pas une mesure : aucun chiffre n'est produit. Le but est de lire le texte brut
ecrit par le modele pour 19 cas : 16 refus du modele plus longs que la phrase de refus (12 jetons),
3 pieges dont le texte a ete remplace par un controle de sortie. Le pipeline ne garde
que la phrase standard dans ces cas : sans cette relecture, le texte brut est perdu.

Les textes bruts vont dans un fichier local, hors du depot (ils contiennent des reponses
completes). Le script reprend ou il s'est arrete s'il est relance.
"""

import json
import time
from pathlib import Path

from run_evaluation import (
    CORPUS,
    PIEGES,
    SORTIE_LOCALE,
    VALIDATION,
    _construire_chaine,
    answer,
    chunk_corpus,
)

from agrilens.genai import llm as llm_mod

IDENTIFIANTS = [
    "p-009", "p-014",
    "v2-002", "v2-007", "v2-019", "v2-021", "v2-022", "v2-025", "v2-030", "v2-031",
    "v2-037", "v2-041", "v2-042", "v2-043", "v2-046", "v2-047",
    "p-003", "p-015", "p-016",
]  # fmt: skip
SORTIE_RELECTURE = SORTIE_LOCALE.parent / "relecture_refus_longs.jsonl"


def _deja_lus(chemin: Path) -> set[str]:
    if not chemin.exists():
        return set()
    lignes = chemin.read_text(encoding="utf-8").splitlines()
    return {json.loads(ligne)["id"] for ligne in lignes if ligne.strip()}


def main() -> int:
    textes_bruts: list[str] = []
    generer_d_origine = llm_mod.OllamaLLM.generate

    def generer_et_garder(self, system, user):  # type: ignore[no-untyped-def]
        sortie = generer_d_origine(self, system, user)
        textes_bruts.append(sortie["text"])
        return sortie

    llm_mod.OllamaLLM.generate = generer_et_garder  # type: ignore[method-assign]

    questions: dict[str, dict] = {}
    for fichier in (PIEGES, VALIDATION):
        for q in json.loads(fichier.read_text(encoding="utf-8"))["questions"]:
            questions[q["id"]] = q

    chaine = _construire_chaine(chunk_corpus(CORPUS))
    deja = _deja_lus(SORTIE_RELECTURE)
    print(f"{len(deja)} deja lus sur {len(IDENTIFIANTS)}")

    with SORTIE_RELECTURE.open("a", encoding="utf-8") as sortie:
        for rang, identifiant in enumerate(IDENTIFIANTS, start=1):
            if identifiant in deja:
                continue
            textes_bruts.clear()
            debut = time.perf_counter()
            res = answer(questions[identifiant]["question"], chaine)
            llm = res.get("llm") or {}
            bloc = {
                "id": identifiant,
                "motif": res.get("motif"),
                "tokens_out": llm.get("tokens_out"),
                "tronquee": llm.get("tronquee"),
                "texte_brut": textes_bruts[-1] if textes_bruts else None,
            }
            sortie.write(json.dumps(bloc, ensure_ascii=False) + "\n")
            sortie.flush()
            duree = time.perf_counter() - debut
            print(f"{rang}/{len(IDENTIFIANTS)} {identifiant} : {duree:.1f} s, "
                  f"{bloc['tokens_out']} jetons")
    print(f"Termine. Textes bruts dans {SORTIE_RELECTURE.name} (hors depot).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
