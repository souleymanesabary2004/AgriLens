"""Diagnostic : les refus a tort viennent-ils de la recherche ou du modele ?

Pour chaque question de validation ou une reponse etait attendue, on regarde si au moins un
passage attendu (meme fiche, meme section) figurait parmi ceux donnes au modele, puis on
croise cette information avec le refus. Aucun texte n'est affiche, uniquement des effectifs.

Ce n'est pas une mesure de reference : c'est une lecture des resultats deja obtenus.
"""

import json
from collections import Counter

from run_evaluation import CORPUS, SORTIE_LOCALE, VALIDATION, chunk_corpus


def main() -> int:
    passages = {c.chunk_id: (c.doc_id, c.section) for c in chunk_corpus(CORPUS)}
    questions = json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
    attendues = {q["id"]: q for q in questions if q["answerable"]}

    resultats = {}
    for ligne in SORTIE_LOCALE.read_text(encoding="utf-8").splitlines():
        if ligne.strip():
            bloc = json.loads(ligne)
            resultats[bloc["id"]] = bloc["resultat"]

    croisement: Counter = Counter()
    motifs_refus: Counter = Counter()
    par_type: Counter = Counter()
    for identifiant, q in attendues.items():
        res = resultats[identifiant]
        donnes = [passages[p] for p in res["passages"] if p in passages]
        present = any(
            doc in q["fiches_attendues"] and section in q["sections_attendues"]
            for doc, section in donnes
        )
        etat = "passage attendu present" if present else "passage attendu absent"
        refuse = bool(res["refus"])
        croisement[("refuse" if refuse else "repond", etat)] += 1
        if refuse:
            motifs_refus[(etat, res["motif"])] += 1
            par_type[(q["type"], etat)] += 1

    print(f"questions avec reponse attendue : {len(attendues)}")
    for (decision, etat), n in sorted(croisement.items()):
        print(f"  {decision:7s} | {etat} : {n}")
    print("motifs des refus :")
    for (etat, motif), n in sorted(motifs_refus.items()):
        print(f"  {etat} | {motif} : {n}")
    print("refus par type :")
    for (type_q, etat), n in sorted(par_type.items()):
        print(f"  {type_q} | {etat} : {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
