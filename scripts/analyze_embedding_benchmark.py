"""P1.3 - analyse des resultats du benchmark d'embeddings (ADR 0002).

Lit les fichiers JSON ecrits par run_embedding_benchmark.py et calcule :
- la stabilite entre les deux essais (reussites, 5 passages de chaque question, vitesse) ;
- les finalistes, avec le test des signes (etape 3 de la regle de l'ADR 0002) ;
- le test des signes sur la section (diagnostic, non decisif dans la regle) ;
- les latences et temps d'indexation des deux essais.

Ecrit aussi le texte dans RESULTATS.md, a cote des fichiers de resultats.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agrilens.genai.benchmark import paired_comparison, select_finalists  # noqa: E402

SORTIE = ROOT / "07_rag_genai" / "eval" / "embedding_benchmark"
TOLERANCE_LATENCE = 0.15  # deux latences a moins de 15 % sont dites egales (ADR 0002)
LIGNES: list[str] = []


def ecrire(texte: str = "") -> None:
    print(texte)
    LIGNES.append(texte)


def charger(label: str) -> dict[str, dict]:
    runs = {}
    for chemin in sorted(SORTIE.glob(f"*_{label}.json")):
        data = json.loads(chemin.read_text(encoding="utf-8"))
        runs[data["meta"]["modele"]] = data
    return runs


def par_question(data: dict) -> dict[str, dict]:
    return {ligne["id"]: ligne for ligne in data["per_question"]}


def vecteur(data: dict, cle: str) -> list[bool]:
    lignes = par_question(data)
    return [bool(lignes[identifiant][cle]) for identifiant in sorted(lignes)]


def pct(a: float, b: float) -> str:
    return f"{(b - a) / a:+.0%}"


def stabilite(run1: dict[str, dict], run2: dict[str, dict]) -> None:
    ecrire("1. STABILITE entre les deux essais")
    ecrire(f"{'modele':<19}{'reussites':>10}{'top5 ident.':>13}{'latence ms (r1 -> r2)':>26}")
    for nom in sorted(run1):
        if nom not in run2:
            ecrire(f"{nom:<19}  essai 2 absent")
            continue
        a, b = par_question(run1[nom]), par_question(run2[nom])
        memes_reussites = all(
            a[i]["hit_fiche"] == b[i]["hit_fiche"] and a[i]["hit_section"] == b[i]["hit_section"]
            for i in a
        )
        memes_top5 = sum(a[i]["top5"] == b[i]["top5"] for i in a)
        s1, s2 = run1[nom]["summary"], run2[nom]["summary"]
        lat = f"{s1['latence_mediane_ms']:.0f} -> {s2['latence_mediane_ms']:.0f}"
        variation = pct(s1["latence_mediane_ms"], s2["latence_mediane_ms"])
        ecrire(
            f"{nom:<19}{'identiques' if memes_reussites else 'DIFFERENTES':>10}"
            f"{f'{memes_top5}/{len(a)}':>13}{lat:>20} ({variation})"
        )
    ecrire()


def finalistes(runs: dict[str, dict], titre: str) -> dict:
    ecrire(f"2. FINALISTES (etape 3 de l'ADR 0002) - {titre}")
    hits = {nom: vecteur(data, "hit_fiche") for nom, data in sorted(runs.items())}
    resultat = select_finalists(hits)
    n = len(next(iter(hits.values())))
    ecrire(f"Meilleur : {resultat['meilleur']} ({sum(hits[resultat['meilleur']])}/{n})")
    ecrire(f"{'modele':<19}{'reussites':>10}{'seul meilleur':>15}{'seul modele':>13}{'p':>8}")
    for nom, d in resultat["details"].items():
        ecrire(
            f"{nom:<19}{d['reussites']:>10}{d['seul_meilleur']:>15}{d['seul_modele']:>13}"
            f"{d['p']:>8.3f}"
        )
    ecrire(f"Finalistes : {', '.join(resultat['finalistes'])}")
    ecrire()
    return resultat


def section(runs: dict[str, dict]) -> None:
    ecrire("3. DIAGNOSTIC : test des signes sur la SECTION (non decisif dans la regle)")
    hits = {nom: vecteur(data, "hit_section") for nom, data in sorted(runs.items())}
    meilleur = max(hits, key=lambda nom: sum(hits[nom]))
    ecrire(f"Reference : {meilleur} ({sum(hits[meilleur])}/{len(hits[meilleur])})")
    ecrire(f"{'modele':<19}{'reussites':>10}{'seul ref.':>11}{'seul modele':>13}{'p':>8}")
    for nom, h in hits.items():
        if nom == meilleur:
            continue
        c = paired_comparison(hits[meilleur], h)
        ecrire(f"{nom:<19}{sum(h):>10}{c['seul_a']:>11}{c['seul_b']:>13}{c['p']:>8.3f}")
    ecrire()


def vitesse(run1: dict[str, dict], run2: dict[str, dict]) -> None:
    ecrire("4. VITESSE (mediane sur 51 questions, deux essais)")
    lignes = []
    for nom in run1:
        if nom in run2:
            l1, l2 = (
                run1[nom]["summary"]["latence_mediane_ms"],
                run2[nom]["summary"]["latence_mediane_ms"],
            )
            lignes.append((nom, l1, l2, min(l1, l2)))
    lignes.sort(key=lambda x: x[3])
    ecrire(f"{'modele':<19}{'essai 1':>9}{'essai 2':>9}{'le plus bas':>13}{'x le + rapide':>15}")
    base = lignes[0][3]
    for nom, l1, l2, bas in lignes:
        ecrire(f"{nom:<19}{l1:>9.0f}{l2:>9.0f}{bas:>13.0f}{bas / base:>15.1f}")
    ecrire(
        f"(tolerance de l'ADR : {TOLERANCE_LATENCE:.0%} ; variation observee entre essais cidessus)"
    )
    ecrire()


def main() -> None:
    run1, run2 = charger("run1"), charger("run2")
    if not run1:
        sys.exit(f"Aucun fichier *_run1.json dans {SORTIE}")
    ecrire(f"Modeles essai 1 : {len(run1)} | essai 2 : {len(run2)}")
    ecrire()
    stabilite(run1, run2)
    finalistes(run1, "essai 1")
    if run2:
        finalistes(run2, "essai 2")
    section(run1)
    if run2:
        vitesse(run1, run2)
    chemin = SORTIE / "RESULTATS.md"
    chemin.write_text("```text\n" + "\n".join(LIGNES) + "\n```\n", encoding="utf-8")
    print(f"Ecrit : {chemin}")


if __name__ == "__main__":
    main()
