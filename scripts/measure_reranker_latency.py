"""Mesure du temps de reponse du reranker retenu, sur le processeur de la machine (P1.7).

CHOIX ET REGLE, ECRITS AVANT LA MESURE (22 decembre 2026)

Le reranker est une brique obligatoire du projet : il reordonne les 20 candidats de la fusion
avant la coupe a 5 passages. Modele retenu : Alibaba-NLP/gte-multilingual-reranker-base
(306 millions de parametres, licence Apache 2.0, plus de 70 langues, meme famille que le
modele d'embedding gte-multilingual-base). Ce choix repose sur des criteres verifiables
(taille, licence, absence de code distant, langues, coherence), et non sur une comparaison
des modeles entre eux : aucune comparaison de qualite n'a ete faite.

Ce script ne mesure que le temps de reponse du modele retenu :
- charge le modele SANS trust_remote_code (verification du critere) ;
- verifie par la liste des fichiers du depot que les poids sont au format safetensors ;
- note l'identifiant de revision du modele charge, a figer ensuite dans le projet ;
- fait passer 20 paires (question, passage) dans le modele, en un seul lot, pour 5 questions
  de validation et 3 repetitions chacune, apres un passage d'echauffement non chronometre ;
- les 20 passages sont pris a intervalle regulier dans le corpus (un sur quatre), donc leur
  longueur est representative du corpus. Les questions sont lues dans la validation, jamais
  affichees : seuls des nombres sont affiches.

REGLE : si la mediane des 15 mesures depasse 2,0 secondes pour 20 paires, le modele de repli
plus leger, antoinelouis/crossencoder-me5-small-mmarcoFR (licence MIT), est retenu a sa
place, et ce script est relance avec lui (python scripts/measure_reranker_latency.py
antoinelouis/crossencoder-me5-small-mmarcoFR). Sinon, gte-multilingual-reranker-base est conserve.
Aucune autre condition de decision. Cette mesure ne dit rien de la qualite du reranking, qui
sera mesuree plus tard sur le rang de la bonne fiche, avec sa propre regle ecrite d'avance.

Usage : python scripts/measure_reranker_latency.py [identifiant du modele]
Code de sortie : 0 si la mediane est dans le seuil ou si le modele mesure est le repli (aucune
regle ne prevoit de suite apres lui), 1 si le seuil est depasse par le modele principal, ou en
cas d'echec de chargement.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from agrilens.genai.chunking import chunk_corpus  # noqa: E402

CORPUS = RACINE / "07_rag_genai" / "corpus"
VALIDATION = RACINE / "07_rag_genai" / "eval" / "validation_v2.json"
EVAL = RACINE / "07_rag_genai" / "eval"
MODELE = "Alibaba-NLP/gte-multilingual-reranker-base"
REPLI = "antoinelouis/crossencoder-me5-small-mmarcoFR"
SEUIL_S = 2.0
NOMBRE_PAIRES = 20
NOMBRE_QUESTIONS = 5
REPETITIONS = 3
LONGUEUR_MAX = 512


def charger_modele(identifiant: str) -> tuple[object, object, dict]:
    """Charge le modele sans code distant. Renvoie le tokeniseur, le modele et des infos."""
    from huggingface_hub import list_repo_files
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    infos: dict = {"modele": identifiant, "trust_remote_code": False}
    try:
        fichiers = list_repo_files(identifiant)
        infos["poids_safetensors"] = any(f.endswith(".safetensors") for f in fichiers)
        infos["poids_pickle"] = any(f.endswith((".bin", ".pt", ".pth", ".pkl")) for f in fichiers)
    except OSError as erreur:
        infos["poids_safetensors"] = None
        infos["poids_pickle"] = None
        infos["liste_fichiers_erreur"] = type(erreur).__name__
    debut = time.perf_counter()
    tokeniseur = AutoTokenizer.from_pretrained(identifiant, trust_remote_code=False)
    modele = AutoModelForSequenceClassification.from_pretrained(
        identifiant, trust_remote_code=False
    ).eval()
    infos["chargement_s"] = time.perf_counter() - debut
    try:
        from huggingface_hub import model_info

        infos["revision"] = model_info(identifiant).sha
    except OSError:
        infos["revision"] = getattr(modele.config, "_commit_hash", None)
    return tokeniseur, modele, infos


def noter(tokeniseur: object, modele: object, paires: list[tuple[str, str]]) -> dict:
    """Note les paires en un seul lot. Renvoie les scores, les longueurs et le temps en s."""
    import torch

    questions = [p[0] for p in paires]
    passages = [p[1] for p in paires]
    debut = time.perf_counter()
    entree = tokeniseur(
        questions,
        passages,
        padding=True,
        truncation=True,
        max_length=LONGUEUR_MAX,
        return_tensors="pt",
    )
    with torch.inference_mode():
        scores = modele(**entree).logits.view(-1).float().tolist()
    duree = time.perf_counter() - debut
    longueurs = entree["attention_mask"].sum(dim=1).tolist()
    return {"scores": scores, "longueurs": longueurs, "duree_s": duree}


def choisir_passages(textes: list[str]) -> list[str]:
    """Un passage sur quatre, 20 au plus : longueur representative du corpus."""
    return textes[::4][:NOMBRE_PAIRES]


def resume_temps(durees: list[float]) -> dict:
    return {
        "mediane_s": statistics.median(durees),
        "moyenne_s": statistics.mean(durees),
        "min_s": min(durees),
        "max_s": max(durees),
        "n_mesures": len(durees),
    }


def main() -> int:
    modele_id = sys.argv[1] if len(sys.argv) > 1 else MODELE
    sortie = EVAL / f"reranker_latency_p1_7_{modele_id.split('/')[-1]}.json"
    chunks = chunk_corpus(CORPUS)
    passages = choisir_passages([c.texte for c in chunks])
    questions = [
        q["question"]
        for q in json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"]
        if q["answerable"]
    ][:NOMBRE_QUESTIONS]
    print(f"{len(chunks)} passages, {len(passages)} retenus, {len(questions)} questions")

    try:
        tokeniseur, modele, infos = charger_modele(modele_id)
    except (OSError, ValueError, ImportError, KeyError) as erreur:
        print(f"\nECHEC du chargement sans code distant : {type(erreur).__name__}")
        print("    le critere 'sans trust_remote_code' n'est pas rempli, on ne continue pas")
        return 1

    import torch

    infos["threads_torch"] = torch.get_num_threads()
    print("\n[1] Chargement et criteres")
    print(f"    modele : {infos['modele']}")
    print(f"    chargement sans code distant : OK, en {infos['chargement_s']:.1f} s")
    print(f"    poids safetensors : {infos['poids_safetensors']}")
    print(f"    poids pickle presents : {infos['poids_pickle']}")
    print(f"    revision chargee : {infos['revision']}")
    print(f"    fils de calcul utilises : {infos['threads_torch']}")

    print("\n[1 bis] Sonde de temps (pour voir si le calcul avance)")
    for nombre in (1, 5, len(passages)):
        sonde = noter(tokeniseur, modele, [(questions[0], p) for p in passages[:nombre]])
        print(f"    {nombre:>2} paire(s) : {sonde['duree_s']:.2f} s", flush=True)
    durees: list[float] = []
    longueurs: list[int] = []
    scores_ok = True
    for question in questions:
        paires = [(question, p) for p in passages]
        for _ in range(REPETITIONS):
            mesure = noter(tokeniseur, modele, paires)
            durees.append(mesure["duree_s"])
            print(f"    mesure {len(durees):>2}/15 : {mesure['duree_s']:.2f} s", flush=True)
            longueurs.extend(mesure["longueurs"])
            scores_ok = scores_ok and all(abs(s) < 1e6 and s == s for s in mesure["scores"])

    temps = resume_temps(durees)
    print(f"\n[2] Temps pour {len(passages)} paires en un lot ({temps['n_mesures']} mesures)")
    print(
        f"    mediane {temps['mediane_s']:.2f} s | moyenne {temps['moyenne_s']:.2f} s"
        f" | min {temps['min_s']:.2f} s | max {temps['max_s']:.2f} s"
    )
    print(
        f"    longueur des paires : moyenne {statistics.mean(longueurs):.0f} jetons,"
        f" maximum {max(longueurs)} (limite {LONGUEUR_MAX})"
    )
    print(f"    scores valides (nombres finis) : {scores_ok}")

    dans_le_seuil = temps["mediane_s"] <= SEUIL_S
    est_repli = modele_id == REPLI
    print(f"\n[3] REGLE : mediane {temps['mediane_s']:.2f} s contre seuil {SEUIL_S} s")
    if dans_le_seuil:
        print(f"    VERDICT : {modele_id} est conserve")
    elif est_repli:
        print("    VERDICT : modele de repli, dernier recours de la regle : retenu par la regle.")
        print("    L'ecart au seuil est releve, a documenter (ADR) : il ne change pas le choix.")
    else:
        print(f"    VERDICT : seuil depasse, repli sur {REPLI} (relancer ce script avec lui)")

    sortie.write_text(
        json.dumps(
            {
                "infos": infos,
                "reglage": {
                    "paires": len(passages),
                    "questions": len(questions),
                    "repetitions": REPETITIONS,
                    "longueur_max": LONGUEUR_MAX,
                    "seuil_s": SEUIL_S,
                },
                "temps": temps,
                "longueur_moyenne_jetons": statistics.mean(longueurs),
                "longueur_max_jetons": max(longueurs),
                "scores_valides": scores_ok,
                "dans_le_seuil": dans_le_seuil,
                "modele_de_repli": est_repli,
                "repli": REPLI,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultat ecrit dans {sortie.relative_to(RACINE)}")
    return 0 if (dans_le_seuil or est_repli) else 1


if __name__ == "__main__":
    sys.exit(main())
