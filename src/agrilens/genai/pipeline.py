"""Assemblage du pipeline RAG v2 (P1.10a) : la question traverse des maillons LangChain.

Chaque etape deja mesuree (recherche hybride, reclassement, seuil, generation, controle)
reste NOTRE fonction. LangChain ne fait que les enchainer : chaque etape est un maillon
(``RunnableLambda``), relie au suivant par ``|``. Les outils (recherches, modele de
reclassement, modele de langage) sont fournis de l'exterieur : ce fichier se teste avec de
faux outils, sans modele ni reseau.

Un maillon recoit un dictionnaire d'etat et le rend enrichi. Des qu'une etape decide un
refus (cle ``motif``), les etapes suivantes sont sautees et la phrase de refus est rendue.
Un refus par le seuil se decide AVANT l'appel au modele : le modele n'est alors pas appele.

Aucune valeur de seuil n'est fixee ici : ``min_score`` (notes du reclasseur) et
``seuil_soutien`` (soutien lexical) sont des parametres obligatoires, a mesurer.

Interrupteur du reclassement (P1.10b, ADR 0006) : ``use_reranker`` est vrai par defaut.
Eteint, l'etape de reclassement est sautee : les passages retenus sont les premiers de la
fusion hybride, dans le meme ordre qu'en P1.6. Le seuil de pertinence se lit sur les notes
du reclasseur : eteint, il n'y a plus de notes, donc PAS de seuil avant le modele
(``seuil_applique`` est faux dans la reponse). Un seuil sur les notes de la fusion serait une
deuxieme valeur a mesurer : il n'est ajoute que si la mesure de P1.10d le justifie.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from langchain_core.runnables import Runnable, RunnableLambda

from agrilens.genai.citations import soutien_lexical, verifier_citations
from agrilens.genai.hybrid import PROFONDEUR, Recherche, hybrid_search
from agrilens.genai.prompt import PROMPT_VERSION, REFUSAL, SYSTEM, build_user_prompt
from agrilens.genai.rerank import Scorer, rerank

K_CANDIDATS = PROFONDEUR  # candidats donnes au reclasseur (reglage de P1.7)
K_FINAL = 5  # passages gardes apres le reclassement (reglage de P1.7)

MOTIF_OK = "ok"
MOTIF_AUCUN_PASSAGE = "aucun_passage"
MOTIF_SEUIL = "seuil"
MOTIF_SOUTIEN = "soutien_insuffisant"


class Generateur(Protocol):
    """Tout objet avec ``generate(system, user)`` : l'adaptateur de P1.8 ou un faux."""

    def generate(self, system: str, user: str) -> dict[str, Any]: ...


def _maillon(
    nom: str,
    fonction: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    saute_si_refus: bool = True,
) -> Runnable:
    """Enveloppe une etape : saute si un refus est decide, note sa duree, fusionne l'etat."""

    def executer(etat: dict[str, Any]) -> dict[str, Any]:
        if saute_si_refus and etat.get("motif"):
            return etat
        debut = time.perf_counter()
        ajouts = fonction(etat)
        durees = {**etat.get("durees_s", {}), nom: time.perf_counter() - debut}
        return {**etat, **ajouts, "durees_s": durees}

    return RunnableLambda(executer, name=nom)


def build_chain(
    *,
    rechercher_vecteurs: Recherche,
    rechercher_mots: Recherche,
    textes: Mapping[str, str],
    scorer: Scorer | None,
    llm: Generateur,
    min_score: float,
    seuil_soutien: float,
    k_candidats: int = K_CANDIDATS,
    k_final: int = K_FINAL,
    use_reranker: bool = True,
) -> Runnable:
    """Construit la chaine : recherche, reclassement, seuil, generation, controle, decision.

    ``scorer`` n'est obligatoire que si ``use_reranker`` est vrai. Eteint, le reclassement
    et le seuil sont retires de la chaine (voir l'en-tete du fichier).
    """
    if use_reranker and scorer is None:
        raise ValueError("scorer est obligatoire quand use_reranker est vrai")
    if not math.isfinite(min_score):
        raise ValueError("min_score doit etre un nombre fini")
    if not 0.0 <= seuil_soutien <= 1.0:
        raise ValueError("seuil_soutien doit etre compris entre 0 et 1")
    if k_final < 1 or k_candidats < k_final:
        raise ValueError("il faut 1 <= k_final <= k_candidats")

    def recherche(etat: dict[str, Any]) -> dict[str, Any]:
        touches = hybrid_search(
            etat["question"], rechercher_vecteurs, rechercher_mots, k=k_candidats
        )
        candidats = [t.chunk_id for t in touches]
        return {
            "candidats": candidats,
            "retenus": candidats[:k_final],
            "motif": None if candidats else MOTIF_AUCUN_PASSAGE,
        }

    def reclassement(etat: dict[str, Any]) -> dict[str, Any]:
        assert scorer is not None  # garanti par la verification a la construction
        gardes = rerank(etat["question"], etat["candidats"], textes, scorer, k=k_final)
        return {"retenus": [g.chunk_id for g in gardes], "score_max": gardes[0].score}

    def seuil(etat: dict[str, Any]) -> dict[str, Any]:
        refus = etat["score_max"] < min_score
        return {"motif": MOTIF_SEUIL if refus else None, "seuil_applique": True}

    def generation(etat: dict[str, Any]) -> dict[str, Any]:
        passages = [(i, textes[i]) for i in etat["retenus"]]
        sortie = llm.generate(SYSTEM, build_user_prompt(etat["question"], passages))
        meta = {cle: valeur for cle, valeur in sortie.items() if cle != "text"}
        return {"texte": sortie["text"], "llm": meta}

    def controle(etat: dict[str, Any]) -> dict[str, Any]:
        verdict = verifier_citations(etat["texte"], etat["retenus"])
        if verdict["motif"] != MOTIF_OK:
            return {"motif": verdict["motif"], "citations": verdict["valides"]}
        cites = {i: textes[i] for i in etat["retenus"]}
        soutien = soutien_lexical(etat["texte"], cites, seuil_soutien)
        motif = MOTIF_OK if soutien["ok"] else MOTIF_SOUTIEN
        return {"motif": motif, "citations": verdict["valides"], "soutien": soutien}

    def decision(etat: dict[str, Any]) -> dict[str, Any]:
        accepte = etat.get("motif") == MOTIF_OK
        return {
            "reponse": etat["texte"] if accepte else REFUSAL,
            "refus": not accepte,
            "motif": etat.get("motif"),
            "passages": etat.get("retenus", []),
            "citations": etat.get("citations", []),
            "score_max": etat.get("score_max"),
            "reranker": use_reranker,
            "seuil_applique": etat.get("seuil_applique", False),
            "soutien": etat.get("soutien"),
            "llm": etat.get("llm"),
            "durees_s": etat.get("durees_s", {}),
            "prompt_version": PROMPT_VERSION,
        }

    maillons = [_maillon("recherche", recherche)]
    if use_reranker:
        maillons += [_maillon("reclassement", reclassement), _maillon("seuil", seuil)]
    maillons += [
        _maillon("generation", generation),
        _maillon("controle", controle),
        RunnableLambda(decision, name="decision"),
    ]
    chaine = maillons[0]
    for maillon in maillons[1:]:
        chaine = chaine | maillon
    return chaine


def answer(question: str, chain: Runnable) -> dict[str, Any]:
    """Pose une question a la chaine. Rend un dictionnaire : reponse, refus, motif, etc.

    Une erreur de l'adaptateur du modele (LlmError) n'est pas cachee : elle remonte.
    """
    if not question or not question.strip():
        raise ValueError("la question est vide")
    return chain.invoke({"question": question})
