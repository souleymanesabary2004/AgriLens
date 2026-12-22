"""Le vrai modele de reranking du RAG v2 (P1.7) : un cross-encoder charge sur le processeur.

Modele retenu par l'ADR 0006 : ``antoinelouis/crossencoder-me5-small-mmarcoFR`` (licence MIT),
a une revision precise (le contenu du modele ne peut pas changer sans qu'on le decide). Il est
charge sans code distant (``trust_remote_code=False``), en 32 bits (``float32``), sur le
processeur.

L'objet obtenu se comporte comme la fonction attendue par ``rerank`` :
``scorer(question, passages) -> notes`` (une note par passage, plus grande = plus pertinent).

Les bibliotheques lourdes (torch, transformers) ne sont importees qu'au chargement du modele :
importer ce fichier est instantane et ne les exige pas. Pour verifier le modele sur des phrases
inventees (aucune donnee du projet) : ``python -m agrilens.genai.cross_encoder``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

MODELE = "antoinelouis/crossencoder-me5-small-mmarcoFR"
REVISION = "fe5d6caa07d24d6218e28bc73ee4e1e6e39b0727"
LONGUEUR_MAX = 512  # jetons par couple (question, passage), au-dela le texte est coupe
TAILLE_LOT = 8  # couples traites ensemble (limite la memoire, ne change pas les notes)


class CrossEncoderScorer:
    """Note des passages par rapport a une question avec le cross-encoder retenu."""

    def __init__(
        self,
        modele: str = MODELE,
        revision: str = REVISION,
        longueur_max: int = LONGUEUR_MAX,
        taille_lot: int = TAILLE_LOT,
    ) -> None:
        if taille_lot < 1 or longueur_max < 1:
            raise ValueError("taille_lot et longueur_max doivent etre au moins 1")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.modele = modele
        self.revision = revision
        self.longueur_max = longueur_max
        self.taille_lot = taille_lot
        self._torch = torch
        self._tokeniseur = AutoTokenizer.from_pretrained(
            modele, revision=revision, trust_remote_code=False
        )
        self._modele = AutoModelForSequenceClassification.from_pretrained(
            modele, revision=revision, trust_remote_code=False, dtype=torch.float32
        ).eval()

    def __call__(self, question: str, passages: Sequence[str]) -> list[float]:
        notes: list[float] = []
        for debut in range(0, len(passages), self.taille_lot):
            lot = list(passages[debut : debut + self.taille_lot])
            entree = self._tokeniseur(
                [question] * len(lot),
                lot,
                padding=True,
                truncation=True,
                max_length=self.longueur_max,
                return_tensors="pt",
            )
            with self._torch.inference_mode():
                sortie = self._modele(**entree).logits
            if sortie.shape[-1] != 1:
                raise ValueError(
                    f"le modele rend {sortie.shape[-1]} valeurs par couple, une seule est attendue"
                )
            notes.extend(sortie.view(-1).float().tolist())
        return notes


def _verification() -> None:
    """Controle rapide sur des phrases inventees : nombre de notes, ordre, temps."""
    question = "Comment reconnaitre le mildiou sur les feuilles de tomate ?"
    passages = [
        "Le mildiou de la tomate provoque des taches brunes huileuses sur les feuilles.",
        "Le tracteur doit etre entretenu avant chaque saison pour eviter les pannes.",
        "Des taches sombres apparaissent sur les feuilles et un duvet blanc se forme dessous.",
    ]
    debut = time.perf_counter()
    scorer = CrossEncoderScorer()
    chargement = time.perf_counter() - debut
    debut = time.perf_counter()
    notes = scorer(question, passages)
    duree = time.perf_counter() - debut
    print(f"modele : {scorer.modele}")
    print(f"revision : {scorer.revision}")
    print(f"chargement : {chargement:.1f} s, 3 couples : {duree:.2f} s")
    print(f"notes rendues : {len(notes)} pour {len(passages)} passages")
    for i, note in enumerate(notes, start=1):
        print(f"  passage {i} : {note:.3f}")
    ordre = sorted(range(len(notes)), key=lambda i: -notes[i])
    print(f"passage hors sujet (le 2) en dernier : {ordre[-1] == 1}")


if __name__ == "__main__":
    _verification()
