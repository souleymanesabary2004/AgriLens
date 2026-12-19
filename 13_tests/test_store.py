"""Tests du module store (P1.4), avec de faux vecteurs : aucun modele n'est telecharge.

Ces tests ont besoin de langchain-chroma, installe en local mais pas dans la CI :
ils sont ignores la ou le paquet est absent.
"""

from typing import ClassVar

import pytest

from agrilens.genai import store
from agrilens.genai.chunking import Chunk
from agrilens.genai.embeddings import MODELS

pytest.importorskip("langchain_chroma")
Embeddings = pytest.importorskip("langchain_core.embeddings").Embeddings


class FauxEmbeddings(Embeddings):
    """Vecteurs fixes de dimension 2, deja normalises : a=(1,0), b=(0.8,0.6), c=(0,1)."""

    TABLE: ClassVar[dict[str, list[float]]] = {
        "a": [1.0, 0.0],
        "b": [0.8, 0.6],
        "c": [0.0, 1.0],
        "question": [1.0, 0.0],
    }

    def embed_documents(self, texts):
        return [self.TABLE[t] for t in texts]

    def embed_query(self, text):
        return self.TABLE[text]


def faux_chunk(texte: str, doc_id: str, section: str = "Symptomes") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::{section.lower()}::1",
        doc_id=doc_id,
        titre=f"Fiche {doc_id}",
        section=section,
        part=1,
        n_parts=1,
        contenu=texte,
        texte=texte,
        label=f"label_{doc_id}",
        classe_modele="classe",
        culture="tomate",
        sources=("Source un", "Source deux"),
    )


@pytest.fixture
def chunks():
    return [faux_chunk("a", "d1"), faux_chunk("b", "d2"), faux_chunk("c", "d3")]


@pytest.fixture
def base(tmp_path):
    return store.open_store(FauxEmbeddings(), tmp_path / "index")


def test_metadonnees_sans_tuple(chunks):
    meta = store.chunk_metadata(chunks[0])
    assert meta["sources"] == "Source un ; Source deux"
    assert all(isinstance(v, (str, int)) for v in meta.values())


def test_distance_cosinus(base, chunks):
    store.index_chunks(base, chunks)
    hits = store.search(base, "question", k=3)
    assert [h.doc_id for h in hits] == ["d1", "d2", "d3"]
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)
    assert hits[1].distance == pytest.approx(0.2, abs=1e-6)  # 1 - 0.8
    assert hits[2].distance == pytest.approx(1.0, abs=1e-6)  # perpendiculaires


def test_indexer_deux_fois_ne_cree_pas_de_doublons(base, chunks):
    assert store.index_chunks(base, chunks) == 3
    assert store.index_chunks(base, chunks) == 3


def test_filtre_par_fiche(base, chunks):
    store.index_chunks(base, chunks)
    hits = store.search(base, "question", k=3, doc_id="d2")
    assert [h.doc_id for h in hits] == ["d2"]


def test_la_base_survit_a_la_fermeture(tmp_path, chunks):
    dossier = tmp_path / "index"
    store.index_chunks(store.open_store(FauxEmbeddings(), dossier), chunks)
    rouverte = store.open_store(FauxEmbeddings(), dossier)
    assert store.count_chunks(rouverte) == 3
    assert store.search(rouverte, "question", k=1)[0].doc_id == "d1"


def test_mauvaise_dimension_refusee(base, chunks):
    store.index_chunks(base, chunks)
    with pytest.raises(Exception, match="dimension"):
        base._collection.add(ids=["x"], embeddings=[[1.0, 0.0, 0.0]], documents=["x"])


def test_reglages_huggingface_alignes_sur_p1_3():
    torch = pytest.importorskip("torch")
    spec = MODELS["gte-base"]
    reglages = store.huggingface_kwargs(spec)
    assert reglages["model_name"] == spec.repo
    assert reglages["model_kwargs"]["revision"] == spec.revision
    assert reglages["model_kwargs"]["device"] == "cpu"
    assert reglages["model_kwargs"]["trust_remote_code"] is False
    assert reglages["model_kwargs"]["model_kwargs"]["dtype"] == torch.float32
    assert reglages["encode_kwargs"]["normalize_embeddings"] is True


def test_modele_avec_prefixe_refuse():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="prefixes"):
        store.huggingface_kwargs(MODELS["arctic-l-v2"])
