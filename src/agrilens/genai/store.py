"""Base vectorielle du RAG v2 (P1.4) : ChromaDB pilotee par LangChain.

Ce fichier est la seule porte d'entree vers la base vectorielle. Il fixe les
decisions (ADR 0003 et 0004) pour que aucun reglage par defaut du framework ne
les remplace :

- le modele d'embeddings est celui de l'ADR 0003 (gte-base), a sa revision
  epinglee, sur CPU, en float32, vecteurs normalises ;
- la distance est le cosinus (le defaut de Chroma serait L2) ;
- les vecteurs sont toujours calcules par NOTRE modele : sans modele fourni,
  Chroma utiliserait le sien en silence ;
- la telemetrie anonyme de Chroma est desactivee.

Les imports lourds (torch, langchain, chromadb) sont faits dans les fonctions :
la CI, qui n'installe pas ces paquets, peut donc importer ce fichier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_chroma import Chroma
    from langchain_core.embeddings import Embeddings

    from agrilens.genai.chunking import Chunk
    from agrilens.genai.embeddings import ModelSpec

COLLECTION_NAME = "agrilens_corpus"
SEPARATEUR_SOURCES = " ; "
TAILLE_LOT = 16


@dataclass(frozen=True)
class Hit:
    """Un passage retrouve par la recherche."""

    chunk_id: str
    doc_id: str
    section: str
    distance: float
    texte: str


def huggingface_kwargs(spec: ModelSpec) -> dict[str, Any]:
    """Reglages de HuggingFaceEmbeddings equivalents a ``embeddings.load_model``.

    Tout ce qui est dans ``model_kwargs`` est transmis tel quel au constructeur
    de SentenceTransformer. Les prefixes ne sont pas pris en charge ici : seul
    gte-base (sans prefixe) est utilise par le RAG.
    """
    if spec.query_prefix or spec.doc_prefix:
        raise ValueError(f"{spec.name} utilise des prefixes : non pris en charge dans store.py")
    import torch

    return {
        "model_name": spec.repo,
        "model_kwargs": {
            "device": "cpu",
            "revision": spec.revision,
            "trust_remote_code": spec.trust_remote_code,
            "model_kwargs": {"dtype": torch.float32},
        },
        "encode_kwargs": {"normalize_embeddings": True, "batch_size": TAILLE_LOT},
    }


def build_embeddings(spec: ModelSpec) -> Embeddings:
    """Charge le modele d'embeddings via LangChain avec nos reglages."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(**huggingface_kwargs(spec))


def chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Metadonnees d'un chunk. Chroma n'accepte que du texte et des nombres.

    Les sources (un tuple) sont donc jointes en un seul texte.
    """
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "titre": chunk.titre,
        "section": chunk.section,
        "part": chunk.part,
        "n_parts": chunk.n_parts,
        "label": chunk.label,
        "classe_modele": chunk.classe_modele,
        "culture": chunk.culture,
        "sources": SEPARATEUR_SOURCES.join(chunk.sources),
    }


def open_store(
    embeddings: Embeddings,
    persist_directory: Path | str,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Ouvre (ou cree) la collection sur disque, en distance cosinus, sans telemetrie."""
    from chromadb.config import Settings
    from langchain_chroma import Chroma

    dossier = str(persist_directory)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=dossier,
        collection_configuration={"hnsw": {"space": "cosine"}},
        client_settings=Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory=dossier,
        ),
    )


def index_chunks(store: Chroma, chunks: list[Chunk]) -> int:
    """Indexe les chunks (texte, metadonnees, identifiant stable) et rend le total.

    ``add_texts`` fait un « upsert » : indexer deux fois les memes chunks
    ne cree pas de doublons.
    """
    store.add_texts(
        texts=[c.texte for c in chunks],
        metadatas=[chunk_metadata(c) for c in chunks],
        ids=[c.chunk_id for c in chunks],
    )
    return count_chunks(store)


def count_chunks(store: Chroma) -> int:
    """Nombre de passages stockes dans la collection."""
    return len(store.get(include=[])["ids"])


def search(
    store: Chroma,
    question: str,
    k: int = 5,
    doc_id: str | None = None,
) -> list[Hit]:
    """Les k passages les plus proches de la question, du plus proche au plus eloigne.

    ``distance`` est la distance cosinus : 0 = identique, plus petit = plus proche.
    Avec ``doc_id``, la recherche se limite a une fiche.
    """
    filtre = {"doc_id": doc_id} if doc_id else None
    resultats = store.similarity_search_with_score(question, k=k, filter=filtre)
    return [
        Hit(
            chunk_id=str(doc.metadata["chunk_id"]),
            doc_id=str(doc.metadata["doc_id"]),
            section=str(doc.metadata["section"]),
            distance=float(distance),
            texte=doc.page_content,
        )
        for doc, distance in resultats
    ]
