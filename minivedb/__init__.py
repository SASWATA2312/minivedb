"""MiniVecDB package."""

from minivedb.hnsw import HNSW
from minivedb.hybrid_search import HybridSearch
from minivedb.metadata_filter import MetadataFilter
from minivedb.text_search import TextSearch
from minivedb.vector_store import VectorStore


__all__ = [
    "VectorStore",
    "HNSW",
    "TextSearch",
    "MetadataFilter",
    "HybridSearch",
    "EmbeddingModel",
    "MiniVecDBRAG",
]


def __getattr__(name):
    if name == "EmbeddingModel":
        from minivedb.embeddings import EmbeddingModel

        return EmbeddingModel
    if name == "MiniVecDBRAG":
        from minivedb.rag import MiniVecDBRAG

        return MiniVecDBRAG
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
