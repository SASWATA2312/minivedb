"""Projection and retrieval comparison for the sample-PDF dashboard."""

from time import perf_counter

import numpy as np

from minivedb.rag import ALGORITHMS


RECALL_K = 10


def overlap(exact_hits, approximate_hits):
    exact = {hit["id"] for hit in exact_hits}
    approximate = {hit["id"] for hit in approximate_hits}
    return len(exact & approximate) / len(exact) if exact else None


class Playground:
    def __init__(self, rag):
        self.rag = rag
        records = list(rag.store.iter_records())
        vectors = np.array([r["vector"] for r in records])
        self.center = vectors.mean(axis=0)
        centered = vectors - self.center
        _, singular, basis = np.linalg.svd(centered, full_matrices=False)
        dimension = vectors.shape[1]
        tolerance = np.finfo(centered.dtype).eps * max(centered.shape) * singular[0]
        rank = min(3, int(np.count_nonzero(singular > tolerance)))
        axes = basis[:rank].copy()
        # Allow questions to project outside a document's line or plane.
        for _ in range(rank, min(3, dimension)):
            coordinate = int(np.argmin(np.sum(axes ** 2, axis=0)))
            axis = -(axes[:, coordinate] @ axes)
            axis[coordinate] += 1
            axes = np.vstack((axes, axis / np.linalg.norm(axis)))
        self.axes = np.zeros((3, dimension))
        self.axes[:len(axes)] = axes

        self.document = {
            "name": rag.pdf_path.name,
            "dimension": rag.store.dimension,
            "projection_rank": rank,
            "chunks": [
                {"id": r["id"], **r["metadata"], "point": point.tolist()}
                for r, point in zip(records, centered @ self.axes.T, strict=True)
            ],
        }
        # Build the optional indexes before measuring queries.
        _ = rag._text_index, rag._hnsw_index

    def compare(self, question, k):
        vector = self.rag.embedder.encode(question)[0].tolist()
        modes = {}
        for algorithm in ALGORITHMS:
            start = perf_counter()
            hits = self.rag.rank(question, vector, k, algorithm)
            elapsed = (perf_counter() - start) * 1000
            modes[algorithm] = {
                "ms": elapsed,
                "hits": [{"id": hit["id"], "score": hit["score"]} for hit in hits],
            }
        exact = modes["exact"]["hits"]
        approx = modes["hnsw"]["hits"]
        if k != RECALL_K and len(self.document["chunks"]) > min(k, RECALL_K):
            exact_at_10 = self.rag.rank(question, vector, RECALL_K, "exact")
            approx_at_10 = self.rag.rank(question, vector, RECALL_K, "hnsw")
        else:
            exact_at_10 = exact[:RECALL_K]
            approx_at_10 = approx[:RECALL_K]
        return {
            "point": ((vector - self.center) @ self.axes.T).tolist(),
            "algorithms": modes,
            "recall": overlap(exact, approx),
            "recall_at_10": overlap(exact_at_10, approx_at_10),
            "recall_reference_count": len(exact_at_10),
        }
