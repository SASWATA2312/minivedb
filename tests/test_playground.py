from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minivedb.playground import Playground
from minivedb.vector_store import VectorStore


def explorer(vectors):
    store = VectorStore(dimension=3)
    for index, vector in enumerate(vectors):
        store.add(str(index), vector)

    def rank(_question, _vector, k, algorithm):
        ids = list(range(len(vectors)))
        if algorithm == "hnsw" and len(ids) == 12:
            ids.insert(1, ids.pop())
        return [{"id": str(index), "score": 1.0} for index in ids[:k]]

    questions = {"up": [0, 1, 0], "depth": [0, 0, 1]}
    rag = SimpleNamespace(
        store=store, pdf_path=Path("test.pdf"), _text_index=None, _hnsw_index=None,
        embedder=SimpleNamespace(encode=lambda question: np.array([questions[question]])), rank=rank,
    )
    return Playground(rag)


@pytest.mark.parametrize("vectors", [[[1, 0, 0]], [[1, 0, 0], [-1, 0, 0]]])
def test_questions_can_leave_sparse_passage_cloud(vectors):
    view = explorer(vectors)
    passages = np.array([chunk["point"] for chunk in view.document["chunks"]])
    up = view.compare("up", 1)
    depth = view.compare("depth", 1)
    assert view.document["projection_rank"] == len(vectors) - 1
    assert passages.shape == (len(vectors), 3)
    assert not np.allclose(up["point"], depth["point"])
    assert abs(up["point"][1]) > 0
    assert abs(depth["point"][2]) > 0
    assert up["recall_reference_count"] == len(vectors)


def test_recall_at_10_uses_ten_neighbors_even_with_four_visible_matches():
    view = explorer([[1, i / 12, 0] for i in range(12)])
    result = view.compare("depth", 4)
    assert len(result["algorithms"]["hnsw"]["hits"]) == 4
    assert result["recall"] == 0.75
    assert result["recall_reference_count"] == 10
    assert result["recall_at_10"] == 0.9
