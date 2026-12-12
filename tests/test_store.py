import sqlite3
from contextlib import closing

import pytest

from minivedb import HNSW, VectorStore


def test_store_updates_validation_and_search():
    store = VectorStore(3)
    store.add("v1", [1, 0, 0], {"topic": "memory"})
    store.add("v2", [0, 1, 0])
    store.add("v3", [-1, 0, 0])
    store.add("v4", [0, 0, 0])
    with pytest.raises(ValueError, match="already exists"):
        store.add("v1", [0, 0, 0])
    with pytest.raises(ValueError, match="dimensions"):
        store.add("bad", [1, 2])
    with pytest.raises(ValueError, match="finite"):
        store.add("bad", [1, float("nan"), 0])

    results = store.search([1, 0, 0], k=4)
    assert [(hit["id"], hit["score"]) for hit in results] == [
        ("v1", 1), ("v2", 0), ("v4", 0), ("v3", -1)
    ]
    assert store.update("v3", [3, 0, 0], {"topic": "paging"}) is True
    assert store.get_metadata("v3") == {"topic": "paging"}
    assert store.search([1, 0, 0], k=2)[1]["score"] == 1
    assert store.delete("v1") is True
    assert store.get("v1") is None
    assert store.search([1, 0, 0], k=1)[0]["id"] == "v3"
    assert store.cosine_similarity([1e300, 0, 0], [1e-300, 0, 0]) == 1


def test_snapshot_roundtrip_and_clear(tmp_path):
    path = tmp_path / "snapshot.db"
    store = VectorStore(2, path)
    store.add("record", [1, 2], {"source": "sample.pdf", "page": 1})
    store.set_persistence_state(current_page=1, enabled=True)
    assert store.save() == path

    loaded = VectorStore(2, path)
    assert loaded.get("record") == store.get("record")
    assert loaded.search([2, 4])[0]["score"] == pytest.approx(1)
    assert loaded.get_persistence_state("current_page") == 1
    assert loaded.get_persistence_state("enabled") is True
    loaded.clear()
    assert VectorStore(2, path).count() == 0


@pytest.mark.parametrize("reset", [True, False])
def test_invalid_snapshot_does_not_modify_memory(tmp_path, reset):
    path = tmp_path / "bad.db"
    snapshot = VectorStore(2)
    snapshot.add("first", [0, 1])
    snapshot.add("second", [1, 0])
    snapshot.save(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE vector_store SET vector_json = 'invalid' WHERE vector_id = 'second'")

    store = VectorStore(2)
    store.add("original", [1, 1])
    store.set_persistence_state(marker="original")
    with pytest.raises(ValueError, match="invalid JSON|not valid JSON"):
        store.load(path, reset=reset)
    assert [item["id"] for item in store.iter_records()] == ["original"]
    assert store.get_persistence_state("marker") == "original"
    assert store.db_path is None


def test_hnsw_search():
    index = HNSW(3, M=4, ef_construction=20, seed=42)
    assert index.search([1, 0, 0]) == []
    index.add("v1", [1, 0, 0])
    index.add("v2", [0.9, 0.1, 0])
    index.add("v3", [0, 1, 0])
    index.add("v4", [-1, 0, 0])
    index.add("v5", [0.8, 0.2, 0])
    assert index.count() == 5
    assert [hit["id"] for hit in index.search([1, 0, 0], k=3, ef_search=10)] == [
        "v1", "v2", "v5"
    ]

