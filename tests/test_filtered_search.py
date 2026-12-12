from minivedb import VectorStore


def test_filtered_search():
    store = VectorStore(3)
    store.add("v1", [1, 0, 0], {"subject": "OS", "topic": "paging"})
    store.add("v2", [0.9, 0.1, 0], {"subject": "OS", "topic": "memory"})
    store.add("v3", [0.8, 0.2, 0], {"subject": "DBMS", "topic": "indexing"})

    results = store.search([1, 0, 0], filters={"subject": "OS"})
    assert [item["id"] for item in results] == ["v1", "v2"]
    assert store.search([1, 0, 0], filters={"subject": "missing"}) == []

