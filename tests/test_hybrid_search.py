from minivedb.vector_store import VectorStore
from minivedb.text_search import TextSearch
from minivedb.hybrid_search import HybridSearch


def test_hybrid_search():
    # Create the two search systems.
    vector_store = VectorStore(dimension=3)
    text_search = TextSearch()

    # Add the same documents to both systems.
    documents = [
        (
            "doc1",
            [1.0, 0.0, 0.0],
            "Operating systems use paging for memory management.",
        ),
        (
            "doc2",
            [0.9, 0.1, 0.0],
            "Virtual memory allows programs to use memory efficiently.",
        ),
        (
            "doc3",
            [0.0, 1.0, 0.0],
            "Computer networks use routers to forward packets.",
        ),
    ]

    for document_id, vector, text in documents:
        vector_store.add(
            document_id,
            vector,
            metadata={"source": document_id},
        )
        text_search.add(document_id, text)

    # Connect both search systems.
    hybrid = HybridSearch(vector_store, text_search)

    # Search using keywords and a query embedding.
    results = hybrid.search(
        query_text="memory paging",
        query_vector=[1.0, 0.0, 0.0],
        k=3,
        vector_weight=0.5,
    )

    assert len(results) == 3
    assert results[0]["id"] == "doc1"
    assert results[0]["keyword_score"] is not None
    assert results[0]["vector_score"] is not None

    assert results[0]["score"] == 1 / 61

    keyword_only = hybrid.search("paging", None, k=3, vector_weight=0)
    assert [result["id"] for result in keyword_only] == ["doc1"]
    vector_only = hybrid.search("paging", [1, 0, 0], k=3, vector_weight=1)
    assert [result["id"] for result in vector_only] == ["doc1", "doc2", "doc3"]
