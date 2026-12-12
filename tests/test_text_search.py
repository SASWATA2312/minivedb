from minivedb import TextSearch


def test_text_search():
    search = TextSearch()
    search.add("doc1", "Operating systems use paging for memory management.")
    search.add("doc2", "Virtual memory allows programs to use memory efficiently.")
    search.add("doc3", "Computer networks use routers to forward packets.")

    assert search.count() == 3
    assert [(hit["id"], hit["score"]) for hit in search.search("Memory, paging memory")] == [
        ("doc1", 2),
        ("doc2", 1),
    ]
    assert search.delete("doc1") is True
    assert search.delete("doc1") is False
    assert search.search("paging") == []

