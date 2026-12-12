from pathlib import Path

import pytest


@pytest.fixture
def rag(embedder, monkeypatch):
    pytest.importorskip("pypdf")
    from minivedb import rag as rag_module

    monkeypatch.setattr(rag_module, "EmbeddingModel", lambda: embedder)
    return rag_module.MiniVecDBRAG(llm_path=Path("missing.gguf"))


def test_rag_retrieves_pdf_without_llm(rag):
    results = rag.retrieve("What is overfitting?", k=3)
    assert len(results) == 3
    assert any("training" in hit["metadata"]["text"].lower() for hit in results)
    assert all(hit["metadata"]["page"] >= 1 for hit in results)
    with pytest.raises(FileNotFoundError, match="Local LLM"):
        rag.ask("What is overfitting?")


@pytest.mark.parametrize("algorithm", ["hnsw", "keyword", "hybrid"])
def test_retrievers_return_pdf_chunks_for_generation(rag, algorithm):
    results = rag.retrieve("What is overfitting?", k=2, algorithm=algorithm)

    assert len(results) == 2
    for hit in results:
        metadata = rag.store.get_metadata(hit["id"])
        assert hit["metadata"] == metadata
        assert metadata["source"] == rag.pdf_path.name
        assert metadata["page"] >= 1
        assert metadata["text"]


def test_hybrid_keyword_only_hit_keeps_its_pdf_metadata(rag, monkeypatch):
    monkeypatch.setattr(rag.store, "search", lambda query, k: [])
    hit = rag.retrieve("overfitting", k=1, algorithm="hybrid")[0]

    assert hit["vector_score"] is None
    assert hit["keyword_score"] > 0
    assert hit["metadata"]["text"] == hit["text"]
    assert hit["metadata"]["page"] >= 1


@pytest.mark.parametrize(("completion", "finish", "verified"), [
    ("The model memorizes noise.", "stop", True),
    ("The model memorizes noise.\n\nExplanation: Here is why", "length", True),
    ("Unsupported claim.\n\nExplanation: The model memorizes noise.", "stop", False),
    ("The model memorizes", "length", False),
])
def test_rag_uses_grounded_quotes_or_falls_back(rag, completion, finish, verified):
    class FakeLLM:
        def tokenize(self, text, **kwargs):
            return text.split()

        def create_chat_completion(self, *, messages, **kwargs):
            assert "What is overfitting?" in messages[-1]["content"]
            assert "The model memorizes noise." in messages[-1]["content"]
            return {"choices": [{"message": {"content": completion}, "finish_reason": finish}]}

    rag._llm = FakeLLM()
    hit = {"metadata": {"text": "The model memorizes noise.", "source": "notes.pdf", "page": 2}}
    result = rag.generate("What is overfitting?", [hit])
    assert result["sources"] == ["notes.pdf, page 2"]
    if verified:
        assert result["answer"] == "The model memorizes noise."
        assert result["passages"] == []
    else:
        assert result["passages"][0]["text"] == "The model memorizes noise."

