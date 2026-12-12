import pytest

from minivedb import api


@pytest.fixture
def client(monkeypatch):
    class FakeRAG:
        llm = object()

        def __init__(self, pdf_path, *, llm_path):
            self.calls = 0

        def retrieve(self, question, k, *, algorithm):
            assert question == "What is overfitting?"
            assert k == 1
            assert algorithm == ("exact", "hybrid")[self.calls]
            self.calls += 1
            return [{"source": "notes.pdf, page 1", "text": "The model memorizes noise."}]

        def generate(self, question, results):
            return {
                "answer": f"Fallback for request {self.calls}",
                "sources": ["notes.pdf, page 1"],
                "passages": results,
            }

    monkeypatch.setattr(api, "MiniVecDBRAG", FakeRAG)
    return api.create_app().test_client()


def test_ask_returns_cited_fallback_and_reuses_pipeline(client):
    assert client.get("/health").json == {"status": "ok", "rag_loaded": False}
    payload = {"question": " What is overfitting? ", "top_k": 1}
    answer = client.post("/ask", json=payload)
    assert answer.status_code == 200
    assert answer.json == {
        "answer": "Fallback for request 1",
        "algorithm": "exact",
        "sources": ["notes.pdf, page 1"],
        "passages": [{"source": "notes.pdf, page 1", "text": "The model memorizes noise."}],
        "used_passage_fallback": True,
    }
    next_answer = client.post("/ask", json={**payload, "algorithm": "hybrid"})
    assert next_answer.status_code == 200
    assert next_answer.json["answer"] == "Fallback for request 2"
    assert next_answer.json["algorithm"] == "hybrid"
    assert client.get("/health").json["rag_loaded"] is True


@pytest.mark.parametrize(
    "data",
    [
        [],
        {},
        {"question": " "},
        {"question": "Example?", "top_k": True},
        {"question": "Example?", "algorithm": "unknown"},
    ],
)
def test_invalid_inputs_return_json_without_loading_rag(client, data):
    response = client.post("/ask", json=data)
    assert response.status_code == 400
    assert "error" in response.json
    assert client.get("/health").json["rag_loaded"] is False


def test_missing_pdf_returns_service_unavailable(tmp_path):
    app = api.create_app()
    app.config["PDF_PATH"] = tmp_path / "missing.pdf"
    client = app.test_client()

    response = client.post("/ask", json={"question": "Example?"})
    assert response.status_code == 503
    assert "PDF not found" in response.json["error"]
    assert client.get("/health").json["rag_loaded"] is False

