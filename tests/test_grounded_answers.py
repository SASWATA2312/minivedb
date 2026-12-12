from io import BytesIO
import json

from PIL import Image
import pytest

from minivedb import uploads
from minivedb.api import create_app
from minivedb.question_answering import NO_ANSWER, QA_MODEL_DIR, question_reader


@pytest.mark.skipif(not (QA_MODEL_DIR / "onnx" / "model_quantized.onnx").is_file(), reason="Download the QA model")
def test_answer_tracks_question_instead_of_reusing_an_unrelated_quote():
    client = create_app().test_client()
    over = client.post("/ask", json={"question": "What is overfitting?"}).json
    under = client.post("/ask", json={"question": "What is underfitting?"}).json
    unrelated = client.post("/ask", json={"question": "What is the capital of Brazil?"}).json
    assert "badly on new data" in over["answer"]
    assert "too simple" in under["answer"]
    assert over["sources"] and under["sources"]
    assert unrelated["answer"] == NO_ANSWER and unrelated["sources"] == []

    passages = [
        {"source": "Page 1", "text": "The practice session starts at 9 AM on Saturday."},
        {"source": "Page 2", "text": "The awards ceremony begins at 6 PM."},
    ]
    answer = question_reader().answer("What time does the awards ceremony begin?", passages)
    assert answer["answer"] == "6 PM" and answer["sources"] == ["Page 2"]


def test_hosted_questions_recover_after_switching_workers(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setattr(uploads, "read_letters", lambda _: "Ticket code: 7542")
    image = BytesIO()
    Image.new("RGB", (100, 50), "blue").save(image, format="PNG")
    data = image.getvalue()
    first = create_app().test_client()
    second = create_app().test_client()
    opened = first.post("/playground/documents", data={"file": (BytesIO(data), "ticket.png")})
    question = {"question": "What is the ticket code?", "document_id": opened.json["document_id"]}
    assert second.post("/ask", json=question).status_code == 404
    recovered = second.post("/ask", data={"query": json.dumps(question), "file": (BytesIO(data), "ticket.png")})
    assert recovered.status_code == 200
    assert recovered.json["answer"] == "7542"
