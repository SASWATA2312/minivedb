from io import BytesIO

import pytest
from PIL import Image

from minivedb import uploads
from minivedb.api import create_app
from minivedb.rag import DEFAULT_PDF


def image_file(format="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (120, 80), "blue").save(buffer, format)
    buffer.seek(0)
    return buffer


def test_image_search_and_answer_stay_with_selected_upload(monkeypatch):
    ocr_calls = []
    def read_letters(image):
        ocr_calls.append(image)
        return "Project code: Indigo"

    def unexpected_vision(*_args):
        pytest.fail("Vision should not run for an exact OCR field")

    monkeypatch.setattr(uploads, "read_letters", read_letters)
    monkeypatch.setattr(uploads, "describe", unexpected_vision)
    monkeypatch.setattr("minivedb.api.describe", unexpected_vision)
    client = create_app().test_client()
    image = client.post("/playground/documents", data={"file": (image_file(), "card.png")})
    assert image.status_code == 201
    key = image.json["document_id"]
    assert {c["origin"] for c in image.json["chunks"]} == {"Image text"}

    repeat = client.post("/playground/documents", data={"file": (image_file(), "card.png")})
    assert repeat.status_code == 200
    assert repeat.json["document_id"] == key
    assert len(ocr_calls) == 1

    with DEFAULT_PDF.open("rb") as sample:
        pdf = client.post("/playground/documents", data={"file": (sample, "lecture.pdf")})
    assert pdf.status_code == 201
    assert pdf.json["document_id"] != key
    assert all(c["source"] == "lecture.pdf" for c in pdf.json["chunks"])
    pdf_query = {"document_id": pdf.json["document_id"], "question": "What is overfitting?", "top_k": 4}
    four_matches = client.post("/playground/search", json=pdf_query).json["algorithms"]["exact"]["hits"]
    assert len(four_matches) == 4

    query = {"document_id": key, "question": "What is the project code?", "top_k": 2}
    compared = client.post("/playground/search", json=query)
    assert set(compared.json["algorithms"]) == {"exact", "hnsw", "keyword", "hybrid"}
    assert client.get("/playground/map", query_string={"document_id": key}).json["name"] == "card.png"
    answer = client.post("/ask", json=query)
    assert answer.json["answer"] == "Indigo"
    assert answer.json["answer_method"] == "Image text"
    assert answer.json["sources"] == ["card.png"]
    assert client.post("/ask", json={**query, "document_id": "expired"}).status_code == 404


def test_photo_uses_vision_and_reuses_answer_when_evidence_is_the_same(monkeypatch):
    monkeypatch.setattr(uploads, "read_letters", lambda _: "")
    monkeypatch.setattr(uploads, "describe", lambda *_: "A blue card.")
    prompts = []
    def describe(_image, prompt):
        prompts.append(prompt)
        return "Blue."

    monkeypatch.setattr("minivedb.api.describe", describe)
    client = create_app().test_client()
    image = client.post("/playground/documents", data={"file": (image_file(), "card.png")})
    assert image.json["chunks"][0]["origin"] == "Image description"
    query = {"document_id": image.json["document_id"], "question": "What color is the card?", "top_k": 4}
    assert client.post("/ask", json=query).json["answer"] == "Blue."
    assert client.post("/ask", json={**query, "algorithm": "hnsw"}).json["algorithm"] == "hnsw"
    assert len(prompts) == 1


def test_scanned_pdf_uses_ocr_and_keeps_page_number(monkeypatch):
    monkeypatch.setattr(uploads, "read_letters", lambda _: "Scanned text on the page.")
    result = uploads.extract_upload(image_file("PDF").read(), "scan.pdf")
    assert result.chunks == [{"text": "Scanned text on the page.", "source": "scan.pdf", "page": 1}]


@pytest.mark.parametrize("content,name", [(b"", "blank.png"), (b"broken", "bad.jpg"), (b"broken", "bad.pdf")])
def test_invalid_file_is_rejected(content, name):
    response = create_app().test_client().post(
        "/playground/documents", data={"file": (BytesIO(content), name)}
    )
    assert response.status_code in {400, 422}
    assert response.json["error"]
