"""Local file upload, question answering and retrieval comparison."""

import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from threading import Lock
from uuid import uuid4

from flask import Flask, Request, render_template, request
from werkzeug.exceptions import (
    BadRequest, HTTPException, NotFound, RequestEntityTooLarge, ServiceUnavailable, UnprocessableEntity,
)

from benchmarks.rag import retrieval_benchmark
from minivedb.playground import Playground
from minivedb.question_answering import answer_from_passages
from minivedb.rag import ALGORITHMS, DEFAULT_ALGORITHM, DEFAULT_PDF, TOP_K, MiniVecDBRAG
from minivedb.uploads import describe, extract_upload


@dataclass
class Document:
    rag: MiniVecDBRAG
    kind: str = "pdf"
    image: object = None
    view: Playground | None = None
    fingerprint: tuple[str, bytes] | None = None
    answers: OrderedDict = field(default_factory=OrderedDict)

    def explorer(self):
        if self.view is None:
            self.view = Playground(self.rag)
        return self.view

    def snapshot(self, key):
        return {**self.explorer().document, "document_id": key, "kind": self.kind}


def image_text_value(question, notes):
    """Answer a label/value question directly when the OCR has one clear match."""
    label = re.fullmatch(r"what(?: is|'s) (?:the )?([\w -]+?)\s*\??", question, re.IGNORECASE)
    if label is None:
        return None
    expected = " ".join(label.group(1).casefold().split())
    values = set()
    for line in notes.splitlines():
        field_name, separator, value = line.partition(":")
        if separator and value.strip() and " ".join(field_name.casefold().split()) == expected:
            values.add(value.strip())
    return next(iter(values)) if len(values) == 1 else None


class HostedRequest(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        # Flask's request limit bounds these uploads before parsing.
        return BytesIO()


def create_app():
    static = Path(__file__).resolve().parents[1] / "public" / "static"
    app = Flask(__name__, static_folder=static, static_url_path="/static")
    hosted = os.environ.get("VERCEL") == "1"
    if hosted:
        app.request_class = HostedRequest
    file_limit_mb = 4 if hosted else 16
    file_limit = file_limit_mb * 1024 * 1024
    app.config.from_mapping(
        PDF_PATH=os.environ.get("MINIVEDB_PDF", DEFAULT_PDF),
        LLM_PATH=os.environ.get("MINIVEDB_LLM"),
        MAX_CONTENT_LENGTH=file_limit + 128 * 1024,
    )
    uploads = OrderedDict()
    sample = embedder = shared_llm = benchmark = None
    model_loaded = False
    model_lock = Lock()

    def document(key, file=None):
        nonlocal sample, embedder
        if key is None or key == "sample":
            if sample is None:
                sample = Document(MiniVecDBRAG(app.config["PDF_PATH"], llm_path=app.config["LLM_PATH"]))
                embedder = sample.rag.embedder if hosted else embedder
            return sample
        if not isinstance(key, str) or key not in uploads:
            if hosted and file is not None:
                recovered, _, _ = open_upload(file)
                return recovered
            raise NotFound("This file is no longer open. Upload it again.")
        uploads.move_to_end(key)
        return uploads[key]

    @app.errorhandler(HTTPException)
    def missing(error):
        return {"error": error.description}, error.code

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return {"error": f"Choose a file of {file_limit_mb} MB or less."}, 413

    @app.get("/")
    def dashboard():
        return render_template("playground.html", hosted=hosted, file_limit_mb=file_limit_mb)

    def open_upload(file):
        nonlocal embedder
        if not file or not file.filename:
            raise BadRequest("Choose a PDF or image first.")
        name = PureWindowsPath(file.filename).name
        data = file.read(file_limit + 1)
        if not data or not name:
            raise BadRequest("This file is empty. Choose another file.")
        if len(data) > file_limit:
            raise RequestEntityTooLarge()
        fingerprint = (name, sha256(data).digest())
        for key, active in uploads.items():
            if active.fingerprint == fingerprint:
                uploads.move_to_end(key)
                return active, key, False
        try:
            content = extract_upload(data, name)
        except ValueError as error:
            raise UnprocessableEntity(str(error)) from error
        except (ImportError, RuntimeError, OSError) as error:
            raise ServiceUnavailable(f"Could not read this file: {error}") from error
        try:
            rag = MiniVecDBRAG(name, chunks=content.chunks, embedder=embedder,
                               llm_path=app.config["LLM_PATH"])
            embedder = rag.embedder
            active = Document(rag, content.kind, content.image, fingerprint=fingerprint)
            active.explorer()
        except (ImportError, RuntimeError, OSError, ValueError) as error:
            raise ServiceUnavailable(f"Could not index this file: {error}") from error
        key = uuid4().hex
        uploads[key] = active
        if len(uploads) > 8:
            uploads.popitem(last=False)
        return active, key, True

    def question_payload():
        if hosted and request.mimetype == "multipart/form-data":
            try:
                return json.loads(request.form.get("query", "")), request.files.get("file")
            except ValueError:
                return None, None
        return request.get_json(silent=True), None

    @app.post("/playground/documents")
    def upload():
        with model_lock:
            active, key, created = open_upload(request.files.get("file"))
            return active.snapshot(key), 201 if created else 200

    @app.get("/playground/map")
    def vector_map():
        key = request.args.get("document_id", "sample")
        with model_lock:
            try:
                return document(key).snapshot(key)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                return {"error": str(error)}, 503

    @app.post("/playground/search")
    def compare():
        payload, file = question_payload()
        if not isinstance(payload, dict):
            return {"error": "Send a JSON question."}, 400
        question = payload.get("question")
        k = payload.get("top_k", TOP_K)
        if not isinstance(question, str) or not question.strip() or type(k) is not int or k < 1:
            return {"error": "Provide a question and a positive integer top_k."}, 400
        with model_lock:
            try:
                return document(payload.get("document_id"), file).explorer().compare(question.strip(), k)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                return {"error": str(error)}, 503

    @app.get("/health")
    def health():
        return {"status": "ok", "rag_loaded": model_loaded}

    @app.get("/playground/benchmark")
    def benchmark_report():
        nonlocal benchmark
        with model_lock:
            try:
                if benchmark is None:
                    benchmark = retrieval_benchmark(document("sample").explorer())
                return benchmark
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                return {"error": f"Could not run the sample benchmark: {error}"}, 503

    @app.post("/ask")
    def ask():
        nonlocal model_loaded, shared_llm
        payload, file = question_payload()
        if not isinstance(payload, dict):
            return {"error": "Send a JSON object with a question."}, 400
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return {"error": "question must be a non-empty string."}, 400
        question = question.strip()
        top_k = payload.get("top_k", TOP_K)
        if type(top_k) is not int or top_k <= 0:
            return {"error": "top_k must be a positive integer."}, 400
        algorithm = payload.get("algorithm", DEFAULT_ALGORITHM)
        if algorithm not in ALGORITHMS:
            return {"error": f"algorithm must be one of {', '.join(ALGORITHMS)}."}, 400

        with model_lock:
            try:
                active = document(payload.get("document_id"), file)
                rag = active.rag
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                return {"error": f"Could not load RAG: {error}"}, 503
            try:
                results = rag.retrieve(question, k=top_k, algorithm=algorithm)
                if active.image is None:
                    evidence = tuple(r.get("id") for r in results)
                    # Ranked chunk IDs determine the PDF prompt and its citations.
                    cache_key = (question, evidence if all(evidence) else (algorithm, top_k))
                else:
                    notes = "\n".join(
                        r["metadata"]["text"] for r in results if r["metadata"].get("origin") == "Image text"
                    )
                    cache_key = (question, notes)
                response = active.answers.get(cache_key)
                if response is None:
                    if active.image is None:
                        if app.config["LLM_PATH"]:
                            if shared_llm is not None:
                                rag._llm = shared_llm
                            shared_llm = rag.llm
                        response = rag.generate(question, results)
                        model_loaded = True
                    else:
                        value = image_text_value(question, notes)
                        if value is not None:
                            answer = value
                            method = "Image text"
                        else:
                            is_text_question = re.search(r"\b(text|written|say|says|read|label)\b", question, re.I)
                            extracted = answer_from_passages(
                                question, [{"source": rag.pdf_path.name, "text": notes}]
                            ) if notes and is_text_question else None
                            if extracted is not None:
                                answer = extracted["answer"]
                                method = "Image text"
                            else:
                                prompt = (f"Recognized text: {notes[:1400]}\n" if notes else "")
                                answer = describe(active.image, (
                                    f"{prompt}Question: {question}\n"
                                    "Answer this question briefly using only the image. "
                                    "If the image does not show the answer, say you cannot tell."
                                ))
                                method = "Local vision model"
                            model_loaded = True
                        response = {"answer": answer, "sources": [rag.pdf_path.name],
                                    "passages": [], "answer_method": method}
                    active.answers[cache_key] = response
                active.answers.move_to_end(cache_key)
                if len(active.answers) > 32:
                    active.answers.popitem(last=False)
            except ValueError as error:
                return {"error": str(error)}, 400
            except (ImportError, OSError, RuntimeError) as error:
                return {"error": f"Could not answer locally: {error}"}, 503
        return {**response, "algorithm": algorithm, "used_passage_fallback": bool(response["passages"])}

    return app
