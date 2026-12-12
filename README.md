# MiniVecDB

MiniVecDB is a Python vector database with a local playground for asking questions about PDFs and images. It includes exact cosine search with metadata filters, HNSW, keyword-overlap search, and weighted reciprocal rank fusion.

**[Try the live demo](https://minivecdb.vercel.app/)**

Read the [end-to-end project walkthrough](read.md) for the architecture, search algorithms, and request flow.

## Project layout

| Location | Contents |
| --- | --- |
| `app.py` | Flask entry point for local use and Vercel |
| `minivedb/` | Vector store, search, embeddings, PDF loading, RAG CLI, and Flask API |
| `minivedb/templates/` | Playground page template |
| `public/static/` | Playground scripts and styles |
| `data/` | Sample PDF |
| `benchmarks/` | Search and RAG benchmarks |
| `tests/` | Search, persistence, embedding, PDF, and RAG tests |
| `vercel.json` | Vercel runtime configuration |
| `archive/` | Historical backup and superseded manual scripts |

Setup downloads model weights to `models/`. Benchmark reports are generated under `results/`.

## Run locally

With Python 3.12, create a virtual environment, install dependencies, and start the app from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
.\.venv\Scripts\python.exe -m minivedb.model_files
.\.venv\Scripts\python.exe -m flask --app app run
```

Open [the local playground](http://127.0.0.1:5000/).

The setup downloads pinned ONNX assets for all-MiniLM-L6-v2, TinyRoBERTa SQuAD 2.0, and SmolVLM 256M. OCR uses the models packaged with RapidOCR. Local inference runs on the machine running Flask.

## Command-line interface

Run the CLI from the project root. Without a question, it opens an interactive session.

```powershell
python -m minivedb.rag --question "What is overfitting?"
python -m minivedb.rag --pdf "path/to/notes.pdf"
python -m minivedb.rag --retrieve-only --algorithm hnsw --top-k 3 --question "What is underfitting?"
```

The CLI extracts text, indexes overlapping chunks with page numbers, and retrieves passages. The default reader checks the question against those passages, extracts a supported answer with its page citation, or reports that the passages do not answer the question. The experimental `--llm` quote generator requires a local GGUF file and a separate installation of `llama-cpp-python`. Retrieval alone needs the embedding assets and a PDF with extractable text.

From Python, use `MiniVecDBRAG.retrieve(question, k)` for ranked passages and `MiniVecDBRAG.ask(question, k)` for an answer, source labels, and any fallback passages. Call `close()` after generation to release the model.

## Flask prototype

Start the local Flask development server from the project root.

```powershell
python -m flask --app app run
```

Open [the vector playground](http://127.0.0.1:5000/). Drop a PDF or an image (up to 16 MB), or choose **Try the sample PDF**. Use **Matches (k)** to set how many passages to retrieve. The vector map appears as soon as retrieval finishes. Select an algorithm to see its answer, timing, and ranked passages. Click a dot or select a passage to inspect its text.

PDF answers use extracted page text, with OCR for pages that have no text layer. Images use recognized text as searchable passages. Photos without readable text use a generated description. Questions that match an unambiguous OCR field such as `Ticket code: 7542` use that value directly. The extractive reader answers questions about recognized text and SmolVLM handles visual questions. Its descriptions and visual answers can miss details. Common still-image formats include JPEG, PNG, BMP, WebP, and TIFF. Animated or multi-frame images use the first frame.

The map projects embeddings into three dimensions with PCA fitted to the open file. For files with fewer independent passage directions, additional orthogonal axes let questions move outside the passages' line or plane. Drag or use the arrow keys to orbit. The curved paths highlight the selected algorithm's ranked matches, and the passage coordinates stay stable between searches.

Live HNSW Recall@10 compares the nearest-neighbor sets from HNSW and exact cosine. The comparison uses up to ten available passages independently of the **Matches (k)** control. Algorithm cards show both live timings and the sample benchmark mean. The benchmark reuses the five questions in the RAG benchmark and runs each search mode 25 times at k = 10. Both timings measure retrieval after the indexes and query embedding are ready. Open `GET /playground/benchmark` for the benchmark's p95 timings, or run it directly below.

`POST /playground/documents` takes a multipart `file` and returns a `document_id`. Pass that ID to `POST /playground/search` and `POST /ask` for subsequent questions, or as a query parameter to `GET /playground/map`. The server keeps the eight most recently used uploads in memory until restart. Requests without an ID use the configured sample PDF.

To use the API directly, open a second PowerShell window.

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health

$body = @{ question = "What is overfitting?"; algorithm = "hybrid" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:5000/ask -Method Post -ContentType "application/json" -Body $body
```

`POST /ask` takes a question, an optional positive integer `top_k`, and an optional `algorithm`. Choose `exact` (the default), `hnsw`, `keyword`, or `hybrid`. It returns `answer`, `sources`, `passages`, the selected `algorithm`, and `used_passage_fallback`. If the model cannot provide a quote found in the PDF, the response includes the retrieved passages and their page references. The first valid question loads the PDF index and model. Later requests reuse them, and `GET /health` reports whether they have loaded.

The server uses the sample PDF and the extractive reader by default. Set `MINIVEDB_PDF` to use a different local sample. Set `MINIVEDB_LLM` only to opt into the experimental local GGUF generator.

## Vercel

`app.py` exposes the Flask application, and `public/static/` contains its browser assets. Vercel loads verified ONNX weights into memory on demand and reuses the inference sessions on warm instances. The hosted UI accepts files up to 4 MB and includes the source file with questions about uploads so another function instance can reconstruct its index. The first model request on a cold instance can take longer. No model files, credentials, or local database snapshots need to be uploaded with the deployment.

## Tests and benchmarks

```powershell
python -m pytest -q
python -m benchmarks.search --vectors 1000 --queries 50
python -m benchmarks.rag --search-only
python -m benchmarks.rag
```

The embedding and answer integration tests use the local model assets. The RAG benchmark runs the default answer reader and saves CSV and JSON reports in `results/`. It measures keyword coverage, retrieval latency, answer latency, and passage fallbacks.

## SQLite snapshots

`VectorStore(dimension, db_path)` loads an existing snapshot when available. Add, update, and delete operate in memory. Call `store.save()` to persist changes, or `store.save(path)` if the store has no configured path. `store.clear()` also clears vector records from an existing configured snapshot.
