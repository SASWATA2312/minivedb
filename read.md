# How MiniVecDB works

MiniVecDB is a Python vector store with a browser playground for asking questions about PDFs and images. It extracts readable content, turns each passage into a vector, retrieves evidence using one of four search modes, and returns an answer with its source. The playground lets you inspect the retrieved passages and see how their positions relate to the question.

Start with **Try the sample PDF** and ask **What is overfitting?**. Select another search mode and click a numbered point on the map to see the passage behind the match. [Open the live playground](https://minivecdb.vercel.app/).

## Contents

1. [The complete flow](#1-the-complete-flow)
2. [Where the code lives](#2-where-the-code-lives)
3. [Opening a PDF or image](#3-opening-a-pdf-or-image)
4. [Turning passages into vectors](#4-turning-passages-into-vectors)
5. [The vector store and persistence](#5-the-vector-store-and-persistence)
6. [The four search algorithms](#6-the-four-search-algorithms)
7. [Answering from retrieved evidence](#7-answering-from-retrieved-evidence)
8. [The browser and 3D map](#8-the-browser-and-3d-map)
9. [API, caching, and deployment](#9-api-caching-and-deployment)
10. [Benchmarks and tests](#10-benchmarks-and-tests)

## 1. The complete flow

```mermaid
flowchart TD
    A["Open a PDF, image, or the sample"] --> B["Read PDF text, run OCR, or describe a photo"]
    B --> C["Split text into passages and attach source metadata"]
    C --> D["Encode each passage as a 384-dimensional vector"]
    D --> E["Store passages and prepare the search indexes"]
    Q["Submit a question and choose the number of matches"] --> R["Encode the question and compare search modes"]
    E --> R
    R --> M["Show ranked passages and the 3D map"]
    R --> S["Retrieve evidence with the selected mode"]
    S --> T["Extract an answer or ask the vision model"]
    T --> U["Display the answer and its source"]
```

There are two main phases. **Indexing** prepares the file when you open it. **Querying** uses that prepared index each time you ask a question. A search result is a ranked passage. An answer is a separate step that uses the evidence from the search.

For example, the bundled PDF has a section about overfitting. Opening it stores the section's text, page number, and embedding. When you ask about overfitting, search ranks the passages, the answer reader can extract the explanation about memorizing noise in the training set, and the UI shows both the page citation and the ranked passages.

## 2. Where the code lives

| File or folder | Responsibility |
| --- | --- |
| [`app.py`](app.py) and [`minivedb/api.py`](minivedb/api.py) | Start Flask, serve the page, accept uploads and questions, and manage document state. |
| [`minivedb/pdf_loader.py`](minivedb/pdf_loader.py) and [`minivedb/uploads.py`](minivedb/uploads.py) | Read files, run OCR where needed, and create passages with source metadata. |
| [`minivedb/embeddings.py`](minivedb/embeddings.py) | Run the embedding model on passages and questions. |
| [`minivedb/vector_store.py`](minivedb/vector_store.py) and [`minivedb/metadata_filter.py`](minivedb/metadata_filter.py) | Store vectors, run exact cosine search and metadata filters, and support optional SQLite snapshots. |
| [`minivedb/hnsw.py`](minivedb/hnsw.py), [`minivedb/text_search.py`](minivedb/text_search.py), and [`minivedb/hybrid_search.py`](minivedb/hybrid_search.py) | Implement graph search, keyword search, and weighted rank fusion. |
| [`minivedb/rag.py`](minivedb/rag.py) | Connect ingestion, retrieval, and PDF answering. It also provides the command-line interface. |
| [`minivedb/question_answering.py`](minivedb/question_answering.py) and [`minivedb/vision.py`](minivedb/vision.py) | Extract supported answers from text and run visual question answering. |
| [`minivedb/model_files.py`](minivedb/model_files.py) and [`minivedb/models.json`](minivedb/models.json) | Resolve model assets and verify pinned downloads by size and SHA-256 digest. |
| [`minivedb/playground.py`](minivedb/playground.py) | Build the projection and compare search timings and recall. |
| [`minivedb/templates/playground.html`](minivedb/templates/playground.html) and [`public/static/`](public/static/) | Render the page, manage browser interactions, and draw the 3D passage map. |
| [`data/`](data/) | Hold the sample PDF used by the app and the benchmarks. |
| [`benchmarks/`](benchmarks/) and [`tests/`](tests/) | Measure retrieval and answering behavior and verify the main components. |
| [`requirements.txt`](requirements.txt), [`pyproject.toml`](pyproject.toml), and [`vercel.json`](vercel.json) | Declare dependencies, Python and test settings, and Vercel configuration. |
| [`archive/`](archive/) | Keep earlier experiments and backup scripts for reference. |

## 3. Opening a PDF or image

The browser sends an uploaded file to `POST /playground/documents` as a multipart form. Flask checks the size and filename, extracts the usable content, and creates a document ID. Choosing the bundled sample instead calls `GET /playground/map` and opens the sample index on demand.

| Input | How it becomes searchable |
| --- | --- |
| PDF with a text layer | `pypdf` extracts text page by page. The loader splits each page into chunks of up to **250 words** with **40 words of overlap** between consecutive chunks on the same page. |
| Scanned PDF page | If a page has no extractable text, the upload path renders it with `pypdfium2` and sends the rendered image to **RapidOCR**. The recognized text keeps the original PDF page number. |
| Screenshot or image with readable text | Pillow opens and orients the image. RapidOCR detects and reads the text, which is indexed in chunks of up to **80 words** with **10 words of overlap**. |
| Photo with no recognized text | **SmolVLM** generates a short description. The description becomes a searchable text passage, and the original image remains available for visual questions. |

A chunk is a piece of text with metadata, such as `text`, `source`, and `page`. Image passages also have an `origin` of **Image text** or **Image description**. Overlap preserves context when a useful sentence or idea crosses a chunk boundary. Page metadata connects the final answer back to the original PDF.

Empty, oversized, or unreadable uploads get an error response. The browser accepts files up to **16 MB locally** and **4 MB on Vercel**. Pillow handles common raster formats such as JPEG, PNG, WebP, and TIFF. The local PDF CLI uses the PDF text layer. The browser upload path adds scan OCR.

## 4. Turning passages into vectors

A vector embedding is a fixed-length numeric representation of text. The app uses **all-MiniLM-L6-v2**, a sentence embedding model that runs on the CPU through ONNX Runtime.

1. The tokenizer converts the passage to token IDs and creates an attention mask. This embedding pipeline caps input at 256 tokens.
2. MiniLM returns a vector for each token.
3. Mean pooling averages the vectors for real tokens. The attention mask excludes padding from the average.
4. L2 normalization scales the result to unit length when its magnitude is nonzero. The output has **384 dimensions**.
5. `MiniVecDBRAG` stores the embedding with a chunk ID such as `chunk_0` and the passage metadata. It processes passages in batches.

The app uses the same model to embed questions. That places passages and questions in the same vector space, so cosine similarity can compare their directions. The text and metadata stay attached to the chunk so search can return readable evidence.

## 5. The vector store and persistence

`VectorStore` is the project's in-memory storage engine. It keeps vectors, their precomputed magnitudes, and metadata by ID. Its operations include add, get, update, delete, clear, and iterate. It validates the dimension and numeric values of incoming vectors. Caching magnitudes lets exact search reuse stored vector norms for each question.

**Metadata filters** narrow the candidate set by field value. For example, `store.search(query_vector, k=3, filters={"page": 2})` scores records whose metadata matches page 2. Multiple conditions are combined with AND. The playground chooses a document through its ID. Page-filtered search is available through the Python store API.

**SQLite snapshots** are an optional storage feature of the Python API. `save()` writes vector and metadata records in a transaction. The store can reload them later and rebuild its in-memory state. The web playground keeps upload indexes in process memory. It can rebuild the HNSW and keyword indexes from the passages as needed.

## 6. The four search algorithms

**Top-k** is the maximum number of ranked passages to return. The browser control supports one through five matches and starts at two. If the file or search mode produces fewer hits, the UI displays the available matches.

### Exact cosine search

Cosine similarity divides the dot product of two vectors by the product of their lengths.

```text
cosine(query, passage) = dot(query, passage) / (norm(query) × norm(passage))
```

The store compares the query with every eligible stored vector and uses `heapq.nlargest` to keep the top results. This gives the exact highest-scoring passages for that metric and candidate set. The main scoring work grows with the number of candidates and their dimension, making it a useful baseline.

### HNSW approximate search

**HNSW** stands for Hierarchical Navigable Small World. It builds a graph whose nodes are stored vectors. A subset of nodes appears in upper layers, where search can move quickly toward a promising region. The bottom layer contains the full set of nodes.

During insertion, the index assigns each vector a random level, searches for nearby neighbors, and adds and prunes connections. During a query, it starts at an entry point, greedily moves toward more similar neighbors in the upper layers, then explores a wider candidate set at the bottom before returning the best visited nodes.

`M` controls how many neighbor connections the implementation keeps on upper layers. The bottom layer can keep up to `2 × M`. `ef_construction` controls candidate breadth while building the graph. `ef_search` controls candidate breadth at query time. A larger search breadth can improve recall while increasing work. Speed depends on corpus size, graph quality, and settings.

### Keyword search

`TextSearch` tokenizes text into lowercase words and builds an **inverted index**. Each word points to the passages that contain it. A query looks up its distinct words and gives a passage one point for each distinct query word it matches. Results are sorted by score, with chunk ID used to break ties.

This is useful when the wording matters, such as a specific code, name, or technical term. It uses token overlap, so different wordings of the same idea can produce different results.

### Hybrid search with weighted reciprocal rank fusion

Hybrid search runs **exact cosine** and **keyword** search separately, then uses **Weighted Reciprocal Rank Fusion**, or RRF, to combine the two ranked lists. Passages earn more weight for placing near the top of either list. A passage appearing in both lists receives both contributions.

```text
score = vector_weight / (60 + vector_rank)
      + keyword_weight / (60 + keyword_rank)
```

Ranks start at 1. A list contributes zero for a passage absent from that list. The default weights are 0.5 for each list, and the rank constant defaults to 60. Combining ranks lets the app fuse cosine scores and keyword counts that use different scales. Each algorithm's score is meaningful within its own ranking.

## 7. Answering from retrieved evidence

**RAG** stands for retrieval-augmented generation. In MiniVecDB, retrieval selects evidence from the open file. The answer step then chooses how to use that evidence, depending on the input.

### PDFs and text answers

`MiniVecDBRAG.retrieve()` runs the selected search algorithm and returns matching passages with their metadata. `generate()` assembles those passages and their page citations for the reader.

The default reader first looks for clearly labeled definitions or mitigation advice in the retrieved passages. For general questions, **TinyRoBERTa SQuAD 2.0** scores possible start and end tokens in the context. It considers valid answer spans, compares the best span with the model's no-answer score, and extracts the original text only when the margin is high enough. When it finds insufficient evidence, the app says it could not find an answer in the retrieved passages.

The optional local GGUF mode uses a chat model to propose a short quote, then checks that the quote appears in the provided evidence. If quote verification fails, that mode can return the retrieved excerpts for inspection. It is enabled separately with `--llm` or `MINIVEDB_LLM`.

### Images and visual answers

- For a clear OCR label such as `Ticket code: 7542`, the app can answer a matching label question directly from the recognized text.
- For questions about recognized text, the extractive reader can look for an answer span in the retrieved OCR passages.
- For visual questions, **SmolVLM** looks at the image and can receive an excerpt of the recognized text. The vision encoder converts pixels into features. The model combines those features with the question and generates a short response. The app can reuse the image features for follow-up questions and cites the image filename.

Answer quality depends on the supplied file, extraction, and retrieved evidence. Increasing k can expose more passages to the reader. Small text, a poor scan, or a visual detail the model missed can limit the answer.

## 8. The browser and 3D map

Flask serves a Jinja HTML template. `playground.css` styles it, and `playground.js` manages file selection and previews, questions, result cards, answer display, and passage inspection. The browser asks `/playground/search` for algorithm comparisons, then calls `/ask` with the selected algorithm. That separation lets the map and ranked passages appear while the answer is being prepared.

`playground.py` centers the file's 384-dimensional vectors and uses **principal component analysis**, or PCA, to project them into three coordinates. The principal axes come from a singular value decomposition. A sparse file can have fewer than three directions of variation, so the code adds orthogonal axes where needed. The question is projected using the same center and axes as the passages.

`passage-map.js` renders those points on the HTML Canvas with a perspective camera. You can rotate, zoom, replay the match animation, and click a point to read its passage. Ranked matches get numbered markers, and curves connect the question to the displayed matches in rank order. Those curves show the results returned by the active mode. Search itself uses the original 384-dimensional vectors, and the HNSW graph traversal is separate from the map animation.

## 9. API, caching, and deployment

| Route | What it returns |
| --- | --- |
| `GET /` | The browser playground. |
| `GET /health` | The server's health status and whether the answer pipeline reports it has been used. |
| `POST /playground/documents` | Upload document ID, document kind, passages, and their 3D positions. |
| `GET /playground/map` | Projection and passage metadata for the sample or selected cached document. |
| `POST /playground/search` | Per-mode ranked IDs, scores and timings, the projected question, and HNSW recall. |
| `POST /ask` | Answer, sources, active algorithm, and passage fallback information when applicable. |
| `GET /playground/benchmark` | Retrieval benchmark statistics for the configured sample PDF. |

Most question requests send a JSON object with `question`, `top_k`, and `document_id`. The answer request can also specify `algorithm`. A missing document ID uses the bundled sample or the PDF configured through `MINIVEDB_PDF`. The same routes support the browser and direct API clients.

**Caching.** The server keeps up to eight recently used uploads per process and up to 32 cached answers per document. Repeat uploads with the same filename and SHA-256 file digest can reuse the index. Answer caches include the question and its evidence, so a change in retrieved passages can trigger a new answer. The OCR, text reader, and vision models reuse loaded sessions. The browser also keeps answers for modes it has already requested for the current search.

**Local and hosted runtime.** `app.py` exposes the Flask application in both environments. Local setup downloads pinned models to `models/`. On Vercel, model assets are downloaded on demand, verified, and loaded into memory. Vercel can send consecutive requests to separate workers. For an uploaded file, the hosted browser includes the source file with question requests so another worker can recreate the index if the document ID is missing from its cache. A cold worker can take longer while loading the required assets. [See local setup](README.md#run-locally).

## 10. Benchmarks and tests

The project measures retrieval and answering separately so a fast index and a slow answer model are visible as different costs.

| Measurement | What it tells you |
| --- | --- |
| **Live retrieval time** | Time spent ranking passages for the current question, after the indexes and query embedding are ready. |
| **Benchmark average and p95** | The mean and the 95th-percentile retrieval time for each mode on the sample PDF. The playground warms the indexes and measures five sample questions five times each at k = 10. |
| **HNSW Recall@10** | The fraction of exact cosine's top results also returned by HNSW. The denominator is the number of exact results available, up to ten. If four exact results are available and HNSW finds three of them, recall is 75%. |
| **RAG benchmark** | Runs sample questions through retrieval and text answering, measures each phase, and reports expected keyword coverage, citations, and fallback usage. It writes CSV and JSON under `results/`. Keyword coverage is a diagnostic for the expected terms. |
| **Synthetic vector benchmark** | Builds exact and HNSW indexes over the same seeded random vectors and compares mean, median, p95, and recall. |

The **Matches (k)** control sets how many results the playground displays and uses for answering. **Recall@10** uses its own cutoff for the exact and HNSW comparison.

```powershell
python -m pytest -q
python -m benchmarks.rag --search-only
python -m benchmarks.rag
python -m benchmarks.search --vectors 1000 --queries 50
```

The test suite covers vector validation, CRUD and SQLite snapshot round trips, metadata filtering, the search modes, embeddings, PDF extraction and OCR routing, answer grounding, Flask routes, hosted upload recovery, and the 3D projection and recall calculations. The tests that exercise real model inference use the same local assets as the app.
