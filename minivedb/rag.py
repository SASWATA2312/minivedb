"""Local PDF question answering with MiniLM and a GGUF language model."""

import argparse
import re
import sys
from functools import cached_property
from pathlib import Path

from minivedb.embeddings import EMBEDDING_DIM, EmbeddingModel
from minivedb.hnsw import HNSW
from minivedb.hybrid_search import HybridSearch
from minivedb.pdf_loader import load_pdf
from minivedb.question_answering import NO_ANSWER as NO_GROUNDED_ANSWER, answer_from_passages
from minivedb.text_search import TextSearch
from minivedb.vector_store import VectorStore


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT / "data" / "overfitting_underfitting_bias_variance.pdf"
LLM_PATH = ROOT / "models" / "local-llm" / "SmolLM2-135M-Instruct-Q3_K_M.gguf"

TOP_K = 2
DEFAULT_ALGORITHM = "exact"
ALGORITHMS = (DEFAULT_ALGORITHM, "hnsw", "keyword", "hybrid")
MAX_PASSAGE_CHARS = 1600
MAX_OUTPUT_TOKENS = 48
CONTEXT_WINDOW = 1024
CHAT_TEMPLATE_RESERVE = 64
NO_ANSWER = "The excerpts do not answer the question."
SYSTEM_PROMPT = (
    "Answer by copying one relevant sentence from the PDF excerpts. "
    f"If none answers the question, respond with: {NO_ANSWER}"
)


class MiniVecDBRAG:
    def __init__(self, pdf_path=DEFAULT_PDF, *, llm_path=None, chunks=None, embedder=None):
        self.pdf_path = Path(pdf_path)
        self.llm_path = Path(llm_path) if llm_path is not None else None
        self._llm = None

        if chunks is None:
            chunks = load_pdf(self.pdf_path)
        self.embedder = embedder if embedder is not None else EmbeddingModel()
        self.store = VectorStore(dimension=EMBEDDING_DIM)
        batch_size = 8
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = self.embedder.encode([chunk["text"] for chunk in batch])
            for index, (chunk, vector) in enumerate(zip(batch, vectors, strict=True), start):
                self.store.add(f"chunk_{index}", vector.tolist(), chunk)

    @cached_property
    def _text_index(self):
        index = TextSearch()
        for record in self.store.iter_records():
            index.add(record["id"], record["metadata"]["text"])
        return index

    @cached_property
    def _hnsw_index(self):
        index = HNSW(dimension=self.store.dimension, seed=42)
        for record in self.store.iter_records():
            index.add(record["id"], record["vector"])
        return index

    @property
    def llm(self):
        """Load the local chat model on the first generation request."""
        if self._llm is None:
            model_path = self.llm_path or LLM_PATH
            if not model_path.is_file():
                raise FileNotFoundError(f"Local LLM not found: {model_path}")
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=CONTEXT_WINDOW,
                n_threads=2,
                n_threads_batch=4,
                n_batch=256,
                verbose=False,
            )
        return self._llm

    def close(self):
        if self._llm is not None:
            self._llm.close()
            self._llm = None

    def retrieve(self, question, k=TOP_K, *, algorithm=DEFAULT_ALGORITHM):
        """Search the configured PDF and attach its page metadata to each hit."""
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {', '.join(ALGORITHMS)}.")

        query_vector = None if algorithm == "keyword" else self.embedder.encode(question)[0].tolist()
        return self.rank(question, query_vector, k, algorithm)

    def rank(self, question, query_vector, k, algorithm):
        """Rank an already embedded query using the selected index."""
        if algorithm == "keyword":
            results = self._text_index.search(question, limit=k)
        else:
            if algorithm == "exact":
                return self.store.search(query_vector, k=k)
            if algorithm == "hnsw":
                results = self._hnsw_index.search(query_vector, k=k)
            else:
                results = HybridSearch(self.store, self._text_index).search(
                    question, query_vector, k=k
                )

        for result in results:
            if result.get("metadata") is None:
                result["metadata"] = self.store.get_metadata(result["id"])
        return results

    def generate(self, question, results):
        """Generate an answer and report the sources included in the prompt."""
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        if self.llm_path is None and self._llm is None:
            passages = []
            for result in results:
                metadata = result.get("metadata") or {}
                text = metadata.get("text", "").strip()
                if text:
                    source = metadata.get("source", self.pdf_path.name)
                    passages.append({"text": text, "source": f"{source}, page {metadata.get('page', '?')}"})
            answer = answer_from_passages(question, passages)
            return answer or {"answer": NO_GROUNDED_ANSWER, "sources": [], "passages": []}

        passages = []
        included = []
        for result in results:
            metadata = result.get("metadata") or {}
            passage = metadata.get("text", "").strip()
            if passage:
                source = metadata.get("source", self.pdf_path.name)
                page = metadata.get("page", "?")
                passages.append((passage[:MAX_PASSAGE_CHARS], f"{source}, page {page}"))

        if not passages:
            return {"answer": "No relevant passages found.", "sources": [], "passages": []}

        llm = self.llm
        prompt_budget = CONTEXT_WINDOW - MAX_OUTPUT_TOKENS - CHAT_TEMPLATE_RESERVE
        system_tokens = len(llm.tokenize(SYSTEM_PROMPT.encode("utf-8"), add_bos=False))
        context = "PDF excerpts:\n"
        question_prompt = f"\nQuestion: {question}\nCopy the relevant sentence:"
        for passage, source in passages:
            while passage:
                candidate = f"{context}\n[{source}]\n{passage}\n"
                tokens = llm.tokenize(
                    (candidate + question_prompt).encode("utf-8"), add_bos=False
                )
                if system_tokens + len(tokens) <= prompt_budget:
                    context = candidate
                    included.append({"source": source, "text": passage})
                    break
                passage = passage[:len(passage) // 2].rstrip()

        if not included:
            raise ValueError("The question or source labels are too long for the model context.")

        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": context + question_prompt},
            ],
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.0,
            repeat_penalty=1.1,
            stop=["\n\n"],
        )
        choice = response["choices"][0]
        content = (choice["message"]["content"] or "").strip()
        parts = re.split(r"\n\s*Explanation\s*:", content, maxsplit=1, flags=re.IGNORECASE)
        answer = parts[0].strip().strip('"')
        normalized = " ".join(answer.casefold().split())
        supporting = []
        answer_complete = choice.get("finish_reason") != "length" or len(parts) == 2
        if normalized and answer_complete:
            # Match complete words while allowing a quote to cross PDF line breaks.
            quote = re.compile(rf"(?<!\w){re.escape(normalized)}(?!\w)")
            supporting = [
                passage for passage in included
                if quote.search(" ".join(passage["text"].casefold().split()))
            ]
        if supporting:
            sources = [passage["source"] for passage in supporting]
            return {
                "answer": " ".join(answer.split()),
                "sources": list(dict.fromkeys(sources)),
                "passages": [],
            }
        if normalized == NO_ANSWER.casefold():
            return {"answer": NO_ANSWER, "sources": [], "passages": []}

        return {
            "answer": "The model could not provide a verified quote. See the retrieved passages.",
            "sources": list(dict.fromkeys(passage["source"] for passage in included)),
            "passages": included,
        }

    def ask(self, question, k=TOP_K, *, algorithm=DEFAULT_ALGORITHM):
        result = self.generate(question, self.retrieve(question, k, algorithm=algorithm))
        print(f"\nAnswer:\n{result['answer']}")
        if result["sources"]:
            print("\nRetrieved sources:")
            for source in result["sources"]:
                print(f"- {source}")
        for passage in result["passages"]:
            print(f"\n[{passage['source']}]\n{passage['text']}")
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--llm", type=Path, help="Use a GGUF quote generator instead of the default extractive model.")
    parser.add_argument("--question", help="Answer one question and exit.")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default=DEFAULT_ALGORITHM)
    parser.add_argument("--retrieve-only", action="store_true", help="Print matching PDF passages.")
    args = parser.parse_args(argv)
    if args.top_k <= 0:
        parser.error("--top-k must be a positive integer.")

    try:
        rag = MiniVecDBRAG(args.pdf, llm_path=args.llm)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Startup failed: {error}", file=sys.stderr)
        return 1

    def run_question(question):
        if args.retrieve_only:
            for result in rag.retrieve(question, args.top_k, algorithm=args.algorithm):
                metadata = result["metadata"]
                print(f"\n{metadata['source']}, page {metadata['page']} ({result['score']:.4f})")
                print(metadata["text"])
        else:
            rag.ask(question, args.top_k, algorithm=args.algorithm)

    try:
        if args.question is not None:
            run_question(args.question)
            return 0

        print(f"Indexed {rag.store.count()} PDF chunks from {rag.pdf_path.name}.")
        while True:
            question = input("\nQuestion (or 'exit'): ").strip()
            if question.lower() in {"exit", "quit"}:
                return 0
            if question:
                try:
                    run_question(question)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    print(f"Request failed: {error}", file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Request failed: {error}", file=sys.stderr)
        return 1
    finally:
        rag.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())

