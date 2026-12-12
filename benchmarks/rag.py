import csv
import json
import sys
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from statistics import mean

from benchmarks.search import percentile
from minivedb.playground import Playground, RECALL_K
from minivedb.question_answering import question_reader
from minivedb.rag import ALGORITHMS, MiniVecDBRAG


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

# Small benchmark designed for your current PDF.
# Terms are diagnostic hints, not proof of correctness.
TESTS = [
    {
        "question": "What is overfitting?",
        "retrieval_terms": ["training", "noise"],
        "answer_terms": ["training", "noise"],
    },
    {
        "question": "What is underfitting?",
        "retrieval_terms": ["simple", "pattern"],
        "answer_terms": ["simple", "pattern"],
    },
    {
        "question": "How does overfitting affect unseen data?",
        "retrieval_terms": ["unseen", "generalize"],
        "answer_terms": ["unseen", "generalize"],
    },
    {
        "question": "What is the bias-variance tradeoff?",
        "retrieval_terms": ["bias", "variance"],
        "answer_terms": ["bias", "variance"],
    },
    {
        "question": "How can overfitting be reduced?",
        "retrieval_terms": ["overfitting"],
        "answer_terms": ["regularization", "validation", "simpler"],
    },
]

CSV_FIELDS = [
    "question",
    "retrieved_passages",
    "retrieval_coverage",
    "answer_coverage",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "answer",
    "used_passage_fallback",
    "sources",
]


def coverage(text, expected_terms):
    """Simple case-insensitive keyword coverage, from 0 to 1."""
    if not expected_terms:
        return 1.0, []

    text = text.casefold()
    found = [
        term for term in expected_terms
        if term.casefold() in text
    ]

    return len(found) / len(expected_terms), found


def save_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def save_json(report, path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)


def retrieval_benchmark(explorer, repeats=5):
    """Compare the four retrieval modes on the existing RAG benchmark questions."""
    questions = [test["question"] for test in TESTS]
    for question in questions:
        explorer.compare(question, RECALL_K)

    seconds = {algorithm: [] for algorithm in ALGORITHMS}
    recall = []
    for _ in range(repeats):
        for question in questions:
            result = explorer.compare(question, RECALL_K)
            for algorithm, metrics in result["algorithms"].items():
                seconds[algorithm].append(metrics["ms"] / 1000)
            if result["recall_at_10"] is not None:
                recall.append(result["recall_at_10"])

    return {
        "document": explorer.document["name"],
        "passages": len(explorer.document["chunks"]),
        "questions": len(questions),
        "runs_per_algorithm": len(questions) * repeats,
        "top_k": RECALL_K,
        "mean_hnsw_recall_at_10": mean(recall) if recall else None,
        "algorithms": {
            algorithm: {"mean_ms": mean(times) * 1000, "p95_ms": percentile(times, 95)}
            for algorithm, times in seconds.items()
        },
    }


def main(argv=None):
    parser = ArgumentParser(description="Benchmark MiniVecDB retrieval and RAG.")
    parser.add_argument("--search-only", action="store_true", help="Compare all four retrieval modes without generation.")
    if parser.parse_args(argv).search_only:
        print(json.dumps(retrieval_benchmark(Playground(MiniVecDBRAG())), indent=2))
        return 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path = RESULTS_DIR / f"rag_benchmark_{run_id}.csv"
    json_path = RESULTS_DIR / f"rag_summary_{run_id}.json"

    print("=" * 64)
    print("MINIVEDB RAG BENCHMARK")
    print("=" * 64)
    print(f"Questions: {len(TESTS)}")
    print("Metrics: retrieval coverage, answer coverage and latency")
    print("Note: keyword coverage is not semantic accuracy.")

    rag = None
    rows = []

    try:
        # Startup and indexing time are intentionally excluded from
        # per-question retrieval and generation latency.
        rag = MiniVecDBRAG()
        question_reader()  # Exclude model loading from per-question timings.

        for number, test in enumerate(TESTS, start=1):
            question = test["question"]

            print("\n" + "-" * 64)
            print(f"[{number}/{len(TESTS)}] {question}")

            row = {
                "question": question,
                "retrieved_passages": 0,
                "retrieval_coverage": 0.0,
                "answer_coverage": 0.0,
                "retrieval_latency_ms": 0.0,
                "generation_latency_ms": 0.0,
                "answer": "",
                "used_passage_fallback": False,
                "sources": "",
            }

            try:
                # 1. Measure retrieval.
                start = time.perf_counter()
                results = rag.retrieve(question)
                retrieval_ms = (
                    time.perf_counter() - start
                ) * 1000

                row["retrieval_latency_ms"] = round(
                    retrieval_ms, 2
                )
                row["retrieved_passages"] = len(results)

                retrieved_text = " ".join(
                    result.get("metadata", {}).get("text", "")
                    for result in results
                )

                retrieval_score, retrieval_found = coverage(
                    retrieved_text,
                    test["retrieval_terms"],
                )
                row["retrieval_coverage"] = round(
                    retrieval_score, 3
                )

                start = time.perf_counter()
                result = rag.generate(question, results)
                generation_ms = (time.perf_counter() - start) * 1000

                row["generation_latency_ms"] = round(generation_ms, 2)
                row["answer"] = result["answer"]
                row["sources"] = "; ".join(result["sources"])
                row["used_passage_fallback"] = bool(result["passages"])
                answer_score, answer_found = coverage(result["answer"], test["answer_terms"])
                row["answer_coverage"] = round(answer_score, 3)

                print(f"Answer: {result['answer']}")
                print(f"Answer keyword coverage: {answer_score:.1%} (found: {answer_found})")
                print(f"Generation latency: {generation_ms:.2f} ms")
                print(
                    "Retrieval keyword coverage: "
                    f"{retrieval_score * 100:.1f}% "
                    f"(found: {retrieval_found})"
                )
                print(
                    f"Retrieved passages: {len(results)}"
                )
                print(
                    f"Retrieval latency: {retrieval_ms:.2f} ms"
                )
                print(f"Sources: {row['sources'] or 'None'}")

            except Exception as error:
                print(f"Test failed: {error}")
                row["answer"] = f"ERROR: {error}"

            # Keep a record even if an individual test fails.
            rows.append(row)

    except Exception as error:
        print(f"\nBenchmark startup failed: {error}")

    finally:
        if rag is not None:
            rag.close()

    if not rows:
        print("\nNo test results produced.")
        return 1

    # Only count successful retrieval/answer operations in latency
    # averages. A zero time from a skipped generation is not a
    # genuine measurement.
    retrieval_times = [
        row["retrieval_latency_ms"]
        for row in rows
        if not row["answer"].startswith("ERROR:")
    ]
    generation_times = [
        row["generation_latency_ms"]
        for row in rows
        if row["generation_latency_ms"] > 0
    ]

    retrieval_scores = [
        row["retrieval_coverage"] for row in rows
    ]
    answer_scores = [
        row["answer_coverage"]
        for row in rows
        if row["generation_latency_ms"] > 0
    ]

    summary = {
        "run_id": run_id,
        "questions_total": len(TESTS),
        "questions_recorded": len(rows),
        "passage_fallbacks": sum(row["used_passage_fallback"] for row in rows),
        "mean_retrieval_keyword_coverage": round(
            mean(retrieval_scores) * 100, 2
        ),
        "mean_answer_keyword_coverage": (
            round(mean(answer_scores) * 100, 2)
            if answer_scores else None
        ),
        "mean_retrieval_latency_ms": (
            round(mean(retrieval_times), 2)
            if retrieval_times else None
        ),
        "mean_generation_latency_ms": (
            round(mean(generation_times), 2)
            if generation_times else None
        ),
        "metrics_note": (
            "Keyword coverage is a diagnostic, not a semantic "
            "accuracy, factuality, or correctness score."
        ),
        "csv_file": str(csv_path.relative_to(ROOT)),
    }

    save_csv(rows, csv_path)
    save_json(summary, json_path)

    print("\n" + "=" * 64)
    print("BENCHMARK SUMMARY")
    print("=" * 64)
    print(f"Questions recorded: {len(rows)}/{len(TESTS)}")
    print(
        "Mean retrieval keyword coverage: "
        f"{summary['mean_retrieval_keyword_coverage']:.1f}%"
    )

    answer_coverage = summary["mean_answer_keyword_coverage"]
    print(
        "Mean answer keyword coverage: "
        f"{answer_coverage:.1f}%"
        if answer_coverage is not None
        else "Mean answer keyword coverage: unavailable"
    )

    retrieval_latency = summary["mean_retrieval_latency_ms"]
    print(
        f"Mean retrieval latency: {retrieval_latency:.2f} ms"
        if retrieval_latency is not None
        else "Mean retrieval latency: unavailable"
    )

    generation_latency = summary["mean_generation_latency_ms"]
    print(
        f"Mean generation latency: {generation_latency:.2f} ms"
        if generation_latency is not None
        else "Mean generation latency: unavailable"
    )

    print("\nSaved detailed results:", csv_path)
    print("Saved summary report:", json_path)
    print(f"Passage fallbacks: {summary['passage_fallbacks']}")
    return int(any(row["answer"].startswith("ERROR:") for row in rows))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
