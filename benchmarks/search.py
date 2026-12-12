import argparse
import random
import time
import math
from statistics import median

from minivedb.vector_store import VectorStore
from minivedb.hnsw import HNSW


def percentile(values, percent):
    """Return the nearest-rank percentile in milliseconds."""
    ordered = sorted(values)
    index = max(0, math.ceil(percent / 100 * len(ordered)) - 1)
    return ordered[index] * 1000


def run_benchmark(
    number_of_vectors=1000,
    dimension=32,
    k=10,
    number_of_queries=100,
):
    for name, value in (
        ("number_of_vectors", number_of_vectors),
        ("dimension", dimension),
        ("k", k),
        ("number_of_queries", number_of_queries),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    rng = random.Random(42)

    exact_db = VectorStore(dimension=dimension)
    hnsw_index = HNSW(
        dimension=dimension,
        M=8,
        ef_construction=100,
        seed=42,
    )

    print("Building indexes...")

    # Insert identical vectors into both systems.
    for i in range(number_of_vectors):
        vector = [rng.uniform(-1, 1) for _ in range(dimension)]
        vector_id = f"v{i}"

        exact_db.add(vector_id, vector)
        hnsw_index.add(vector_id, vector)

    # Generate queries after building the indexes.
    queries = [
        [rng.uniform(-1, 1) for _ in range(dimension)]
        for _ in range(number_of_queries + 5)
    ]

    # Warm-up: these queries are not included in measurements.
    for query in queries[:5]:
        exact_db.search(query, k=k)
        hnsw_index.search(query, k=k, ef_search=50)

    exact_times = []
    hnsw_times = []
    recall_scores = []

    for query in queries[5:]:
        # Exact search provides the ground truth.
        start = time.perf_counter()
        exact_results = exact_db.search(query, k=k)
        exact_times.append(time.perf_counter() - start)

        # HNSW approximate search.
        start = time.perf_counter()
        hnsw_results = hnsw_index.search(
            query,
            k=k,
            ef_search=100,
        )
        hnsw_times.append(time.perf_counter() - start)

        exact_ids = {item["id"] for item in exact_results}
        hnsw_ids = {item["id"] for item in hnsw_results}

        recall = (
            len(exact_ids & hnsw_ids) / len(exact_ids)
            if exact_ids
            else 1.0
        )
        recall_scores.append(recall)

    exact_avg = sum(exact_times) / len(exact_times) * 1000
    hnsw_avg = sum(hnsw_times) / len(hnsw_times) * 1000

    exact_median = median(exact_times) * 1000
    hnsw_median = median(hnsw_times) * 1000

    exact_p95 = percentile(exact_times, 95)
    hnsw_p95 = percentile(hnsw_times, 95)

    average_recall = sum(recall_scores) / len(recall_scores)

    print("\n--- MiniVecDB Benchmark ---")
    print(f"Vectors: {number_of_vectors}")
    print(f"Dimensions: {dimension}")
    print(f"Top-K: {k}")
    print(f"Measured queries: {number_of_queries}")
    print("HNSW ef_search: 100")

    print("\nAverage latency:")
    print(f"Exact: {exact_avg:.3f} ms")
    print(f"HNSW:  {hnsw_avg:.3f} ms")

    print("\nMedian latency:")
    print(f"Exact: {exact_median:.3f} ms")
    print(f"HNSW:  {hnsw_median:.3f} ms")

    print("\n95th-percentile latency:")
    print(f"Exact: {exact_p95:.3f} ms")
    print(f"HNSW:  {hnsw_p95:.3f} ms")

    print(f"\nAverage Recall@{k}: {average_recall:.2%}")

    if hnsw_avg > 0:
        print(f"Average-latency speedup: {exact_avg / hnsw_avg:.2f}x")


def main():
    parser = argparse.ArgumentParser(description="Benchmark exact cosine search and HNSW.")
    parser.add_argument("--vectors", type=int, nargs="+", default=[1000, 5000])
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()

    for count in args.vectors:
        try:
            run_benchmark(count, args.dimension, args.top_k, args.queries)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
