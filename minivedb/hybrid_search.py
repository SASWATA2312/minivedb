class HybridSearch:
    """
    Combines vector similarity search and keyword search
    using Weighted Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, vector_store, text_search):
        self.vector_store = vector_store
        self.text_search = text_search

    def search(
        self,
        query_text,
        query_vector,
        k=5,
        vector_weight=0.5,
        rank_constant=60,
    ):
        """
        Search using both semantic similarity and keywords.

        vector_weight:
            1.0 = vector search only
            0.0 = keyword search only
            0.5 = equal weight

        Returns the top k combined results.
        """

        if not isinstance(query_text, str):
            raise TypeError("Query text must be a string.")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        if not isinstance(vector_weight, (int, float)):
            raise TypeError("vector_weight must be a number.")

        if not 0.0 <= vector_weight <= 1.0:
            raise ValueError("vector_weight must be between 0 and 1.")

        if (
            not isinstance(rank_constant, int)
            or isinstance(rank_constant, bool)
            or rank_constant < 0
        ):
            raise ValueError("rank_constant must be a non-negative integer.")

        vector_results = self.vector_store.search(query_vector, k=k) if vector_weight else []
        keyword_results = (
            self.text_search.search(query_text, limit=k) if vector_weight < 1 else []
        )

        # 2. Store the results using their document IDs.
        combined = {}

        # 3. Add vector-search rankings.
        for rank, result in enumerate(vector_results, start=1):
            document_id = result["id"]

            combined[document_id] = {
                "id": document_id,
                "score": 0.0,
                "vector_score": result["score"],
                "keyword_score": None,
                "metadata": result.get("metadata"),
                "text": None,
            }

            combined[document_id]["score"] += (
                vector_weight / (rank_constant + rank)
            )

        # 4. Add keyword-search rankings.
        for rank, result in enumerate(keyword_results, start=1):
            document_id = result["id"]

            if document_id not in combined:
                combined[document_id] = {
                    "id": document_id,
                    "score": 0.0,
                    "vector_score": None,
                    "keyword_score": result["score"],
                    "metadata": None,
                    "text": result["text"],
                }
            else:
                combined[document_id]["keyword_score"] = result["score"]
                combined[document_id]["text"] = result["text"]

            combined[document_id]["score"] += (
                (1.0 - vector_weight) / (rank_constant + rank)
            )

        # 5. Sort by the combined score, highest first.
        ranked_results = sorted(
            combined.values(),
            key=lambda item: (-item["score"], item["id"]),
        )

        return ranked_results[:k]
