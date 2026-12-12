
import math
import random


class HNSW:
    """
    A standalone HNSW approximate nearest-neighbor index.

    Supports:
    - Vector insertion
    - Hierarchical graph construction
    - Cosine similarity
    - Greedy graph traversal
    - Approximate Top-K search
    """

    def __init__(
        self,
        dimension: int,
        M: int = 8,
        ef_construction: int = 100,
        seed: int | None = None,
    ):
        if (
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or dimension <= 0
        ):
            raise ValueError("Dimension must be a positive integer.")

        if not isinstance(M, int) or isinstance(M, bool) or M < 2:
            raise ValueError("M must be an integer >= 2.")

        if (
            not isinstance(ef_construction, int)
            or isinstance(ef_construction, bool)
            or ef_construction < M
        ):
            raise ValueError("ef_construction must be an integer >= M.")

        self.dimension = dimension
        self.M = M
        self.M0 = 2 * M
        self.ef_construction = ef_construction

        self.vectors = {}
        # graph[node_id][level] = list of neighboring node IDs
        self.graph = {}
        self.levels = {}

        self.entry_point = None
        self.max_level = -1

        self._rng = random.Random(seed)

    def _validate_vector(self, vector):
        if not isinstance(vector, (list, tuple)):
            raise TypeError("Vector must be a list or tuple.")

        if len(vector) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"got {len(vector)}."
            )

        result = []

        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Vector values must be numeric.")

            value = float(value)

            if not math.isfinite(value):
                raise ValueError("Vector values must be finite.")

            result.append(value)

        return result

    @staticmethod
    def cosine_similarity(a, b):
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def _similarity(self, node_id, query):
        return self.cosine_similarity(self.vectors[node_id], query)

    def _random_level(self):
        level = 0

        while self._rng.random() < (1.0 / self.M):
            level += 1

        return level

    def _greedy_search(self, query, entry_id, level):
        """Move to a more similar neighbor while one can be found."""

        current = entry_id
        current_score = self._similarity(current, query)
        improved = True

        while improved:
            improved = False

            neighbors = self.graph[current].get(level, [])

            for neighbor in neighbors:
                score = self._similarity(neighbor, query)

                if score > current_score:
                    current = neighbor
                    current_score = score
                    improved = True

        return current

    def _search_layer(self, query, entry_ids, ef, level):
        """Explore a graph layer and return its best ef candidates."""

        visited = set()
        candidates = []
        results = []

        for node_id in entry_ids:
            if node_id not in visited:
                visited.add(node_id)
                score = self._similarity(node_id, query)

                candidates.append((score, node_id))
                results.append((score, node_id))

        while candidates:
            # Explore the best remaining candidate.
            candidates.sort(key=lambda item: item[0], reverse=True)
            current_score, current = candidates.pop(0)

            results.sort(key=lambda item: item[0], reverse=True)

            # Stop when the next candidate cannot improve our result set.
            if len(results) >= ef and current_score < results[-1][0]:
                break

            for neighbor in self.graph[current].get(level, []):
                if neighbor in visited:
                    continue

                visited.add(neighbor)
                score = self._similarity(neighbor, query)

                if len(results) < ef or score > results[-1][0]:
                    candidates.append((score, neighbor))
                    results.append((score, neighbor))
                    results.sort(key=lambda item: item[0], reverse=True)

                    if len(results) > ef:
                        results.pop()

        results.sort(key=lambda item: item[0], reverse=True)
        return results[:ef]

    def _select_neighbors(self, node_id, candidates, limit):
        """Select the most similar candidates as graph neighbors."""

        unique = {}

        for score, candidate_id in candidates:
            if candidate_id != node_id:
                unique[candidate_id] = score

        ranked = sorted(
            unique.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [candidate_id for candidate_id, _ in ranked[:limit]]

    def _connect(self, node_id, neighbors, level):
        """Create bidirectional connections and prune overfull lists."""

        for neighbor_id in neighbors:
            self.graph[node_id][level].append(neighbor_id)
            self.graph[neighbor_id][level].append(node_id)

            limit = self.M0 if level == 0 else self.M

            if len(self.graph[neighbor_id][level]) > limit:
                candidates = [
                    (
                        self._similarity(other_id,
                                         self.vectors[neighbor_id]),
                        other_id,
                    )
                    for other_id in self.graph[neighbor_id][level]
                    if other_id != neighbor_id
                ]

                self.graph[neighbor_id][level] = self._select_neighbors(
                    neighbor_id,
                    candidates,
                    limit,
                )

    def add(self, vector_id, vector):
        """Insert a vector into the hierarchical graph."""

        if not isinstance(vector_id, str) or not vector_id.strip():
            raise ValueError("Vector ID must be a non-empty string.")

        if vector_id in self.vectors:
            raise ValueError(f"Vector ID '{vector_id}' already exists.")

        vector = self._validate_vector(vector)
        level = self._random_level()

        self.vectors[vector_id] = vector
        self.levels[vector_id] = level
        self.graph[vector_id] = {
            layer: [] for layer in range(level + 1)
        }

        # The first vector becomes the entry point.
        if self.entry_point is None:
            self.entry_point = vector_id
            self.max_level = level
            return

        entry = self.entry_point

        # Descend from the highest layer to the new node's layer.
        for layer in range(self.max_level, level, -1):
            entry = self._greedy_search(vector, entry, layer)

        # Find and connect neighbors at each shared layer.
        for layer in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(
                vector,
                [entry],
                self.ef_construction,
                layer,
            )

            limit = self.M0 if layer == 0 else self.M
            neighbors = self._select_neighbors(
                vector_id,
                candidates,
                limit,
            )

            self._connect(vector_id, neighbors, layer)

            if candidates:
                entry = candidates[0][1]

        # A node above the previous maximum becomes the new entry point.
        if level > self.max_level:
            self.entry_point = vector_id
            self.max_level = level

    def search(self, query_vector, k=5, ef_search=None):
        """
        Return approximate nearest neighbors ordered by cosine similarity.

        ef_search controls how many candidates are explored.
        Larger values generally improve recall at the cost of speed.
        """

        query = self._validate_vector(query_vector)

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        if ef_search is None:
            ef_search = max(50, k)

        if (
            not isinstance(ef_search, int)
            or isinstance(ef_search, bool)
            or ef_search <= 0
        ):
            raise ValueError("ef_search must be a positive integer.")

        if self.entry_point is None:
            return []

        # Navigate upper layers to find a promising starting node.
        entry = self.entry_point

        for layer in range(self.max_level, 0, -1):
            entry = self._greedy_search(query, entry, layer)

        # Explore the base layer more thoroughly.
        candidates = self._search_layer(
            query,
            [entry],
            max(k, ef_search),
            0,
        )

        return [
            {
                "id": node_id,
                "score": score,
            }
            for score, node_id in candidates[:k]
        ]

    def count(self):
        """Return the number of indexed vectors."""
        return len(self.vectors)
