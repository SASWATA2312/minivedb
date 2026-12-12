from __future__ import annotations

import heapq
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Iterator


class VectorStore:
    """
    MiniVecDB's initial in-memory vector storage engine.

    Supports:
    - Insert vectors
    - Retrieve vectors by ID
    - Update vectors
    - Delete vectors
    - Store metadata
    - Validate vector dimensions and values
    - Save/load a lightweight SQLite-backed snapshot.
    """

    def __init__(self, dimension: int, db_path: str | Path | None = None):
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
            raise ValueError("Dimension must be a positive integer.")

        self.dimension = dimension
        self.db_path: Path | None = Path(db_path) if db_path is not None else None
        self._vectors: dict[str, list[float]] = {}
        self._magnitudes: dict[str, float] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._store_metadata: dict[str, Any] = {}

        if self.db_path is not None:
            self.load()

    def set_persistence_state(self, **kwargs: Any) -> None:
        """Set extra SQLite metadata to persist alongside vectors."""
        if "dimension" in kwargs:
            raise ValueError("'dimension' is reserved for the vector store.")
        self._store_metadata.update(kwargs)

    def get_persistence_state(self, key: str, default: Any = None) -> Any:
        """Return extra SQLite metadata persisted with the vector store."""
        return self._store_metadata.get(str(key), default)

    @staticmethod
    def _normalize_metadata(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, dict):
            return {
                str(key): VectorStore._normalize_metadata(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [VectorStore._normalize_metadata(item) for item in value]

        if isinstance(value, set):
            return sorted(
                (VectorStore._normalize_metadata(item) for item in value), key=repr
            )

        if hasattr(value, "isoformat"):
            return value.isoformat()

        return str(value)

    @staticmethod
    def _decode_vector(raw_value: str) -> list[float]:
        try:
            payload = json.loads(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Persisted vector payload is not valid JSON.") from exc

        if not isinstance(payload, list):
            raise ValueError("Persisted vector payload must be a JSON list.")

        decoded: list[float] = []
        for value in payload:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Persisted vector payload contains non-numeric values.")

            value = float(value)
            if not math.isfinite(value):
                raise ValueError("Persisted vector payload contains non-finite values.")

            decoded.append(value)

        return decoded

    @staticmethod
    def _resolve_db_path(path: str | Path | None) -> Path:
        if path is None:
            raise ValueError("A database path is required.")

        return Path(path)

    def _connect(self, path: Path) -> sqlite3.Connection:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path))
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    def _validate_vector(self, vector: list[float]) -> list[float]:
        if not isinstance(vector, (list, tuple)):
            raise TypeError("Vector must be a list or tuple of numbers.")

        if len(vector) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, got {len(vector)}."
            )

        validated = []

        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Vector values must be numeric.")

            value = float(value)

            if not math.isfinite(value):
                raise ValueError("Vector values must be finite numbers.")

            validated.append(value)

        return validated

    def add(
        self,
        vector_id: str,
        vector: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert a new vector with a unique ID and optional metadata."""

        if not isinstance(vector_id, str) or not vector_id.strip():
            raise ValueError("Vector ID must be a non-empty string.")

        if vector_id in self._vectors:
            raise ValueError(f"Vector ID '{vector_id}' already exists.")

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

        validated_vector = self._validate_vector(vector)

        self._vectors[vector_id] = validated_vector
        self._magnitudes[vector_id] = self._magnitude(validated_vector)
        self._metadata[vector_id] = dict(metadata) if metadata is not None else {}

    def get(self, vector_id: str) -> dict[str, Any] | None:
        """Retrieve a vector and its metadata by ID."""

        if vector_id not in self._vectors:
            return None

        return {
            "id": vector_id,
            "vector": self._vectors[vector_id].copy(),
            "metadata": self._metadata[vector_id].copy(),
        }

    def update(
        self,
        vector_id: str,
        vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Update an existing vector and/or its metadata."""

        if vector_id not in self._vectors:
            return False

        validated_vector = (
            self._validate_vector(vector) if vector is not None else None
        )

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

        if validated_vector is not None:
            self._vectors[vector_id] = validated_vector
            self._magnitudes[vector_id] = self._magnitude(validated_vector)

        if metadata is not None:
            self._metadata[vector_id] = dict(metadata)

        return True

    def delete(self, vector_id: str) -> bool:
        """Delete a vector and its metadata."""

        if vector_id not in self._vectors:
            return False

        del self._vectors[vector_id]
        del self._magnitudes[vector_id]
        del self._metadata[vector_id]
        return True

    def clear(self) -> None:
        """Remove all vectors from memory and the configured persistence file."""
        previous = self._vectors, self._magnitudes, self._metadata
        self._vectors, self._magnitudes, self._metadata = {}, {}, {}
        try:
            if self.db_path is not None and self.db_path.exists():
                self.save()
        except Exception:
            self._vectors, self._magnitudes, self._metadata = previous
            raise

    def __len__(self) -> int:
        return self.count()

    def __contains__(self, vector_id: object) -> bool:
        return isinstance(vector_id, str) and vector_id in self._vectors

    def count(self) -> int:
        """Return the number of stored vectors."""
        return len(self._vectors)

    def get_metadata(self, vector_id: str) -> dict[str, Any] | None:
        """Retrieve metadata by vector ID."""

        metadata = self._metadata.get(vector_id)

        return metadata.copy() if metadata is not None else None

    def iter_records(self) -> Iterator[dict[str, Any]]:
        """Yield the stored records in a copy-safe format."""
        for vector_id in sorted(self._vectors):
            yield {
                "id": vector_id,
                "vector": self._vectors[vector_id].copy(),
                "metadata": self._metadata[vector_id].copy(),
            }

    def save(self, path: str | Path | None = None) -> Path:
        """Persist the current vectors and metadata to an SQLite database."""
        target_path = self._resolve_db_path(path if path is not None else self.db_path)
        try:
            connection = self._connect(target_path)
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to open '{target_path}': {exc}") from exc

        try:
            connection.execute("BEGIN")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_store (
                    vector_id TEXT PRIMARY KEY,
                    dimension INTEGER NOT NULL,
                    vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS store_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

            connection.execute("DELETE FROM vector_store")
            connection.execute("DELETE FROM store_metadata")
            connection.execute(
                "INSERT INTO store_metadata(key, value) VALUES ('dimension', ?)",
                (str(self.dimension),),
            )

            connection.executemany(
                "INSERT INTO store_metadata(key, value) VALUES (?, ?)",
                (
                    (key, json.dumps(self._normalize_metadata(value), allow_nan=False))
                    for key, value in self._store_metadata.items()
                ),
            )
            for vector_id, vector in self._vectors.items():
                metadata = self._normalize_metadata(self._metadata.get(vector_id, {}))
                try:
                    vector_json = json.dumps(
                        vector,
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                    )
                    metadata_json = json.dumps(
                        metadata,
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Vector or metadata for ID '{vector_id}' is not JSON-serializable."
                    ) from exc

                connection.execute(
                    """
                    INSERT INTO vector_store (vector_id, dimension, vector_json, metadata_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        vector_id,
                        self.dimension,
                        vector_json,
                        metadata_json,
                    ),
                )

            connection.commit()
        except (sqlite3.Error, ValueError) as exc:
            connection.rollback()
            if isinstance(exc, sqlite3.Error):
                raise RuntimeError(
                    f"Failed to save vectors to '{target_path}': {exc}"
                ) from exc
            raise
        finally:
            connection.close()

        self.db_path = target_path
        return target_path

    def load(self, path: str | Path | None = None, *, reset: bool = True) -> bool:
        """Load persisted vectors and metadata from SQLite.

        Return False when no snapshot exists. Validate all data before replacing
        the current in-memory records.
        """
        target_path = self._resolve_db_path(path if path is not None else self.db_path)

        if not target_path.exists():
            return False

        snapshot_uri = f"{target_path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(snapshot_uri, uri=True)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("BEGIN")
            has_vectors = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='vector_store'"
            ).fetchone()
            has_meta = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='store_metadata'"
            ).fetchone()

            if has_vectors is None and has_meta is None:
                return False
            if has_vectors is None or has_meta is None:
                raise ValueError("Persisted store is missing a required table.")

            row = connection.execute(
                "SELECT value FROM store_metadata WHERE key='dimension'"
            ).fetchone()
            if row is None:
                raise ValueError("Persisted store is missing the dimension record.")

            try:
                stored_dimension = int(str(row["value"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Persisted store has an invalid dimension record."
                ) from exc

            if stored_dimension != self.dimension:
                raise ValueError(
                    f"Stored vectors have dimension {stored_dimension}, expected {self.dimension}."
                )

            rows = connection.execute(
                "SELECT vector_id, dimension, vector_json, metadata_json "
                "FROM vector_store ORDER BY vector_id"
            )
            vectors = {}
            magnitudes = {}
            metadata_by_id = {}
            for row in rows:
                vector_id = row["vector_id"]
                if not isinstance(vector_id, str) or not vector_id.strip():
                    raise ValueError("Persisted vector IDs must be non-empty strings.")
                if vector_id in vectors:
                    raise ValueError(f"Duplicate vector ID '{vector_id}' found in the store.")

                vector = self._decode_vector(row["vector_json"])
                if row["dimension"] != self.dimension or len(vector) != self.dimension:
                    raise ValueError(
                        f"Stored vector '{vector_id}' does not match dimension {self.dimension}."
                    )

                metadata_payload = row["metadata_json"]
                try:
                    metadata = json.loads(metadata_payload)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Stored metadata for '{vector_id}' is not valid JSON."
                    ) from exc

                if not isinstance(metadata, dict):
                    raise ValueError(
                        f"Stored metadata for '{vector_id}' must be a JSON object."
                    )

                vectors[vector_id] = vector
                magnitudes[vector_id] = self._magnitude(vector)
                metadata_by_id[vector_id] = metadata

            state = {
                row["key"]: json.loads(row["value"])
                for row in connection.execute(
                    "SELECT key, value FROM store_metadata WHERE key != 'dimension'"
                )
            }
            if reset:
                self._vectors = vectors
                self._magnitudes = magnitudes
                self._metadata = metadata_by_id
                self._store_metadata = state
            else:
                self._vectors.update(vectors)
                self._magnitudes.update(magnitudes)
                self._metadata.update(metadata_by_id)
                self._store_metadata.update(state)
            self.db_path = target_path
            return True
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(f"Failed to load vectors from '{target_path}': {exc}") from exc
        finally:
            connection.close()

    def cosine_similarity(
        self,
        vector_a: list[float],
        vector_b: list[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""

        a = self._validate_vector(vector_a)
        b = self._validate_vector(vector_b)

        return self._cosine(a, b, self._magnitude(a), self._magnitude(b))

    @staticmethod
    def _magnitude(vector: list[float]) -> float:
        return math.sqrt(sum(value * value for value in vector))

    @classmethod
    def _cosine(
        cls, a: list[float], b: list[float], magnitude_a: float, magnitude_b: float
    ) -> float:
        denominator = magnitude_a * magnitude_b
        if denominator and math.isfinite(denominator):
            return sum(x * y for x, y in zip(a, b)) / denominator

        # Rescale when the ordinary norm calculation overflows or underflows.
        scale_a = max(map(abs, a))
        scale_b = max(map(abs, b))
        if not scale_a or not scale_b:
            return 0.0
        a = [value / scale_a for value in a]
        b = [value / scale_b for value in b]
        return sum(x * y for x, y in zip(a, b)) / (cls._magnitude(a) * cls._magnitude(b))

    def search(
        self,
        query_vector: list[float],
        k: int = 3,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the top-k most similar vectors, optionally filtered by metadata."""

        query = self._validate_vector(query_vector)

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        if filters is not None and not isinstance(filters, dict):
            raise TypeError("Filters must be a dictionary.")

        query_magnitude = self._magnitude(query)
        conditions = tuple(filters.items()) if filters else ()
        scores = (
            (
                vector_id,
                self._cosine(query, vector, query_magnitude, self._magnitudes[vector_id]),
            )
            for vector_id, vector in self._vectors.items()
            if not conditions
            or all(self._metadata[vector_id].get(key) == value for key, value in conditions)
        )
        return [
            {
                "id": vector_id,
                "score": score,
                "metadata": self._metadata[vector_id].copy(),
            }
            for vector_id, score in heapq.nlargest(k, scores, key=lambda item: item[1])
        ]
