
from typing import Any


class MetadataFilter:
    """Filter stored records using metadata conditions."""

    @staticmethod
    def matches(
        metadata: dict[str, Any],
        filters: dict[str, Any],
    ) -> bool:
        """Return True if every filter matches the metadata."""

        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

        if not isinstance(filters, dict):
            raise TypeError("Filters must be a dictionary.")

        return all(
            metadata.get(key) == value
            for key, value in filters.items()
        )

    @classmethod
    def filter_records(
        cls,
        records: list[dict[str, Any]],
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return records whose metadata matches every filter."""

        if not isinstance(filters, dict):
            raise TypeError("Filters must be a dictionary.")

        return [
            record
            for record in records
            if cls.matches(record.get("metadata", {}), filters)
        ]
