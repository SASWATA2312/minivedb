
import re
from collections import defaultdict


class TextSearch:
    """
    Lightweight full-text search using an inverted index.

    Maps each word to the documents that contain it.
    """

    def __init__(self):
        self.documents = {}
        self.inverted_index = defaultdict(set)

    @staticmethod
    def _tokenize(text):
        """Convert text into lowercase word tokens."""
        if not isinstance(text, str):
            raise TypeError("Document text must be a string.")

        return re.findall(r"\b\w+\b", text.lower())

    def add(self, document_id, text):
        """Add a document to the index."""
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID must be a non-empty string.")

        if document_id in self.documents:
            raise ValueError(f"Document '{document_id}' already exists.")

        tokens = self._tokenize(text)
        self.documents[document_id] = text

        for token in set(tokens):
            self.inverted_index[token].add(document_id)

    def delete(self, document_id):
        """Remove a document and its index entries."""
        if document_id not in self.documents:
            return False

        tokens = set(self._tokenize(self.documents[document_id]))

        for token in tokens:
            self.inverted_index[token].discard(document_id)

            if not self.inverted_index[token]:
                del self.inverted_index[token]

        del self.documents[document_id]
        return True

    def search(self, query, limit=10):
        """
        Search documents by keyword overlap.

        Results are ranked by the number of query terms matched.
        """
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("Limit must be a positive integer.")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = defaultdict(int)

        for token in set(query_tokens):
            for document_id in self.inverted_index.get(token, set()):
                scores[document_id] += 1

        ranked_ids = sorted(
            scores,
            key=lambda doc_id: (-scores[doc_id], doc_id),
        )

        return [
            {
                "id": document_id,
                "score": scores[document_id],
                "text": self.documents[document_id],
            }
            for document_id in ranked_ids[:limit]
        ]

    def count(self):
        """Return the number of indexed documents."""
        return len(self.documents)
