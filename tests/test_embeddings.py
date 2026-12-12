import pytest


def test_embeddings(embedder):
    import numpy as np

    texts = ["A cat is sitting on a sofa.", "A kitten is resting on a couch.", "Database indexing."]
    vectors = embedder.encode(texts, batch_size=2)
    assert vectors.shape == (3, 384)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert embedder.encode([]).shape == (0, 384)
    with pytest.raises(ValueError, match="batch_size"):
        embedder.encode(texts, batch_size=0)

