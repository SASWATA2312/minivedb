import pytest


@pytest.fixture(scope="session")
def embedder():
    pytest.importorskip("numpy")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from minivedb.embeddings import MODEL_PATH, TOKENIZER_PATH, EmbeddingModel

    if not MODEL_PATH.is_file() or not TOKENIZER_PATH.is_file():
        pytest.skip("Local MiniLM model and tokenizer are required.")
    return EmbeddingModel()

