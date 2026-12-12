from minivedb import VectorStore


def test_embedding_search(embedder):
    texts = [
        "Overfitting happens when a model learns the training data too closely.",
        "Underfitting happens when a model is too simple to learn patterns.",
        "Database indexing helps retrieve records efficiently.",
    ]
    store = VectorStore(384)
    for index, (text, vector) in enumerate(zip(texts, embedder.encode(texts), strict=True)):
        store.add(str(index), vector.tolist(), {"text": text})

    query = embedder.encode("Why does a machine learning model overfit?")[0]
    assert store.search(query.tolist(), k=1)[0]["metadata"]["text"] == texts[0]

