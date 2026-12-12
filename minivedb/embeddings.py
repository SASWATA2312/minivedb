
from pathlib import Path

import numpy as np
import onnxruntime as ort
from minivedb.model_files import load_tokenizer, model_source


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "all-MiniLM-L6-v2"
MODEL_PATH = MODEL_DIR / "onnx" / "model_quint8_avx2.onnx"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
EMBEDDING_DIM = 384


class EmbeddingModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            model_source("all-MiniLM-L6-v2/onnx/model_quint8_avx2.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self._uses_token_types = any(
            item.name == "token_type_ids" for item in self.session.get_inputs()
        )
        self.tokenizer = load_tokenizer("all-MiniLM-L6-v2/tokenizer.json")
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def encode(self, texts, batch_size=8):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(texts, str):
            texts = [texts]

        results = np.empty((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = self.tokenizer.encode_batch(batch)

            inputs = {
                "input_ids": np.array(
                    [item.ids for item in encoded], dtype=np.int64
                ),
                "attention_mask": np.array(
                    [item.attention_mask for item in encoded],
                    dtype=np.int64,
                ),
            }

            if self._uses_token_types:
                inputs["token_type_ids"] = np.array(
                    [item.type_ids for item in encoded], dtype=np.int64
                )

            token_vectors = self.session.run(None, inputs)[0]
            mask = inputs["attention_mask"].astype(np.float32)[..., None]

            sentence_vectors = (
                (token_vectors * mask).sum(axis=1)
                / np.maximum(mask.sum(axis=1), 1e-9)
            )

            norms = np.linalg.norm(sentence_vectors, axis=1, keepdims=True)
            sentence_vectors /= np.maximum(norms, 1e-12)
            results[start:start + len(batch)] = sentence_vectors

        return results


if __name__ == "__main__":
    model = EmbeddingModel()
    vectors = model.encode([
        "A cat sits on a sofa.",
        "A kitten rests on a couch.",
        "Vector databases retrieve relevant documents.",
    ])

    print("Embedding test successful!")
    print("Shape:", vectors.shape)
    print("Dimensions:", vectors.shape[1])
    print("Finite values:", np.isfinite(vectors).all())

