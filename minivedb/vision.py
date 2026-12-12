"""CPU inference for the quantized SmolVLM 256M ONNX export."""

from functools import lru_cache

import numpy as np
import onnxruntime as ort
from PIL import Image
from minivedb.model_files import load_tokenizer, model_source


MODEL = "SmolVLM-256M-Instruct"
IMAGE_SIZE = 512
IMAGE_TOKENS = 64
MAX_NEW_TOKENS = 40


class VisionModel:
    def __init__(self):
        self.tokenizer = load_tokenizer(f"{MODEL}/tokenizer.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1

        def session(name):
            model = model_source(f"{MODEL}/onnx/{name}.onnx")
            return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

        self.encoder = session("vision_encoder_q4")
        self.embedder = session("embed_tokens_int8")
        self.decoder = session("decoder_model_merged_q4")
        self.cache_inputs = [
            info for info in self.decoder.get_inputs() if info.name.startswith("past_key_values.")
        ]
        self.end_tokens = {self.tokenizer.token_to_id(token) for token in (
            "<end_of_utterance>", "<|im_end|>", "</s>"
        )}
        self.image_token = self.tokenizer.token_to_id("<image>")

    def image_features(self, image):
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
        return self.encoder.run(["image_features"], {
            "pixel_values": pixels[None, None, ...],
            "pixel_attention_mask": np.ones((1, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=bool),
        })[0][0]

    def tokens(self, ids):
        return self.embedder.run(["inputs_embeds"], {"input_ids": ids})[0]

    def describe(self, image, question):
        if image.features is None:
            image.features = self.image_features(image.pixels)
        surround = "<fake_token_around_image>"
        image_prefix = surround + "<global-img>" + "<image>" * IMAGE_TOKENS + surround
        text = question.replace("<", "‹")
        prompt = f"<|im_start|>User:{image_prefix}{text}<end_of_utterance>\nAssistant:"
        token_ids = np.asarray([self.tokenizer.encode(prompt, add_special_tokens=False).ids], dtype=np.int64)
        inputs_embeds = self.tokens(token_ids)
        inputs_embeds[token_ids == self.image_token] = image.features
        past = {
            info.name: np.empty((1, info.shape[1], 0, info.shape[3]), dtype=np.float32)
            for info in self.cache_inputs
        }
        ids = []
        offset = 0
        for _ in range(MAX_NEW_TOKENS):
            total = offset + inputs_embeds.shape[1]
            logits, *updated = self.decoder.run(None, {
                "inputs_embeds": inputs_embeds,
                "attention_mask": np.ones((1, total), dtype=np.int64),
                "position_ids": np.arange(offset, total, dtype=np.int64)[None, :],
                **past,
            })
            token = int(logits[0, -1].argmax())
            if token in self.end_tokens:
                break
            ids.append(token)
            offset = total
            past = dict(zip(past, updated, strict=True))
            inputs_embeds = self.tokens(np.array([[token]], dtype=np.int64))
        answer = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
        if not answer:
            raise RuntimeError("The image model returned an empty response. Try a more specific question.")
        return answer


@lru_cache(maxsize=1)
def vision_model():
    return VisionModel()
