"""Extract answers from retrieved text with a local SQuAD 2.0 reader."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from minivedb.model_files import MODEL_DIR, load_tokenizer, model_source


QA_MODEL = "tinyroberta-squad2"
QA_MODEL_DIR = MODEL_DIR / QA_MODEL
NO_ANSWER = "I couldn't find an answer to that question in the retrieved passages."
MIN_ANSWER_MARGIN = 2.0
MAX_ANSWER_TOKENS = 60


def source_answer(text, passage):
    return {"answer": text, "sources": [passage["source"]], "passages": []}


def definition(question, passages):
    """Read the first sentence under a heading that exactly names the term."""
    match = re.fullmatch(r"(?:what (?:is|are) (?:the )?|define )([\w -]+?)\??", question, re.I)
    if not match:
        return None
    term = " ".join(match[1].casefold().split())
    for passage in passages:
        lines = passage["text"].splitlines()
        for index, line in enumerate(lines[:-1]):
            heading = re.sub(r"\s*\([^()]*\)\s*$", "", line.strip().rstrip(":"))
            if not heading.isupper() and not line.strip().startswith("#"):
                continue
            if " ".join(heading.lstrip("# ").casefold().split()) != term:
                continue
            after = " ".join(lines[index + 1:index + 4])
            sentence = re.match(r"([A-Za-z][^.!?]{12,330}[.!?])(?:\s|$)", after)
            if sentence:
                return source_answer(" ".join(sentence[1].split()), passage)
    return None


def mitigation(question, passages):
    """Read explicitly labeled advice sections for how-to-reduce questions."""
    match = re.fullmatch(r"how (?:can|could|should) (.+?) be (?:reduced|prevented|controlled|mitigated)\??",
                         question, re.I)
    if not match:
        match = re.fullmatch(r"how (?:can i|do i|to) (?:reduce|prevent|control|mitigate) (.+?)\??", question, re.I)
    if not match:
        return None
    topic = re.escape(match[1].strip().casefold())
    heading = re.compile(r"\b(?:reducing|preventing|controlling|mitigating)\s+(?:the )?" + topic + r"\b")
    item = re.compile(r"^([A-Za-z][\w /(),-]{2,55}):\s+[A-Za-z]")
    for passage in passages:
        lines = passage["text"].splitlines()
        for index, line in enumerate(lines):
            if len(line) > 90 or not heading.search(line.casefold()):
                continue
            suggestions = []
            for entry in lines[index + 1:]:
                if entry.startswith("[") or (entry.isupper() and ":" not in entry):
                    break
                match_item = item.match(entry)
                if match_item and not match_item[1].isupper() and "=" not in entry:
                    suggestions.append(entry.rstrip(".") + ".")
                if len(suggestions) == 3:
                    return source_answer(" ".join(suggestions), passage)
            if suggestions:
                return source_answer(" ".join(suggestions), passage)
    return None


class QuestionReader:
    def __init__(self, directory=None):
        if directory is None:
            model = model_source(f"{QA_MODEL}/onnx/model_quantized.onnx")
            self.tokenizer = load_tokenizer(f"{QA_MODEL}/tokenizer.json")
        else:
            model = str(Path(directory) / "onnx" / "model_quantized.onnx")
            self.tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self.tokenizer.enable_truncation(max_length=248, stride=64, strategy="only_second")

    def answer(self, question, passages):
        if len(self.tokenizer.encode(question, add_special_tokens=False).ids) > 128:
            raise ValueError("Shorten the question to 128 tokens or fewer.")

        best = None
        best_margin = MIN_ANSWER_MARGIN
        for passage in passages:
            context = " ".join(passage["text"].split())
            if not context:
                continue
            encoding = self.tokenizer.encode(question, context)
            for window in [encoding, *encoding.overflowing]:
                margin, text = self.read_window(window, context)
                if margin > best_margin:
                    best_margin = margin
                    best = source_answer(text, passage)
        return best

    def read_window(self, encoding, context):
        inputs = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
        }
        starts, ends = self.session.run(["start_logits", "end_logits"], inputs)
        context_tokens = np.flatnonzero(np.array(encoding.sequence_ids, dtype=object) == 1)
        if not len(context_tokens):
            return -np.inf, ""

        start_scores = starts[0, context_tokens]
        end_scores = ends[0, context_tokens]
        scores = start_scores[:, None] + end_scores[None, :]
        lengths = context_tokens[None, :] - context_tokens[:, None]
        scores[(lengths < 0) | (lengths >= MAX_ANSWER_TOKENS)] = -np.inf
        start, end = np.unravel_index(scores.argmax(), scores.shape)
        null_score = starts[0, 0] + ends[0, 0]
        left = encoding.offsets[context_tokens[start]][0]
        right = encoding.offsets[context_tokens[end]][1]
        text = context[left:right].strip()
        return (float(scores[start, end] - null_score), text) if text else (-np.inf, "")


@lru_cache(maxsize=1)
def question_reader():
    return QuestionReader()


def answer_from_passages(question, passages):
    if not passages:
        return None
    return (definition(question, passages) or mitigation(question, passages)
            or question_reader().answer(question, passages))
