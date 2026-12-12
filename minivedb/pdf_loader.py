import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError


def page_chunks(text, source, page, words_per_chunk=250, overlap_words=40):
    if type(words_per_chunk) is not int or words_per_chunk <= 0:
        raise ValueError("words_per_chunk must be positive.")
    if type(overlap_words) is not int or not 0 <= overlap_words < words_per_chunk:
        raise ValueError("overlap_words must be between 0 and words_per_chunk - 1.")

    text = text.replace("\x7f", " ")
    words = list(re.finditer(r"\S+", text))
    chunks = []
    for start in range(0, len(words), words_per_chunk - overlap_words):
        end = min(start + words_per_chunk, len(words))
        excerpt = text[words[start].start():words[end - 1].end()]
        chunks.append({
            "text": "\n".join(" ".join(line.split()) for line in excerpt.splitlines()),
            "source": source,
            "page": page,
        })
        if end == len(words):
            break
    return chunks


def read_pdf(stream, source, words_per_chunk=250, overlap_words=40, *, scan_page=None):
    chunks = []
    try:
        reader = PdfReader(stream)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("Choose an unlocked copy of this PDF.")
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip() and scan_page:
                text = scan_page(number)
            chunks.extend(page_chunks(text, source, number, words_per_chunk, overlap_words))
    except PyPdfError as error:
        raise ValueError(f"Could not read PDF '{source}'.") from error
    if not chunks:
        raise ValueError("No extractable text found in this PDF.")
    return chunks


def load_pdf(pdf_path, words_per_chunk=250, overlap_words=40):
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError("The input file must be a PDF.")
    with path.open("rb") as stream:
        return read_pdf(stream, path.name, words_per_chunk, overlap_words)
