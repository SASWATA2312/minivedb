"""Read user-selected files locally and preserve the origin of each passage."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import numpy as np

from minivedb.pdf_loader import page_chunks, read_pdf
from minivedb.vision import vision_model


MAX_PIXELS = 32_000_000


@dataclass
class Upload:
    kind: str
    chunks: list
    image: object = None


@dataclass
class VisionImage:
    pixels: object
    features: object = None


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR(params={
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Global.log_level": "warning",
    })


def read_letters(image):
    # RapidOCR takes BGR arrays.
    result = ocr_engine()(np.asarray(image.convert("RGB"))[:, :, ::-1].copy())
    return "\n".join(result.txts or ())


def describe(image, question):
    return vision_model().describe(image, question)


def extract_upload(data, name):
    if data[:1024].lstrip().startswith(b"%PDF-") or name.lower().endswith(".pdf"):
        import pypdfium2 as pdfium

        rendered = None

        def scan_page(number):
            nonlocal rendered
            if rendered is None:
                rendered = pdfium.PdfDocument(data)
            page = rendered[number - 1]
            try:
                width, height = page.get_size()
                scale = min(2.0, 2200 / max(width, height, 1))
                bitmap = page.render(scale=scale)
                try:
                    return read_letters(bitmap.to_pil())
                finally:
                    bitmap.close()
            finally:
                page.close()

        try:
            chunks = read_pdf(BytesIO(data), name, scan_page=scan_page)
        finally:
            if rendered is not None:
                rendered.close()
        return Upload("pdf", chunks)

    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Choose an image under 32 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Choose a readable PDF or raster image, such as JPEG, PNG, WebP or TIFF.") from error

    image.thumbnail((2200, 2200))
    text = read_letters(image)
    chunks = page_chunks(text, name, 1, 80, 10)
    for chunk in chunks:
        chunk["origin"] = "Image text"
    image.thumbnail((1024, 1024))
    vision = VisionImage(image)
    # OCR passages already provide an index for text-heavy images.
    if not chunks:
        caption = describe(vision, "Describe this image in one short sentence.")
        chunks.append({"text": caption, "source": name, "page": 1, "origin": "Image description"})
    return Upload("image", chunks, vision)
