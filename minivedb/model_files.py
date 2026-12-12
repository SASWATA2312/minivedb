"""Read pinned model assets on disk locally and in memory on Vercel."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import URLError
from urllib.request import urlopen
import json
import os


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MANIFEST = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
_download_lock = Lock()


def download_chunks(asset):
    spec = MANIFEST[asset]
    digest = sha256()
    size = 0
    try:
        with urlopen(spec["url"], timeout=40) as response:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > spec["size"]:
                    raise OSError(f"Unexpected download size for {asset}")
                digest.update(chunk)
                yield chunk
    except URLError as error:
        raise OSError(f"Could not download the model asset {asset}.") from error
    if size != spec["size"] or digest.hexdigest() != spec["sha256"]:
        raise OSError(f"Download integrity check failed for {asset}")


def model_file(asset, *, fetch=False):
    target = MODEL_DIR / asset
    if target.is_file():
        return target
    if not fetch:
        raise FileNotFoundError(f"Model asset missing: {asset}. Run python -m minivedb.model_files.")
    with _download_lock:
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temp_path = Path(handle.name)
                for chunk in download_chunks(asset):
                    handle.write(chunk)
            temp_path.replace(target)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    return target


def model_source(asset):
    if os.environ.get("VERCEL") == "1" and not (MODEL_DIR / asset).is_file():
        return b"".join(download_chunks(asset))
    return str(model_file(asset))


def load_tokenizer(asset):
    from tokenizers import Tokenizer

    source = model_source(asset)
    if isinstance(source, bytes):
        return Tokenizer.from_str(source.decode("utf-8"))
    return Tokenizer.from_file(source)


if __name__ == "__main__":
    for name in MANIFEST:
        print(model_file(name, fetch=True), flush=True)
