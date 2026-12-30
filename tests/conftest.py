import re
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_loader import load_from_bytes  # noqa: E402
from src.text_processor import make_passages, split_pages  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

STORY = ROOT / "examples" / "the-lamp-at-corran-head.txt"


class WordEmbedder:
    """Stands in for the real model: texts that share words are close. Fast, and needs no download."""

    def embed_text(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1.0
        return vector if any(vector) else [1.0] * 256

    def embed_texts(self, texts):
        return [self.embed_text(t) for t in texts]


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "db"), embedder=WordEmbedder())


@pytest.fixture
def pages():
    return split_pages(load_from_bytes(STORY.read_bytes(), STORY.name))


@pytest.fixture
def story(store, pages):
    store.add_book("book-story", make_passages(pages))
    return "book-story"
