"""Reads the text of a book from a PDF, EPUB, MOBI or TXT file."""

import os
import re
import shutil
import tempfile

import ebooklib
from bs4 import BeautifulSoup, NavigableString
from ebooklib import epub
from pypdf import PdfReader

SUPPORTED_TYPES = ["pdf", "epub", "mobi", "txt"]

BLOCK_TAGS = ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "section", "tr", "pre", "hr"]


def _unwrap(text: str) -> str:
    """Join lines that were only broken to fit the page; blank lines still separate paragraphs."""
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text.replace("\r\n", "\n"))


def html_to_text(html) -> str:
    """Text of an HTML page, with a blank line between paragraphs and none inside them."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for string in soup.find_all(string=lambda s: type(s) is NavigableString):  # not comments
        string.replace_with(re.sub(r"\s+", " ", string))
    for tag in soup.find_all("br"):
        tag.replace_with("\n")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n\n")
        tag.insert_after("\n\n")
    return soup.get_text().strip()


def load_pdf(path: str) -> str:
    texts = (page.extract_text() or "" for page in PdfReader(path).pages)
    return _unwrap("\n\n".join(t.strip() for t in texts if t.strip()))


def load_epub(path: str) -> str:
    book = epub.read_epub(path)
    parts = []
    # The spine is the reading order. The file list is not: it can put the last chapter first.
    for item_id, _ in book.spine:
        item = book.get_item_with_id(item_id)
        if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
            parts.append(html_to_text(item.get_content()))
    return "\n\n".join(p for p in parts if p)


def load_mobi(path: str) -> str:
    import mobi

    folder, extracted = mobi.extract(path)
    try:
        if extracted.endswith(".epub"):
            return load_epub(extracted)
        if extracted.endswith(".pdf"):
            return load_pdf(extracted)
        with open(extracted, "rb") as f:
            return html_to_text(f.read())
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def load_txt(path: str) -> str:
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        return _unwrap(f.read())


LOADERS = {"pdf": load_pdf, "epub": load_epub, "mobi": load_mobi, "txt": load_txt}


def load_from_bytes(data: bytes, filename: str) -> str:
    """Text of an uploaded book. Raises ValueError for a file type that isn't supported."""
    kind = os.path.splitext(filename)[1].lower().lstrip(".")
    if kind not in LOADERS:
        raise ValueError(f"Unsupported file type: {kind or filename}")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, f"book.{kind}")
        with open(path, "wb") as f:
            f.write(data)
        return LOADERS[kind](path)
