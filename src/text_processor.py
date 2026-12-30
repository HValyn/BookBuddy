"""Splits a book into reading pages, and each page into passages for search.

Passages never cross a page boundary. That is what makes the spoiler limit exact: a passage
tagged with page 12 holds nothing from page 13.
"""

import re
from typing import Dict, List

PAGE_SIZE = 2000
PASSAGE_SIZE = 700
PASSAGE_OVERLAP = 120

SENTENCE_END = re.compile(r"[.!?…۔؟।。！？][\"'”’»)\]]*\s+")


def clean_text(text: str) -> str:
    """Tidy spacing. Every other character is kept, and blank lines still separate paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _cut_point(text: str, start: int, size: int) -> int:
    """Where to end a piece that starts at `start`: the last good break in its second half."""
    end = start + size
    if end >= len(text):
        return len(text)
    earliest = start + size // 2
    paragraph = text.rfind("\n\n", earliest, end)
    if paragraph != -1:
        return paragraph + 2
    sentences = [m.end() for m in SENTENCE_END.finditer(text, earliest, end)]
    if sentences:
        return sentences[-1]
    space = text.rfind(" ", earliest, end)
    return space + 1 if space != -1 else end


def split_pages(text: str, size: int = PAGE_SIZE) -> List[str]:
    text = clean_text(text)
    pages, start = [], 0
    while start < len(text):
        end = _cut_point(text, start, size)
        page = text[start:end].strip()
        if page:
            pages.append(page)
        start = end
    return pages


def split_passages(page: str, size: int = PASSAGE_SIZE, overlap: int = PASSAGE_OVERLAP) -> List[str]:
    passages, start = [], 0
    while True:
        end = _cut_point(page, start, size)
        passages.append(page[start:end].strip())
        if end == len(page):
            return passages
        # Step back a little so an idea split across two passages is whole in one of them.
        back = page.find(" ", end - overlap, end)
        start = back + 1 if back != -1 else end


def make_passages(pages: List[str]) -> List[Dict]:
    """Every passage in the book, each with the 1-based number of the page it came from."""
    return [
        {"text": passage, "page": number}
        for number, page in enumerate(pages, 1)
        for passage in split_passages(page)
    ]
