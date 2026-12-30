import re

import pytest
from ebooklib import epub

from src.document_loader import html_to_text, load_from_bytes
from src.text_processor import clean_text, make_passages, split_pages, split_passages
from src.vector_store import book_id_for


def test_epub_chapters_follow_the_reading_order(tmp_path):
    book = epub.EpubBook()
    book.set_identifier("id")
    book.set_title("Any")
    book.set_language("en")
    last, first, middle = (
        epub.EpubHtml(title=name, file_name=f"{name}.xhtml", content=f"<p>{name} <i>chap</i>ter</p>")
        for name in ("last", "first", "middle")
    )
    for item in (last, first, middle, epub.EpubNcx()):
        book.add_item(item)
    book.spine = [first, middle, last]
    path = tmp_path / "b.epub"
    epub.write_epub(str(path), book)
    assert load_from_bytes(path.read_bytes(), "b.epub").split("\n\n") == [
        "first chapter", "middle chapter", "last chapter"]


def test_html_keeps_words_whole_and_drops_what_is_not_text():
    html = "<html><head><title>no</title></head><body><!-- no --><p>One\n  <b>t</b>wo</p><p>Three<br/>four</p></body></html>"
    assert re.sub(r"\n{3,}", "\n\n", html_to_text(html)) == "One two\n\nThree\nfour"


def test_txt_lines_are_joined_but_paragraphs_are_kept():
    assert load_from_bytes(b"a\r\nb\r\n\r\nc", "x.TXT") == "a b\n\nc"


def test_unknown_types_are_refused():
    with pytest.raises(ValueError):
        load_from_bytes(b"", "book.docx")


def test_punctuation_survives():
    text = "“Don’t go—please,” she said. 50% & more. وہ چلا گیا۔"
    assert clean_text(text) == text


# Numbered, so that every piece of text appears once and its position can be checked.
@pytest.mark.parametrize("text", [
    " ".join(f"word{i}" for i in range(2500)),
    "".join(f"{i:05d}" for i in range(2000)),
    " ".join(f"Sentence {i} is here." for i in range(700)),
    " ".join(f"وہ {i} چلا گیا۔" for i in range(900)),
    "\n\n".join(f"Paragraph number {i}." for i in range(500)),
    "short",
])
def test_splitting_loses_and_repeats_nothing(text):
    squash = lambda s: re.sub(r"\s", "", s)
    pages = split_pages(text)
    assert squash("".join(pages)) == squash(text)
    assert all(0 < len(p) <= 2000 for p in pages)
    for page in pages:
        passages = split_passages(page)
        assert all(p and len(p) <= 700 for p in passages)
        reached = 0
        for passage in passages:  # each starts at or before the point the last one reached
            at = page.find(passage, max(0, reached - 700))
            assert at != -1 and not page[reached:at].strip()
            reached = max(reached, at + len(passage))
        assert reached == len(page)


def test_an_empty_book_has_no_pages():
    assert split_pages(" \n\n ") == [] and make_passages([]) == []


def test_reopening_a_book_reuses_its_index(store):
    passages = make_passages(["first page", "second page"])
    book = book_id_for(b"file")
    store.add_book(book, passages)
    store.embedder = None  # indexing again would now fail
    store.add_book(book, passages)


def test_a_half_finished_index_is_rebuilt(store):
    passages = make_passages(["first page", "second page", "third page"])
    store.add_book("book-x", passages[:1])
    store.add_book("book-x", passages)
    assert len(store.search("page", "book-x", up_to_page=3)) == 3


def test_book_ids_depend_on_the_contents():
    assert book_id_for(b"a") != book_id_for(b"b")
    assert re.fullmatch(r"book-[0-9a-f]{32}", book_id_for(b"a"))
