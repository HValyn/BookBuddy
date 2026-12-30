"""The reader's place: what moves it, what doesn't, and that the chat respects it."""

import pytest
from conftest import ROOT, WordEmbedder
from streamlit.testing.v1 import AppTest

import src.vector_store
from src.ollama_client import OllamaClient
from src.text_processor import make_passages


@pytest.fixture
def app(tmp_path, monkeypatch, pages):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(src.vector_store, "get_embedding_generator", WordEmbedder)
    monkeypatch.setattr(OllamaClient, "is_available", lambda self: True)
    monkeypatch.setattr(OllamaClient, "list_models", lambda self: ["model"])
    sent = []

    def reply(self, model, messages):
        sent.append(messages)
        yield "An answer."

    monkeypatch.setattr(OllamaClient, "chat_stream", reply)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.run()
    src.vector_store.VectorStore().add_book("book-ui", make_passages(pages))
    app.session_state["book_id"] = "book-ui"
    app.session_state["book_title"] = "<b>Story</b>"
    app.session_state["book_pages"] = pages
    app.run()
    assert not app.exception
    app.sent = sent
    yield app
    import streamlit as st
    st.cache_resource.clear()


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def page_box(app):
    return next(s for s in app.selectbox if s.label == "Page")


def where(app):
    return app.session_state["current_page"], app.session_state["place"]


def test_reading_on_moves_your_place(app):
    press(app, "▶️")
    press(app, "▶️")
    assert where(app) == (3, 3)


def test_turning_back_keeps_your_place(app):
    press(app, "▶️")
    press(app, "◀️")
    assert where(app) == (1, 2)
    press(app, "▶️")
    assert where(app) == (2, 2)


def test_jumping_ahead_does_not_count_as_reading(app):
    page_box(app).set_value(4).run()
    assert where(app) == (4, 1)
    press(app, "▶️")
    assert where(app) == (5, 1)
    press(app, "I've read to page 5")
    assert where(app) == (5, 5)


def test_chat_sends_only_what_was_read(app, pages):
    page_box(app).set_value(5).run()  # looking at the end, but the place is still page 1
    app.chat_input[0].set_value("Who closed the valve?").run()
    assert not app.exception
    text = "\n".join(m["content"] for m in app.sent[-1])
    assert pages[0] in text and "I closed the valve" not in text
    assert [m["place"] for m in app.session_state["messages"]] == [1, 1]


def test_book_text_cannot_add_html_to_the_page(app):
    assert any("&lt;b&gt;Story" in m.value for m in app.markdown)
