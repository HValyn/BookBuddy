# Book Buddy

Read a book and talk about it with an AI that has only read as far as you have. The AI runs on your own computer, so your books and questions stay there.

![Book Buddy can't say who closed the valve on page 1, but can by page 4](docs/screenshot.jpg)

*The same question, asked on page 1 and again on page 4 of the sample story.*

## How the spoiler limit works

Telling an AI "no spoilers" is not enough if it has been handed the whole book. Book Buddy never hands it over:

1. The book is split into pages, and each page into short passages. No passage crosses a page boundary.
2. Every passage is stored with its page number.
3. When you ask a question, the search only looks at pages up to your place.
4. The AI gets those passages, the page you're on, and earlier chat. If you move your place back, chat from further on is left out.

Your place moves when you read on to the next page. Jumping ahead doesn't move it until you press **I've read to page…**.

**What it can't prevent:** an AI may remember a famous book from its training. Book Buddy tells it not to use that, and repeats this beside every question, but a small model can still slip.

## Use it with Claude

There is also a [version for Claude](claude-plugin/README.md), for Claude Code, and for the Claude desktop app on Mac and Windows. It hides later chapters in the same way, but the passages it looks up are sent to Claude instead of staying on your computer.

## Features

- Opens PDF, EPUB, MOBI and TXT files
- Answers with page numbers, using any model you have in [Ollama](https://ollama.com)
- Remembers a book's index, so reopening it is quick, until you press **Close book**

## Run it

You need Python 3.10 or newer, and Ollama with a chat model.

```bash
ollama pull gemma3:4b
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 and load a book. To try it straight away, use the sample mystery, [`examples/the-lamp-at-corran-head.txt`](examples/the-lamp-at-corran-head.txt).

The first run downloads a small embedding model (about 90 MB). After that, answering works offline.

## Limits

- Scanned PDFs need a text layer.
- Page numbers are Book Buddy's own, about 2,000 characters each, and won't match a printed copy.
- The search model is made for English. Other languages can be read, but answers will be weaker.
- One question sees the current page and a few passages, not everything read so far, so it can miss details in a long book.

## Code

| File | Purpose |
|---|---|
| `app.py` | The reading and chat screens, and what counts as read |
| `src/document_loader.py` | Gets the text out of each file type |
| `src/text_processor.py` | Splits books into pages and passages |
| `src/embeddings.py` | Turns passages into vectors with sentence-transformers |
| `src/vector_store.py` | Stores passages in ChromaDB and searches up to a page |
| `src/rag_engine.py` | Builds what the AI is sent |
| `src/ollama_client.py` | Talks to Ollama |
| `claude-plugin/` | The separate version for Claude, in JavaScript |

Run the tests with:

```bash
pip install pytest
python -m pytest
```

They check that no text from a later page is ever sent to the AI.

## Licence

[MIT](LICENSE)
