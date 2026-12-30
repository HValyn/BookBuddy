"""Builds what the AI is told about the book, and nothing past the reader's place."""

from typing import Dict, Generator, List

from .ollama_client import get_ollama_client
from .vector_store import VectorStore

SYSTEM_PROMPT = """You are a friendly reading companion. The reader is on page {place} of a book and has not read any further. Below is everything you may use: the page they have just read, and passages from earlier pages that may help.

Rules:
1. Use only the text below. If you recognise the book, do not use anything else you know about it, its sequels or its author.
2. If the text below does not answer the question, say that you can't tell from what they have read so far. Do not guess what happens next, and do not hint that you know.
3. Mention page numbers when they help the reader find something.
4. Talk like a well-read friend: clear, warm and brief.

PAGE {place}, WHICH THE READER HAS JUST READ:
{current_page}

EARLIER PASSAGES:
{passages}"""

# Repeated beside the question because small models tend to forget rules given earlier.
REMINDER = """

(I have read to page {place} and no further. Answer only from the text you were given. If the answer isn't there, just say you can't tell yet.)"""

HISTORY_LIMIT = 20


class RAGEngine:
    def __init__(self, vector_store: VectorStore, ollama_url: str = "http://localhost:11434"):
        self.vector_store = vector_store
        self.ollama_client = get_ollama_client(ollama_url)

    def build_messages(
        self, question: str, book_id: str, pages: List[str], place: int, history: List[Dict]
    ) -> List[Dict[str, str]]:
        """Everything that will be sent to the model. `place` is the last page read, from 1.

        Each history message carries the `place` it was written at. Messages from further on are left
        out, because after moving back they could give away what comes later.
        """
        earlier = [m for m in history if m["place"] <= place][-HISTORY_LIMIT:]
        # A follow-up like "and why?" means little by itself, so search with the last question too.
        asked = [m["content"] for m in earlier if m["role"] == "user"][-1:] + [question]
        found = self.vector_store.search("\n".join(asked), book_id, up_to_page=place)
        passages = sorted((p for p in found if p["page"] != place), key=lambda p: p["page"])
        system = SYSTEM_PROMPT.format(
            place=place,
            current_page=pages[place - 1],
            passages="\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in passages) or "(none)",
        )
        return [
            {"role": "system", "content": system},
            *({"role": m["role"], "content": m["content"]} for m in earlier),
            {"role": "user", "content": question + REMINDER.format(place=place)},
        ]

    def answer(self, model: str, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        yield from self.ollama_client.chat_stream(model=model, messages=messages)

    def get_available_models(self) -> List[str]:
        return self.ollama_client.list_models()

    def is_ollama_available(self) -> bool:
        return self.ollama_client.is_available()
