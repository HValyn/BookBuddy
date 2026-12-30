"""
Book Chat Application
A Streamlit app for reading books and discussing them with an LLM buddy.
"""

import html
import os

import streamlit as st

from src.document_loader import SUPPORTED_TYPES, load_from_bytes
from src.rag_engine import RAGEngine
from src.text_processor import make_passages, split_pages
from src.vector_store import VectorStore, book_id_for


# Page configuration
st.set_page_config(
    page_title="Book Buddy",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Warm, book-friendly color scheme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Merriweather:wght@300;400;700&family=Open+Sans:wght@400;600&display=swap');
    
    .stApp {
        background: linear-gradient(180deg, #faf8f5 0%, #f5f1eb 100%);
    }
    
    /* Hide default header */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    
    /* Main header */
    .app-header {
        font-family: 'Merriweather', serif;
        font-size: 2rem;
        font-weight: 700;
        color: #3d2914;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #d4a574;
        margin-bottom: 1rem;
    }
    
    /* Book reader panel */
    .book-reader {
        background: #fffef9;
        border: 1px solid #e8dcc8;
        border-radius: 12px;
        padding: 1.5rem;
        height: 70vh;
        overflow-y: auto;
        font-family: 'Merriweather', serif;
        font-size: 1.05rem;
        line-height: 1.8;
        color: #2c2416;
        box-shadow: 0 4px 20px rgba(139, 90, 43, 0.1);
    }
    
    .book-reader::-webkit-scrollbar {
        width: 8px;
    }
    
    .book-reader::-webkit-scrollbar-track {
        background: #f5f1eb;
        border-radius: 4px;
    }
    
    .book-reader::-webkit-scrollbar-thumb {
        background: #d4a574;
        border-radius: 4px;
    }
    
    .book-title {
        font-family: 'Merriweather', serif;
        font-size: 1.5rem;
        font-weight: 700;
        color: #5c3d1e;
        margin-bottom: 0.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #e8dcc8;
    }
    
    .page-nav {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 1rem;
        margin-top: 1rem;
        padding: 0.5rem;
        background: #f5f1eb;
        border-radius: 8px;
    }
    
    /* Chat panel */
    .chat-container {
        background: #fffef9;
        border: 1px solid #e8dcc8;
        border-radius: 12px;
        padding: 1rem;
        height: 70vh;
        display: flex;
        flex-direction: column;
        box-shadow: 0 4px 20px rgba(139, 90, 43, 0.1);
    }
    
    .chat-header {
        font-family: 'Merriweather', serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: #5c3d1e;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #e8dcc8;
        margin-bottom: 0.75rem;
    }
    
    /* Chat messages styling */
    .stChatMessage {
        background: #faf8f5 !important;
        border-radius: 12px !important;
        border: 1px solid #e8dcc8 !important;
        margin: 0.5rem 0 !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #5c3d1e 0%, #3d2914 100%);
    }
    
    section[data-testid="stSidebar"] .stMarkdown {
        color: #f5f1eb;
    }
    
    section[data-testid="stSidebar"] h3 {
        color: #d4a574 !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #8b5a2b 0%, #5c3d1e 100%);
        color: #f5f1eb;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-family: 'Open Sans', sans-serif;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #a06930 0%, #6b4423 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(139, 90, 43, 0.3);
    }
    
    /* File uploader */
    .stFileUploader {
        background: rgba(255, 254, 249, 0.8);
        border-radius: 8px;
        padding: 0.5rem;
    }
    
    /* Status indicators */
    .status-success {
        background: #d4edda;
        color: #155724;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        border: 1px solid #c3e6cb;
    }
    
    .status-error {
        background: #f8d7da;
        color: #721c24;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        border: 1px solid #f5c6cb;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: #f5f1eb;
        border-radius: 8px 8px 0 0;
        color: #5c3d1e;
        font-family: 'Open Sans', sans-serif;
    }
    
    .stTabs [aria-selected="true"] {
        background: #fffef9 !important;
        border-bottom: 2px solid #d4a574;
    }
    
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #f5e6d3 !important;
    }
    
    .block-container {
        padding-top: 2.5rem;
    }
    
    /* Welcome message */
    .welcome-box {
        background: linear-gradient(135deg, #fffef9 0%, #f5f1eb 100%);
        border: 2px dashed #d4a574;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        margin: 2rem 0;
    }
    
    .welcome-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    
    .welcome-title {
        font-family: 'Merriweather', serif;
        font-size: 1.5rem;
        color: #5c3d1e;
        margin-bottom: 0.5rem;
    }
    
    .welcome-text {
        font-family: 'Open Sans', sans-serif;
        color: #6b5344;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Getting your Book Buddy ready...")
def get_engine() -> RAGEngine:
    """One search index and embedding model, shared by every browser tab."""
    return RAGEngine(VectorStore())


def init_session_state():
    defaults = {
        "messages": [],        # each: role, content, and the place it was written at
        "book_id": None,
        "book_title": "",
        "book_pages": [],
        "current_page": 1,     # the page on screen
        "place": 1,            # the last page read: the AI never gets anything past it
        "selected_model": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def open_book(uploaded_file) -> bool:
    """Read and index an uploaded book. Shows an error and returns False if that fails."""
    data = uploaded_file.getvalue()
    try:
        with st.spinner("📖 Reading your book..."):
            pages = split_pages(load_from_bytes(data, uploaded_file.name))
        if not pages:
            st.error("No text found in this file. Scanned books without a text layer can't be read.")
            return False
        with st.spinner("🔍 Indexing. A long book can take a minute..."):
            get_engine().vector_store.add_book(book_id_for(data), make_passages(pages))
    except Exception as e:
        st.error(f"Couldn't open this book: {e}")
        return False
    st.session_state.update(
        book_id=book_id_for(data),
        book_title=os.path.splitext(uploaded_file.name)[0],
        book_pages=pages,
        current_page=1,
        place=1,
        messages=[],
    )
    return True


def close_book():
    get_engine().vector_store.delete_book(st.session_state.book_id)
    st.session_state.update(book_id=None, book_title="", book_pages=[], messages=[])


def turn_page():
    """Next page. Reading on from your place moves your place; reading on after a jump does not."""
    state = st.session_state
    if state.current_page == state.place:
        state.place += 1
    state.current_page += 1


def show_page(number: int):
    st.session_state.current_page = number


def set_place():
    st.session_state.place = st.session_state.current_page


def render_sidebar():
    engine = get_engine()
    with st.sidebar:
        st.markdown("### 📚 Book Buddy")
        st.markdown("---")

        if engine.is_ollama_available():
            st.success("✅ Ollama connected")
            models = engine.get_available_models()
            if models:
                chosen = st.session_state.selected_model
                st.session_state.selected_model = st.selectbox(
                    "AI model", models, index=models.index(chosen) if chosen in models else 0
                )
            else:
                st.warning("No models found. Get one with `ollama pull gemma3:4b`.")
        else:
            st.error("❌ Ollama is not running")
            st.code("ollama serve", language="bash")

        st.markdown("---")
        st.markdown("### 📄 Load a book")
        uploaded_file = st.file_uploader("Choose a file", type=SUPPORTED_TYPES, label_visibility="collapsed")
        if uploaded_file and st.button("📖 Open book", width="stretch"):
            if open_book(uploaded_file):
                st.rerun()

        if st.session_state.book_id:
            st.markdown("---")
            st.markdown(f"**📖 {st.session_state.book_title}**")
            st.caption(f"{len(st.session_state.book_pages)} pages")
            st.button("🗑️ Close book", width="stretch", on_click=close_book)


def render_book_reader():
    state = st.session_state
    pages, current, total = state.book_pages, state.current_page, len(state.book_pages)
    st.markdown(f'<div class="book-title">📖 {html.escape(state.book_title)}</div>', unsafe_allow_html=True)

    first, back, jump, forward = st.columns([1, 1, 3, 1])
    first.button("⏮️", help="First page", disabled=current == 1, width="stretch", on_click=show_page, args=(1,))
    back.button("◀️", help="Previous page", disabled=current == 1, width="stretch",
                on_click=show_page, args=(current - 1,))
    chosen = jump.selectbox("Page", range(1, total + 1), index=current - 1, label_visibility="collapsed",
                            format_func=lambda n: f"Page {n} of {total}")
    if chosen != current:
        show_page(chosen)
        st.rerun()
    forward.button("▶️", help="Next page", disabled=current == total, width="stretch", on_click=turn_page)

    note, move = st.columns([3, 2], vertical_alignment="center")
    note.caption(f"🔒 Your buddy has read to page {state.place}, and no further.")
    if current != state.place:
        move.button(f"I've read to page {current}", width="stretch", on_click=set_place)

    paragraphs = (html.escape(p).replace("\n", "<br>") for p in pages[current - 1].split("\n\n"))
    body = "".join(f'<p dir="auto">{p}</p>' for p in paragraphs)
    st.markdown(f'<div class="book-reader">{body}</div>', unsafe_allow_html=True)


def render_chat_panel():
    state = st.session_state
    engine = get_engine()
    st.markdown('<div class="chat-header">💬 Chat with your Book Buddy</div>', unsafe_allow_html=True)

    if not engine.is_ollama_available():
        st.warning("Start Ollama to chat.")
        return
    if not state.selected_model:
        st.warning("Choose a model in the sidebar.")
        return

    chat = st.container()
    for message in state.messages:
        chat.chat_message(message["role"]).markdown(message["content"])

    question = st.chat_input("Ask about what you've read so far...")
    if not question:
        return
    chat.chat_message("user").markdown(question)
    try:
        messages = engine.build_messages(question, state.book_id, state.book_pages, state.place, state.messages)
        with chat.chat_message("assistant"):
            reply = st.write_stream(engine.answer(state.selected_model, messages))
    except Exception as e:
        st.error(f"Your buddy couldn't answer: {e}")
        return
    state.messages += [
        {"role": "user", "content": question, "place": state.place},
        {"role": "assistant", "content": reply, "place": state.place},
    ]


def render_welcome():
    """Render welcome screen when no book is loaded."""
    st.markdown("""
    <div class="welcome-box">
        <div class="welcome-icon">📚</div>
        <div class="welcome-title">Welcome to Book Buddy!</div>
        <div class="welcome-text">
            Upload a book to start reading and chatting.<br>
            Your AI buddy will help you understand characters, summarize chapters, and discuss the story.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📖 Read")
        st.write("Read your book right in the app with comfortable formatting")
    
    with col2:
        st.markdown("### 💬 Discuss")
        st.write("Ask questions about characters, plot, themes - like having a reading buddy")
    
    with col3:
        st.markdown("### 🔒 No Spoilers")
        st.write("Later pages are never sent to the AI, so it can't quote what you haven't read")


def main():
    """Main application entry point."""
    init_session_state()
    render_sidebar()
    
    # Header
    st.markdown('<div class="app-header">📖 Book Buddy</div>', unsafe_allow_html=True)
    
    if st.session_state.book_id:
        # Split view: Book reader + Chat
        col_book, col_chat = st.columns([3, 2])
        
        with col_book:
            render_book_reader()
        
        with col_chat:
            render_chat_panel()
    else:
        render_welcome()


if __name__ == "__main__":
    main()
