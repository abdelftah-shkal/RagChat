"""
ui.py - Gradio frontend for "Chat with Your Files"

Launches a web UI that lets a user:
  1. Upload a PDF, TXT, or DOCX document
  2. Ingest it into a session-specific MongoDB Atlas vector store
  3. Chat with the uploaded document using the existing RAG pipeline
"""

from __future__ import annotations

import html
from pathlib import Path
import gradio as gr
from dotenv import load_dotenv

from chunker import chunk_documents
from embedder import build_vector_store
from loader import load_file
from retriever import ask, build_qa_chain


load_dotenv()

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TOP_K = 4
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_DB_NAME = "chat_with_files"
DEFAULT_COLLECTION = "document_chunks"
DEFAULT_INDEX_NAME = "vector_index"


def format_sources(sources: list[dict]) -> str:
    """Render source metadata as a short markdown footer."""
    if not sources:
        return ""

    seen = set()
    lines = []
    for meta in sources:
        label = f"{meta.get('source_file', 'unknown')} (chunk #{meta.get('chunk_index', '?')})"
        score = meta.get("score")
        if isinstance(score, (int, float)):
            label = f"{label} - similarity {score:.4f}"
        if label not in seen:
            seen.add(label)
            lines.append(f"- {html.escape(label)}")

    if not lines:
        return ""

    return "\n\nSources:\n" + "\n".join(lines)


def ingest_uploaded_file(
    file_path: str | None,
    strategy: str,
    chunk_size: int,
    overlap: int,
    top_k: int,
    model: str,
    progress=gr.Progress(),
):
    """Ingest the uploaded document and return a ready chat session."""
    if not file_path:
        raise gr.Error("Upload a PDF, TXT, or DOCX file before indexing.")

    path = Path(file_path)
    if not path.exists():
        raise gr.Error("The uploaded file could not be found. Please upload it again.")

    progress(0.0, desc="Preparing upload")
    yield (
        None,
        [],
        f"Preparing `{path.name}` for indexing...",
        gr.update(interactive=False, placeholder="Indexing document..."),
        gr.update(interactive=False),
    )

    try:
        progress(0.2, desc="Loading document")
        documents = load_file(str(path))
        yield (
            None,
            [],
            f"Loaded `{path.name}`. Splitting it into chunks...",
            gr.update(interactive=False, placeholder="Chunking document..."),
            gr.update(interactive=False),
        )

        progress(0.45, desc="Chunking document")
        chunks = chunk_documents(
            documents,
            strategy=strategy,
            chunk_size=int(chunk_size),
            chunk_overlap=int(overlap),
        )

        yield (
            None,
            [],
            (
                f"Created {len(chunks)} chunks from `{path.name}`. "
                f"Generating embeddings and uploading them to `{DEFAULT_COLLECTION}`..."
            ),
            gr.update(interactive=False, placeholder="Embedding and uploading to MongoDB..."),
            gr.update(interactive=False),
        )

        progress(0.7, desc="Embedding and uploading to MongoDB")
        vector_store = build_vector_store(
            chunks,
            db_name=DEFAULT_DB_NAME,
            collection_name=DEFAULT_COLLECTION,
            index_name=DEFAULT_INDEX_NAME,
        )

        yield (
            None,
            [],
            "Embeddings uploaded. Building the chat pipeline...",
            gr.update(interactive=False, placeholder="Building chat pipeline..."),
            gr.update(interactive=False),
        )

        progress(0.9, desc="Building chat pipeline")
        qa_chain = build_qa_chain(
            vector_store,
            top_k=int(top_k),
            llm_model=model,
        )
    except Exception as exc:
        raise gr.Error(f"Indexing failed: {exc}") from exc

    status = (
        f"Indexed `{path.name}` into `{DEFAULT_COLLECTION}` with {len(chunks)} chunks. "
        "You can start asking questions now."
    )
    session = {
        "qa_chain": qa_chain,
        "file_name": path.name,
        "collection_name": DEFAULT_COLLECTION,
    }

    progress(1.0, desc="Ready")
    yield (
        session,
        [],
        status + "\n\nSimilarity values shown with each source are MongoDB vector search scores for the retrieved chunks.",
        gr.update(interactive=True, placeholder="Ask something about your document..."),
        gr.update(interactive=True),
    )


def chat_with_document(message: str, history: list[dict], session: dict | None):
    """Handle one chat turn against the uploaded document."""
    if not session or not session.get("qa_chain"):
        raise gr.Error("Index a document first, then ask your question.")

    user_message = (message or "").strip()
    if not user_message:
        return "", history

    try:
        answer, sources = ask(session["qa_chain"], user_message)
    except Exception as exc:
        raise gr.Error(f"Question failed: {exc}") from exc

    assistant_message = f"{answer}{format_sources(sources)}"
    updated_history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_message},
    ]
    return "", updated_history


def reset_session():
    """Clear the current UI state."""
    return (
        None,
        [],
        "Session cleared. Upload a new file to start again.",
        gr.update(interactive=False, placeholder="Upload and index a file first..."),
        gr.update(interactive=False),
    )


CUSTOM_CSS = """
:root {
  --bg: #0b0b0b;
  --bg-soft: #111111;
  --panel: rgba(255, 255, 255, 0.04);
  --panel-strong: rgba(255, 255, 255, 0.07);
  --border: rgba(255, 255, 255, 0.12);
  --border-strong: rgba(255, 255, 255, 0.22);
  --text: #f5f5f5;
  --muted: #a1a1a1;
  --dim: #6d6d6d;
  --accent: #ffffff;
  --shadow: 0 30px 80px rgba(0, 0, 0, 0.45);
}

body, .gradio-container {
  background:
    radial-gradient(circle at top left, rgba(255, 255, 255, 0.08), transparent 24%),
    radial-gradient(circle at bottom right, rgba(255, 255, 255, 0.06), transparent 18%),
    linear-gradient(180deg, #050505 0%, #0b0b0b 100%);
  color: var(--text);
  font-family: Consolas, "Courier New", monospace;
}

.gradio-container {
  position: relative;
}

.gradio-container::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  background-image: linear-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
  background-size: 28px 28px;
  mask-image: radial-gradient(circle at center, black 44%, transparent 100%);
  opacity: 0.35;
}

.app-shell {
  max-width: 1280px;
  margin: 0 auto;
  padding: 22px 18px 40px;
}

.hero-shell {
  margin-bottom: 18px;
  border: 1px solid var(--border);
  border-radius: 28px;
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.02));
  box-shadow: var(--shadow);
  overflow: hidden;
}

.hero {
  display: grid;
  grid-template-columns: 150px 1fr;
  gap: 28px;
  align-items: center;
  padding: 28px;
}

.hero-mark {
  height: 150px;
  border: 1px solid var(--border);
  border-radius: 22px;
  display: grid;
  place-items: center;
  background:
    radial-gradient(circle at center, rgba(255, 255, 255, 0.18), transparent 44%),
    linear-gradient(135deg, rgba(255, 255, 255, 0.08), rgba(255, 255, 255, 0.02));
  letter-spacing: 0.24em;
  font-size: 1rem;
  color: var(--muted);
}

.hero-copy {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.hero-kicker {
  color: var(--muted);
  letter-spacing: 0.22em;
  text-transform: uppercase;
  font-size: 0.78rem;
}

.hero h1 {
  margin: 0;
  font-size: clamp(2.2rem, 4vw, 4.3rem);
  line-height: 0.95;
  text-transform: uppercase;
  letter-spacing: -0.04em;
}

.hero p {
  margin: 0;
  max-width: 760px;
  color: var(--muted);
  line-height: 1.8;
  font-size: 0.98rem;
}

.hero-strip {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  padding: 0 28px 24px;
}

.hero-chip {
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 9px 14px;
  font-size: 0.8rem;
  color: var(--muted);
  background: rgba(255, 255, 255, 0.02);
}

.workspace {
  align-items: stretch;
}

.panel {
  background: linear-gradient(180deg, var(--panel-strong), var(--panel));
  border: 1px solid var(--border);
  border-radius: 28px;
  box-shadow: var(--shadow);
  padding: 10px;
}

.control-panel,
.chat-panel {
  min-height: 100%;
}

.section-label {
  margin: 2px 4px 14px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.18em;
  font-size: 0.76rem;
}

.panel .gr-block,
.panel .gr-group {
  border-radius: 22px !important;
}

.panel .gr-box,
.panel .gr-form,
.panel .gr-group,
.panel .gradio-file,
.panel .gradio-chatbot,
.panel .gr-textbox,
.panel .gr-number,
.panel .gr-dropdown,
.panel .gr-radio,
.panel .gr-slider {
  background: rgba(255, 255, 255, 0.025) !important;
  border-color: var(--border) !important;
}

.panel label,
.panel .gr-form > label,
.panel .gradio-chatbot label {
  color: var(--muted) !important;
  letter-spacing: 0.06em;
}

.panel input,
.panel textarea,
.panel select {
  color: var(--text) !important;
  font-family: Consolas, "Courier New", monospace !important;
}

.panel input::placeholder,
.panel textarea::placeholder {
  color: var(--dim) !important;
}

.panel button {
  font-family: Consolas, "Courier New", monospace !important;
}

#index-btn,
#clear-btn,
#send-btn {
  min-height: 52px;
  border-radius: 999px !important;
  border: 1px solid var(--border-strong) !important;
  transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease;
}

#index-btn {
  background: #f2f2f2 !important;
  color: #0b0b0b !important;
}

#clear-btn,
#send-btn {
  background: rgba(255, 255, 255, 0.06) !important;
  color: var(--text) !important;
}

#index-btn:hover,
#clear-btn:hover,
#send-btn:hover {
  transform: translateY(-1px);
  border-color: rgba(255, 255, 255, 0.5) !important;
}

.status-box {
  min-height: 92px;
  border: 1px dashed var(--border) !important;
  border-radius: 22px !important;
  background: rgba(255, 255, 255, 0.025) !important;
  padding: 6px 4px !important;
}

.chat-panel .gradio-chatbot {
  overflow: hidden;
}

.chat-panel .message-wrap,
.chat-panel .message,
.chat-panel .bubble-wrap {
  font-family: Consolas, "Courier New", monospace !important;
}

.chat-panel .message.bot {
  background: rgba(255, 255, 255, 0.06) !important;
  border: 1px solid var(--border) !important;
}

.chat-panel .message.user {
  background: #f3f3f3 !important;
  color: #090909 !important;
}

.footer-note {
  margin-top: 12px;
  color: var(--dim);
  text-align: right;
  font-size: 0.78rem;
  letter-spacing: 0.08em;
}

@media (max-width: 900px) {
  .hero {
    grid-template-columns: 1fr;
  }

  .hero-mark {
    height: 88px;
  }

  .app-shell {
    padding-left: 12px;
    padding-right: 12px;
  }
}
"""


with gr.Blocks(css=CUSTOM_CSS, title="RAG Chat UI") as demo:
    session_state = gr.State(value=None)

    with gr.Column(elem_classes=["app-shell"]):
        gr.HTML(
            """
            <section class="hero-shell">
              <div class="hero">
                <div class="hero-mark">RAG</div>
                <div class="hero-copy">
                  <div class="hero-kicker">Minimal Retrieval Workspace</div>
                  <h1>CHAT / INDEX / TRACE</h1>
                  <p>
                    A monochrome document console for upload, embedding, retrieval,
                    and answer tracing. Index a file into MongoDB Atlas, then ask
                    grounded questions with visible source similarity.
                  </p>
                </div>
              </div>
              <div class="hero-strip">
                <span class="hero-chip">PDF / TXT / DOCX</span>
                <span class="hero-chip">MongoDB Atlas Vector Search</span>
                <span class="hero-chip">text-embedding-3-small</span>
                <span class="hero-chip">gpt-4o-mini default</span>
              </div>
            </section>
            """
        )

        with gr.Row(equal_height=True, elem_classes=["workspace"]):
            with gr.Column(scale=4, elem_classes=["panel", "control-panel"]):
                gr.HTML('<div class="section-label">Control Surface</div>')
                file_input = gr.File(
                    label="Document Input",
                    file_types=[".pdf", ".txt", ".docx"],
                    type="filepath",
                )
                strategy = gr.Radio(
                    choices=["recursive", "fixed"],
                    value="recursive",
                    label="Chunk Strategy",
                )
                with gr.Row():
                    chunk_size = gr.Slider(400, 2000, value=DEFAULT_CHUNK_SIZE, step=50, label="Chunk Size")
                    overlap = gr.Slider(0, 400, value=DEFAULT_CHUNK_OVERLAP, step=10, label="Overlap")
                with gr.Row():
                    top_k = gr.Slider(1, 10, value=DEFAULT_TOP_K, step=1, label="Top-K Retrieval")
                    model = gr.Dropdown(
                        choices=["gpt-4o-mini", "gpt-5-mini", "gpt-5-nano"],
                        value=DEFAULT_MODEL,
                        label="Chat Model",
                        allow_custom_value=True,
                    )
                with gr.Row():
                    index_button = gr.Button("Index document", variant="primary", elem_id="index-btn")
                    clear_button = gr.Button("Clear session", elem_id="clear-btn")
                status = gr.Markdown(
                    "Upload a file, choose your settings, and click **Index document**.",
                    elem_classes=["status-box"],
                )
                gr.HTML('<div class="footer-note">monochrome / minimal / traceable</div>')

            with gr.Column(scale=6, elem_classes=["panel", "chat-panel"]):
                gr.HTML('<div class="section-label">Response Terminal</div>')
                chatbot = gr.Chatbot(label="Document Chat", height=520, type="messages")
                user_message = gr.Textbox(
                    label="Question",
                    placeholder="Upload and index a file first...",
                    interactive=False,
                )
                send_button = gr.Button("Send", interactive=False, elem_id="send-btn")

        index_button.click(
            fn=ingest_uploaded_file,
            inputs=[file_input, strategy, chunk_size, overlap, top_k, model],
            outputs=[session_state, chatbot, status, user_message, send_button],
        )
        send_button.click(
            fn=chat_with_document,
            inputs=[user_message, chatbot, session_state],
            outputs=[user_message, chatbot],
        )
        user_message.submit(
            fn=chat_with_document,
            inputs=[user_message, chatbot, session_state],
            outputs=[user_message, chatbot],
        )
        clear_button.click(
            fn=reset_session,
            outputs=[session_state, chatbot, status, user_message, send_button],
        )


if __name__ == "__main__":
    demo.launch()
