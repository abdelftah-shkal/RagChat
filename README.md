# Chat with Your Files

A fully-featured **Retrieval-Augmented Generation (RAG)** CLI application built with LangChain, OpenAI, and MongoDB Atlas.

| Layer | Technology |
|---|---|
| Document loading | LangChain loaders — PDF, TXT, DOCX |
| Chunking | `CharacterTextSplitter` / `RecursiveCharacterTextSplitter` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | MongoDB Atlas `MongoDBAtlasVectorSearch` |
| LLM | OpenAI `gpt-4o-mini` (or `gpt-5-mini`) |
| Orchestration | LangChain `ConversationalRetrievalChain` |

---

## Project Structure

```
chat_with_files/
├── app.py           # CLI entry point — orchestrates the full pipeline
├── loader.py        # File loading (PDF, TXT, DOCX -> LangChain Documents)
├── chunker.py       # Text chunking strategies (fixed & recursive)
├── embedder.py      # OpenAI embeddings + MongoDB Atlas vector store
├── retriever.py     # ConversationalRetrievalChain builder & query helper
├── requirements.txt # Pinned Python dependencies
├── .env.example     # Environment variable template
└── README.md        # This file
```

---

## Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys) with embedding + chat access
- A free-tier or paid [MongoDB Atlas](https://www.mongodb.com/atlas) cluster (M0 free tier works)

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd chat_with_files

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```dotenv
OPENAI_API_KEY=sk-...
MONGODB_URI=mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/?retryWrites=true&w=majority
```

> **Security tip:** Never commit your `.env` file to version control.

---

## MongoDB Atlas: Create the Vector Search Index

Atlas requires a dedicated **knnVector** index before similarity search works.
Follow these steps **once** per collection.

### Option A — Atlas UI (recommended)

1. Open **Atlas** -> your cluster -> **Search** tab -> **Create Search Index**.
2. Choose **JSON Editor** (not the visual editor).
3. Select database `chat_with_files` and collection `document_chunks`.
4. Paste the index definition below, then click **Next -> Create Search Index**.

```json
{
  "mappings": {
    "dynamic": true,
    "fields": {
      "embedding": {
        "dimensions": 1536,
        "similarity": "cosine",
        "type": "knnVector"
      }
    }
  }
}
```

> `dimensions: 1536` matches `text-embedding-3-small`. The index name must be
> `vector_index` (or pass `--index-name <name>` to the CLI if you rename it).

### Option B — Atlas CLI

```bash
atlas clusters search indexes create \
  --clusterName <MyCluster> \
  --db chat_with_files \
  --collection document_chunks \
  --file atlas_index.json
```

---

## Running the App

### Ingest a file and start chatting

```bash
# Default: recursive chunking, gpt-4o-mini, top-4 chunks
python app.py --file path/to/your/document.pdf
```

```bash
# Fixed-size chunking with custom parameters
python app.py --file notes.txt --strategy fixed --chunk-size 800 --overlap 100
```

```bash
# Use GPT-5 Mini and retrieve 6 chunks per query
python app.py --file thesis.docx --model gpt-5-mini --top-k 6
```

### Chat only (documents already ingested in a previous session)

```bash
python app.py --chat-only
```

### Launch the web UI

```bash
python ui.py
```

Then open the local Gradio URL shown in your terminal, upload a PDF, click
`Index document`, and start chatting in the browser.

### All CLI options

```
--file, -f            Path to PDF, TXT, or DOCX file to ingest
--strategy, -s        Chunking strategy: fixed | recursive  (default: recursive)
--chunk-size          Max characters per chunk               (default: 1000)
--overlap             Overlap between chunks                 (default: 150)
--top-k               Chunks retrieved per query             (default: 4)
--model               OpenAI chat model                      (default: gpt-4o-mini)
--chat-only           Skip ingestion, connect to existing store
--db-name             MongoDB database name                  (default: chat_with_files)
--collection          MongoDB collection name                (default: document_chunks)
--index-name          Atlas Search index name                (default: vector_index)
```

---

## How It Works

```
File on Disk
    │
    ▼
loader.py          ← PyPDFLoader / TextLoader / Docx2txtLoader
    │  LangChain Documents
    ▼
chunker.py         ← CharacterTextSplitter  OR  RecursiveCharacterTextSplitter
    │  Chunked Documents
    ▼
embedder.py        ← OpenAIEmbeddings (text-embedding-3-small)
    │  Vectors + metadata
    ▼
MongoDB Atlas      ← MongoDBAtlasVectorSearch (knnVector index)
    │
    │  At query time:
    ▼
retriever.py       ← ConversationalRetrievalChain
    │  Top-k chunks as context
    ▼
OpenAI ChatModel   ← gpt-4o-mini / gpt-5-mini
    │
    ▼
Answer + Sources   ← Displayed in CLI with source file citations
```

---

## Chunking Strategies Explained

| Strategy | Splitter | Best For |
|---|---|---|
| `fixed` | `CharacterTextSplitter` | Simple prose, uniform text density |
| `recursive` | `RecursiveCharacterTextSplitter` | Mixed content (code, tables, paragraphs) |

The `recursive` strategy is the default because it tries a hierarchy of
separators (`\n\n`, `\n`, ` `, `""`) to produce semantically coherent chunks
instead of cutting arbitrarily at character boundaries.

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `EnvironmentError: OPENAI_API_KEY is not set` | Missing `.env` | Copy `.env.example` to `.env` and fill in keys |
| `ConnectionFailure: Could not connect to MongoDB Atlas` | Wrong URI or IP not whitelisted | Check `MONGODB_URI`; add your IP in Atlas Network Access |
| `No results / empty answers` | Index not created yet | Follow the Atlas index creation steps above |
| `ValueError: Unsupported file type` | Unsupported extension | Convert to PDF, TXT, or DOCX first |
