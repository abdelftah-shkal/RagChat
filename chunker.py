"""
chunker.py — Text chunking strategies for "Chat with Your Files"

Provides two selectable chunking strategies:
  1. "fixed"      — CharacterTextSplitter (hard character boundaries)
  2. "recursive"  — RecursiveCharacterTextSplitter (smarter, overlap-aware)

Chunk size and overlap are configurable via constants or passed as arguments.
"""

from typing import List, Literal

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

# ---------------------------------------------------------------------------
# Default chunking constants — override via CLI or direct function arguments
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 1000       # characters per chunk
DEFAULT_CHUNK_OVERLAP = 150     # characters of overlap between consecutive chunks

# Type alias for the strategy selector
ChunkStrategy = Literal["fixed", "recursive"]


def chunk_documents(
    documents: List[Document],
    strategy: ChunkStrategy = "recursive",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split a list of Documents into smaller chunks using the chosen strategy.

    Args:
        documents:     Input Document objects (from the loader).
        strategy:      "fixed" for CharacterTextSplitter,
                       "recursive" for RecursiveCharacterTextSplitter.
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.

    Returns:
        List of chunked Document objects with updated metadata (chunk_index).

    Raises:
        ValueError: If an unknown strategy is provided.
    """
    if strategy == "fixed":
        # CharacterTextSplitter splits strictly on a single separator ("\n\n"
        # by default), then enforces the chunk_size limit.
        splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        strategy_label = "Fixed-size (CharacterTextSplitter)"

    elif strategy == "recursive":
        # RecursiveCharacterTextSplitter tries a hierarchy of separators
        # ("\n\n", "\n", " ", "") to keep semantically coherent chunks.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,   # stores char offset in metadata
        )
        strategy_label = "Recursive (RecursiveCharacterTextSplitter)"

    else:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. "
            "Choose 'fixed' or 'recursive'."
        )

    print(
        f"[Chunker] Strategy: {strategy_label} | "
        f"chunk_size={chunk_size} | chunk_overlap={chunk_overlap}"
    )

    # Split all documents at once; metadata is inherited from parent documents
    chunks = splitter.split_documents(documents)

    # Annotate each chunk with its sequential index for traceability
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    print(f"[Chunker] Produced {len(chunks)} chunk(s) from {len(documents)} document(s).")
    return chunks
