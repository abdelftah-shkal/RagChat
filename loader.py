"""
loader.py — File loading module for "Chat with Your Files"

Supports PDF, TXT, and DOCX files using LangChain document loaders.
Returns a list of LangChain Document objects ready for chunking.
"""

import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)


# Mapping of supported file extensions to their LangChain loader classes
SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": Docx2txtLoader,
}


def load_file(file_path: str) -> List[Document]:
    """
    Load a file and return a list of LangChain Document objects.

    Args:
        file_path: Absolute or relative path to the file.

    Returns:
        List of Document objects with page_content and metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type is not supported.
        RuntimeError: If loading fails for any other reason.
    """
    path = Path(file_path)

    # Validate file existence
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Validate file extension
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS.keys())}"
        )

    print(f"[Loader] Loading '{path.name}' (type: {ext})...")

    try:
        # Instantiate the appropriate loader and load documents
        loader_class = SUPPORTED_EXTENSIONS[ext]
        loader = loader_class(str(path))
        documents = loader.load()

        # Enrich each document's metadata with the source filename
        for i, doc in enumerate(documents):
            doc.metadata["source_file"] = path.name
            doc.metadata["file_path"] = str(path.resolve())

        print(f"[Loader] Successfully loaded {len(documents)} document(s) from '{path.name}'.")
        return documents

    except Exception as e:
        raise RuntimeError(f"Failed to load file '{file_path}': {e}") from e
