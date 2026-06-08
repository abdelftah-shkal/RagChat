"""
embedder.py — Embedding & MongoDB Atlas vector store integration

Responsibilities:
  - Initialise OpenAIEmbeddings (text-embedding-3-small)
  - Connect to MongoDB Atlas via MongoDBAtlasVectorSearch
  - Upsert document chunks with their embeddings into the vector store
  - Return a ready-to-query vector store instance
"""

import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ConfigurationError


# ---------------------------------------------------------------------------
# Constants — all sensitive values are read from environment variables
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"   # OpenAI embedding model
DEFAULT_DB_NAME = "chat_with_files"           # MongoDB database name
DEFAULT_COLLECTION = "document_chunks"        # MongoDB collection name
DEFAULT_INDEX_NAME = "vector_index"           # Atlas Search index name
DEFAULT_TOP_K = 4                             # default number of results to retrieve


def get_embeddings() -> OpenAIEmbeddings:
    """
    Create and return an OpenAIEmbeddings instance.

    Reads OPENAI_API_KEY from the environment (loaded by python-dotenv in app.py).

    Raises:
        EnvironmentError: If OPENAI_API_KEY is not set.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. "
            "Please add it to your .env file."
        )
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=api_key)


def get_mongo_client() -> MongoClient:
    """
    Create and return a MongoClient connected to MongoDB Atlas.

    Reads MONGODB_URI from the environment.

    Raises:
        EnvironmentError: If MONGODB_URI is not set.
        ConnectionFailure: If the Atlas cluster cannot be reached.
    """
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise EnvironmentError(
            "MONGODB_URI is not set. "
            "Please add it to your .env file."
        )
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
        # Force a connection attempt to surface any auth / network errors early
        client.admin.command("ping")
        print("[Embedder] Connected to MongoDB Atlas successfully.")
        return client
    except (ConnectionFailure, ConfigurationError) as e:
        raise ConnectionFailure(
            f"Could not connect to MongoDB Atlas: {e}\n"
            "Check your MONGODB_URI and ensure your IP is whitelisted."
        ) from e


def build_vector_store(
    chunks: List[Document],
    db_name: str = DEFAULT_DB_NAME,
    collection_name: str = DEFAULT_COLLECTION,
    index_name: str = DEFAULT_INDEX_NAME,
) -> MongoDBAtlasVectorSearch:
    """
    Embed document chunks and upsert them into MongoDB Atlas vector store.

    Args:
        chunks:          Chunked Document objects to embed and store.
        db_name:         Target MongoDB database name.
        collection_name: Target MongoDB collection name.
        index_name:      Name of the Atlas Search knnVector index.

    Returns:
        A MongoDBAtlasVectorSearch instance backed by the populated collection.
    """
    embeddings = get_embeddings()
    client = get_mongo_client()

    # Resolve the target collection
    collection = client[db_name][collection_name]

    print(
        f"[Embedder] Embedding {len(chunks)} chunk(s) and upserting into "
        f"'{db_name}.{collection_name}' (index: '{index_name}')..."
    )

    # MongoDBAtlasVectorSearch.from_documents() embeds each chunk via OpenAI
    # and inserts the resulting vectors + metadata into Atlas.
    vector_store = MongoDBAtlasVectorSearch.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection=collection,
        index_name=index_name,
    )

    print(f"[Embedder] Successfully stored {len(chunks)} chunk(s) in MongoDB Atlas.")
    return vector_store


def load_vector_store(
    db_name: str = DEFAULT_DB_NAME,
    collection_name: str = DEFAULT_COLLECTION,
    index_name: str = DEFAULT_INDEX_NAME,
) -> MongoDBAtlasVectorSearch:
    """
    Connect to an existing MongoDB Atlas vector store (no ingestion).

    Use this when documents have already been embedded in a previous session.

    Returns:
        A MongoDBAtlasVectorSearch instance ready for similarity search.
    """
    embeddings = get_embeddings()
    client = get_mongo_client()
    collection = client[db_name][collection_name]

    print(
        f"[Embedder] Loading existing vector store from "
        f"'{db_name}.{collection_name}' (index: '{index_name}')..."
    )

    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=index_name,
    )
    return vector_store
