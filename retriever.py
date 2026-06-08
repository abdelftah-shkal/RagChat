"""
retriever.py — Conversational Q&A chain over the MongoDB vector store

Builds a ConversationalRetrievalChain that:
  1. Retrieves the top-k most relevant chunks from MongoDB Atlas.
  2. Passes them as context to an OpenAI chat model.
  3. Maintains a short conversation history so follow-up questions work.
"""

import os
from typing import Dict, List, Tuple

from langchain_openai import ChatOpenAI
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_LLM_MODEL = "gpt-4o-mini"     # fast, low-cost chat model for RAG
DEFAULT_TOP_K = 4                      # chunks retrieved per query
DEFAULT_TEMPERATURE = 0.0              # deterministic answers for RAG

# Custom system prompt — instructs the LLM to stay grounded in the documents
QA_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based
strictly on the provided document context. If the answer cannot be found in the
context, say "I don't have enough information in the provided documents to
answer that question." Do not make up information.

Context:
{context}"""

CONDENSE_QUESTION_PROMPT_TEMPLATE = """Given the following conversation history
and a follow-up question, rephrase the follow-up question to be a standalone
question that captures all necessary context.

Chat History:
{chat_history}

Follow-Up Question: {question}

Standalone Question:"""

CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(
    CONDENSE_QUESTION_PROMPT_TEMPLATE
)


def build_qa_chain(
    vector_store: MongoDBAtlasVectorSearch,
    top_k: int = DEFAULT_TOP_K,
    llm_model: str = DEFAULT_LLM_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ConversationalRetrievalChain:
    """
    Build and return a ConversationalRetrievalChain.

    The chain:
      - Condenses follow-up questions into standalone queries (using the LLM).
      - Retrieves top-k chunks from the vector store.
      - Generates a grounded answer using the retrieved context.
      - Stores conversation history automatically via ConversationBufferMemory.

    Args:
        vector_store: Populated MongoDBAtlasVectorSearch instance.
        top_k:        Number of document chunks to retrieve per query.
        llm_model:    OpenAI chat model name.
        temperature:  Sampling temperature (0 = deterministic).

    Returns:
        A ready-to-invoke ConversationalRetrievalChain.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    # --- LLM ---
    llm = ChatOpenAI(
        model_name=llm_model,
        temperature=temperature,
        openai_api_key=api_key,
    )

    # --- Retriever: fetch top-k chunks via Atlas vector search ---
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k, "include_scores": True},
    )

    # --- Memory: keeps the last N exchanges for context ---
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        output_key="answer",      # must match chain output key
        return_messages=True,
    )

    # --- Chain ---
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        return_source_documents=True,   # surface which chunks were used
        verbose=False,
    )

    print(
        f"[Retriever] Q&A chain ready "
        f"(model={llm_model}, top_k={top_k}, temperature={temperature})."
    )
    return qa_chain


def ask(
    qa_chain: ConversationalRetrievalChain,
    question: str,
) -> Tuple[str, List[Dict]]:
    """
    Ask a question and return the answer plus source metadata.

    Args:
        qa_chain: The ConversationalRetrievalChain built by build_qa_chain().
        question: Natural language question from the user.

    Returns:
        Tuple of (answer_text, list_of_source_metadata_dicts).
    """
    result = qa_chain.invoke({"question": question})

    answer = result.get("answer", "No answer returned.")

    # Collect source metadata for citation display
    sources = [
        doc.metadata for doc in result.get("source_documents", [])
    ]
    return answer, sources
