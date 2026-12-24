"""
RAG chain: retrieve relevant Qdrant chunks and answer using the configured LLM.
Groq is used for the hosted Render deployment; Ollama is available locally.
"""
from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from ..config import settings
from .vectorstore import get_vectorstore

_TEMPLATE = """You are an enterprise document intelligence assistant.
Use only the supplied context. Do not rely on outside knowledge.
If the answer is not present in the context, respond with exactly:
"I don't have enough information in the provided documents to answer that question."

Context:
{context}

Question: {question}

Answer (be concise and cite the document where possible):"""

PROMPT = ChatPromptTemplate.from_template(_TEMPLATE)


def _build_chat_model():
    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Add it to the backend environment "
                "or set LLM_PROVIDER=ollama for local development."
            )
        return ChatGroq(
            model=settings.groq_model,
            temperature=0,
            groq_api_key=settings.groq_api_key,
            timeout=60,
            max_retries=2,
        )

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
    )


@lru_cache(maxsize=1)
def build_rag_chain():
    """Build and cache the RAG chain and its configured chat model."""
    llm = _build_chat_model()
    retriever = get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.top_k_chunks},
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
