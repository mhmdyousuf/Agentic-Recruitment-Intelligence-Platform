"""
Retrieval Agent — RAG-based resume Q&A.
Embeds the query, retrieves relevant resume chunks from ChromaDB, and answers via Groq LLM.
"""
import logging
from langchain_core.messages import HumanMessage, SystemMessage
from prompts.prompts import RETRIEVAL_SYSTEM
from config import TOP_K_RETRIEVAL

logger = logging.getLogger(__name__)


def run_retrieval_agent(query: str, store, llm, candidates: list[dict], jd_text: str = "") -> str:
    """
    RAG pipeline:
    1. Semantic search over resume chunks
    2. Build context from top-k hits
    3. LLM generates answer with citations
    """
    try:
        hits = store.search_resumes(query, top_k=TOP_K_RETRIEVAL)

        if not hits:
            return "❌ No resume data found. Please upload and process resumes first."

        # Build context with source attribution
        context_parts = []
        for h in hits:
            meta = h.get("metadata", {})
            candidate = meta.get("candidate_name", "Unknown")
            sim = h.get("similarity", 0)
            text = h.get("text", "")
            context_parts.append(f"**[{candidate}]** (relevance: {sim:.2%})\n{text}")

        context = "\n\n---\n\n".join(context_parts)

        messages = [
            SystemMessage(content=RETRIEVAL_SYSTEM.format(
                context=context,
                query=query,
            )),
            HumanMessage(content=query),
        ]
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        logger.error(f"Retrieval agent error: {e}")
        return f"❌ Retrieval agent encountered an error: {str(e)}"
