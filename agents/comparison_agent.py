"""
Comparison Agent — Side-by-side candidate comparison.
Extracts candidate names from query, retrieves their data, builds comparison table.
"""
import re
import logging
from langchain_core.messages import HumanMessage, SystemMessage
from prompts.prompts import COMPARISON_SYSTEM

logger = logging.getLogger(__name__)


def _extract_candidate_names_from_query(query: str, all_candidates: list[dict]) -> list[str]:
    """Try to find which candidates the recruiter wants to compare."""
    query_lower = query.lower()
    matched = []
    for c in all_candidates:
        name = c.get("name", "")
        if not name:
            continue
        # Check if any part of the name appears in the query
        parts = name.lower().split()
        if any(part in query_lower for part in parts if len(part) > 2):
            matched.append(c)
    return matched


def run_comparison_agent(query: str, store, llm, candidates: list[dict], jd_text: str) -> str:
    """
    1. Extract candidate names from query
    2. Retrieve their full profile data
    3. Build structured comparison via LLM
    """
    try:
        if not candidates:
            return "❌ No candidates found. Please upload resumes first."

        # Find the candidates to compare
        to_compare = _extract_candidate_names_from_query(query, candidates)

        # If no specific candidates found, compare top 2
        if len(to_compare) < 2:
            to_compare = candidates[:2]

        if len(to_compare) < 2:
            return "❌ Need at least 2 candidates to compare. Please specify candidate names."

        # Build candidate data blocks
        candidates_data = ""
        for c in to_compare:
            name = c.get("name", "Unknown")
            # Also get resume chunks for richer context
            chunks = store.get_candidate_chunks(name)
            resume_excerpt = " ".join(chunks[:2])[:600] if chunks else "No resume text available"
            sim = store.get_candidate_similarity_to_jd(name)

            candidates_data += f"""
═══ {name} ═══
• Skills: {', '.join(c.get('skills', [])[:12])}
• Experience: {c.get('experience_years', 0)} years | Roles: {', '.join(c.get('experience_roles', [])[:4])}
• Education: {c.get('education_level', 'N/A')} in {c.get('education_field', 'N/A')}
• Companies: {', '.join(c.get('companies', [])[:4]) or 'N/A'}
• Certifications: {', '.join(c.get('certifications', [])[:3]) or 'None listed'}
• Semantic Match to JD: {sim:.1%}
• Resume Excerpt: {resume_excerpt}
"""

        jd_summary = jd_text[:600]

        messages = [
            SystemMessage(content=COMPARISON_SYSTEM.format(
                jd_summary=jd_summary,
                candidates_data=candidates_data,
                query=query,
            )),
            HumanMessage(content=f"Create a detailed comparison and answer: {query}"),
        ]
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        logger.error(f"Comparison agent error: {e}")
        return f"❌ Comparison agent error: {str(e)}"
