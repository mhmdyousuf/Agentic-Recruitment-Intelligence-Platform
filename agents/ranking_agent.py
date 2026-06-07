"""
Ranking Agent — Scores and ranks all candidates against the JD.
Uses the scoring engine and provides LLM-generated explanations.
"""
import json
import logging
from langchain_core.messages import HumanMessage, SystemMessage
from prompts.prompts import RANKING_SYSTEM
from ranking.scoring import rank_candidates

logger = logging.getLogger(__name__)


def run_ranking_agent(query: str, store, llm, candidates: list[dict], jd_text: str) -> str:
    """
    1. Compute scores for all candidates
    2. Sort by overall score
    3. LLM explains the ranking
    """
    try:
        if not candidates:
            return "❌ No candidates found. Please upload resumes first."
        if not jd_text:
            return "❌ No job description found. Please upload a JD first."

        ranked = rank_candidates(candidates, jd_text, store)

        # Build human-readable candidates summary
        candidates_text = ""
        for c in ranked:
            candidates_text += f"""
#{c['rank']} — {c['name']} | Overall: {c['overall_score']}%
  • Skills Match: {c['skill_match']}%
  • Experience Match: {c['experience_match']}% ({c.get('experience_years', 0)} yrs)
  • Semantic Similarity: {c['semantic_similarity']}%
  • Education: {c.get('education_level', 'N/A')} ({c['education_match']}%)
  • Key Skills: {', '.join(c.get('skills', [])[:8])}
"""

        jd_summary = jd_text[:800]

        messages = [
            SystemMessage(content=RANKING_SYSTEM.format(
                jd_summary=jd_summary,
                candidates_data=candidates_text,
                query=query,
            )),
            HumanMessage(content=f"Explain this ranking and answer: {query}"),
        ]
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        logger.error(f"Ranking agent error: {e}")
        return f"❌ Ranking agent error: {str(e)}"


def get_ranked_candidates(candidates: list[dict], jd_text: str, store) -> list[dict]:
    """Return ranked candidates list (used by Streamlit UI for table display)."""
    if not candidates or not jd_text:
        return []
    return rank_candidates(candidates, jd_text, store)
