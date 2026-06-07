"""
Interview Question Generator Agent.
Generates tailored Technical, Experience, and Behavioral questions based on candidate resume + JD.
"""
import logging
from langchain_core.messages import HumanMessage, SystemMessage
from prompts.prompts import INTERVIEW_SYSTEM

logger = logging.getLogger(__name__)


def _find_candidate(name_hint: str, candidates: list[dict]) -> dict | None:
    """Find a candidate by partial name match."""
    if "Current Query:" in name_hint:
        name_hint = name_hint.split("Current Query:")[-1]
        
    hint_lower = name_hint.lower()
    for c in candidates:
        name = c.get("name", "").lower()
        if name and name in hint_lower:
            return c
    # If hint is empty, return first candidate
    return candidates[0] if candidates else None


def run_interview_agent(query: str, store, llm, candidates: list[dict], jd_text: str) -> str:
    """
    Generate interview questions for the candidate mentioned in the query.
    """
    try:
        if not candidates:
            return "❌ No candidates found. Please upload resumes first."
        if not jd_text:
            return "❌ No job description found. Please upload a JD first."

        # Find candidate from query
        candidate = _find_candidate(query, candidates)
        if not candidate:
            return "❌ Could not identify the candidate. Please specify a candidate name."

        name = candidate.get("name", "Unknown")
        chunks = store.get_candidate_chunks(name)
        resume_text = "\n".join(chunks[:5])[:2000] if chunks else ""

        candidate_data = f"""
Name: {name}
Skills: {', '.join(candidate.get('skills', [])[:15])}
Experience: {candidate.get('experience_years', 0)} years
Roles Held: {', '.join(candidate.get('experience_roles', [])[:5])}
Education: {candidate.get('education_level', 'N/A')} - {candidate.get('education_field', '')}
Companies: {', '.join(candidate.get('companies', [])[:4])}
Projects: {', '.join(candidate.get('projects', [])[:3])}
Certifications: {', '.join(candidate.get('certifications', [])[:3])}
Resume Excerpt:
{resume_text}
"""

        messages = [
            SystemMessage(content=INTERVIEW_SYSTEM.format(
                jd_text=jd_text[:1000],
                candidate_data=candidate_data,
            )),
            HumanMessage(content=f"Generate comprehensive interview questions for {name}"),
        ]
        response = llm.invoke(messages)
        return f"## 🎤 Interview Questions for {name}\n\n" + response.content

    except Exception as e:
        logger.error(f"Interview agent error: {e}")
        return f"❌ Interview agent error: {str(e)}"
