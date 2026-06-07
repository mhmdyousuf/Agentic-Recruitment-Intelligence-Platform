"""
Skill Gap Agent — Identifies missing skills and provides learning roadmap.
"""
import logging
from langchain_core.messages import HumanMessage, SystemMessage
from prompts.prompts import SKILL_GAP_SYSTEM
from ranking.scoring import get_skill_gaps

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
    return candidates[0] if candidates else None


def run_skill_gap_agent(query: str, store, llm, candidates: list[dict], jd_text: str) -> str:
    """
    1. Identify the candidate from the query
    2. Compute skill gaps using scoring engine
    3. LLM generates learning roadmap
    """
    try:
        if not candidates:
            return "❌ No candidates found. Please upload resumes first."
        if not jd_text:
            return "❌ No job description found. Please upload a JD first."

        candidate = _find_candidate(query, candidates)
        if not candidate:
            return "❌ Could not identify the candidate. Please specify a name."

        name = candidate.get("name", "Unknown")
        gaps = get_skill_gaps(candidate.get("skills", []), jd_text)

        candidate_data = f"""
Name: {name}
Current Skills: {', '.join(candidate.get('skills', [])[:20])}
Experience: {candidate.get('experience_years', 0)} years
Education: {candidate.get('education_level', 'N/A')}
Roles: {', '.join(candidate.get('experience_roles', [])[:4])}
"""

        messages = [
            SystemMessage(content=SKILL_GAP_SYSTEM.format(
                jd_text=jd_text[:800],
                candidate_data=candidate_data,
                missing_skills=", ".join(gaps["missing_skills"]) or "None identified",
                matched_skills=", ".join(gaps["matched_skills"]) or "None matched",
            )),
            HumanMessage(content=f"Provide skill gap analysis and learning roadmap for {name}"),
        ]
        response = llm.invoke(messages)

        header = f"""## 🎯 Skill Gap Analysis for {name}

**✅ Matched Skills ({len(gaps['matched_skills'])}):** {', '.join(gaps['matched_skills']) or 'None'}

**❌ Missing Skills ({len(gaps['missing_skills'])}):** {', '.join(gaps['missing_skills']) or 'None'}

---

"""
        return header + response.content

    except Exception as e:
        logger.error(f"Skill gap agent error: {e}")
        return f"❌ Skill gap agent error: {str(e)}"
