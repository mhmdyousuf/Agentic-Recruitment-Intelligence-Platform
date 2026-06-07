"""
Analytics Agent — Answers aggregate talent insight questions.
Uses pre-computed analytics data from all candidate profiles.
"""
import logging
from collections import Counter
from langchain_core.messages import HumanMessage, SystemMessage
from prompts.prompts import ANALYTICS_SYSTEM

logger = logging.getLogger(__name__)


def compute_analytics(candidates: list[dict], jd_text: str = "") -> dict:
    """Compute aggregate analytics across all candidates."""
    if not candidates:
        return {}

    # Skill frequency
    all_skills = []
    for c in candidates:
        all_skills.extend(c.get("skills", []))
    skill_counts = Counter(all_skills)
    top_skills = skill_counts.most_common(20)

    # Experience distribution
    exp_buckets = {"0-2 yrs": 0, "3-5 yrs": 0, "6-8 yrs": 0, "9+ yrs": 0}
    for c in candidates:
        years = c.get("experience_years", 0)
        if years <= 2:
            exp_buckets["0-2 yrs"] += 1
        elif years <= 5:
            exp_buckets["3-5 yrs"] += 1
        elif years <= 8:
            exp_buckets["6-8 yrs"] += 1
        else:
            exp_buckets["9+ yrs"] += 1

    # Education distribution
    edu_counts = Counter(c.get("education_level", "Not Specified") for c in candidates)

    # Average experience
    avg_exp = sum(c.get("experience_years", 0) for c in candidates) / len(candidates)

    # Skills missing across all candidates (vs JD)
    from ranking.scoring import get_skill_gaps
    all_missing = []
    if jd_text:
        for c in candidates:
            gaps = get_skill_gaps(c.get("skills", []), jd_text)
            all_missing.extend(gaps["missing_skills"])
    common_missing = Counter(all_missing).most_common(10)

    return {
        "total_candidates": len(candidates),
        "top_skills": top_skills,
        "experience_distribution": exp_buckets,
        "education_distribution": dict(edu_counts),
        "average_experience": round(avg_exp, 1),
        "commonly_missing_skills": common_missing,
        "skill_coverage": {skill: count for skill, count in top_skills[:10]},
    }


def run_analytics_agent(query: str, store, llm, candidates: list[dict], jd_text: str) -> str:
    """Answer aggregate talent analytics questions."""
    try:
        if not candidates:
            return "❌ No candidates found. Please upload resumes."

        analytics = compute_analytics(candidates, jd_text)

        analytics_text = f"""
Total Candidates: {analytics.get('total_candidates', 0)}
Average Experience: {analytics.get('average_experience', 0)} years

Top 15 Skills Across All Candidates:
{chr(10).join(f"  • {skill}: {count} candidates ({count/len(candidates)*100:.0f}%)" for skill, count in analytics.get('top_skills', [])[:15])}

Experience Distribution:
{chr(10).join(f"  • {k}: {v} candidates" for k, v in analytics.get('experience_distribution', {}).items())}

Education Distribution:
{chr(10).join(f"  • {k}: {v} candidates" for k, v in analytics.get('education_distribution', {}).items())}

Most Commonly Missing Skills (vs JD):
{chr(10).join(f"  • {skill}: missing in {count} candidates" for skill, count in analytics.get('commonly_missing_skills', [])[:10]) or "N/A"}
"""

        messages = [
            SystemMessage(content=ANALYTICS_SYSTEM.format(
                analytics_data=analytics_text,
                query=query,
            )),
            HumanMessage(content=query),
        ]
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        logger.error(f"Analytics agent error: {e}")
        return f"❌ Analytics agent error: {str(e)}"
