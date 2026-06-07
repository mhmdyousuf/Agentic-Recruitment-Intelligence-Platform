"""
Candidate scoring engine.
Formula:
  Overall = 40% Skill Match + 30% Experience Match + 20% Semantic Similarity + 10% Education Match
"""
import re
from typing import Any
from config import (
    WEIGHT_SKILL, WEIGHT_EXPERIENCE, WEIGHT_SEMANTIC,
    WEIGHT_EDUCATION, EDUCATION_SCORES,
)


def compute_skill_match(candidate_skills: list[str], jd_text: str) -> float:
    """
    Compute what fraction of JD-required skills the candidate possesses.
    Uses keyword matching + Jaccard similarity.
    """
    if not candidate_skills or not jd_text:
        return 0.0
    jd_lower = jd_text.lower()

    # Extract skills mentioned in JD
    from parser.resume_extractor import TECH_SKILLS
    jd_skills = set()
    for skill in TECH_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, jd_lower):
            jd_skills.add(skill)

    if not jd_skills:
        # Fallback: check if any candidate skill appears in JD
        candidate_set = set(s.lower() for s in candidate_skills)
        jd_words = set(jd_lower.split())
        overlap = candidate_set & jd_words
        return min(len(overlap) / max(len(candidate_set), 1), 1.0)

    candidate_set = set(s.lower() for s in candidate_skills)
    intersection = candidate_set & jd_skills
    return round(len(intersection) / len(jd_skills), 4)


def compute_experience_match(candidate_years: float, jd_text: str) -> float:
    """
    Extract required years from JD and compare with candidate's years.
    Returns a score in [0, 1].
    """
    jd_lower = jd_text.lower()
    required_years = _extract_required_years(jd_lower)
    if required_years == 0:
        return 0.8  # No requirement stated → neutral score
    if candidate_years >= required_years:
        # Cap bonus at 1.0; reward slightly for exceeding
        return min(1.0, 0.8 + 0.2 * (candidate_years - required_years) / max(required_years, 1))
    else:
        return round(candidate_years / required_years, 4)


def _extract_required_years(jd_lower: str) -> float:
    """Extract the minimum required years of experience from JD text."""
    patterns = [
        r"(\d+)\+?\s*years?\s+(?:of\s+)?(?:experience|exp)",
        r"minimum\s+(\d+)\s+years?",
        r"at\s+least\s+(\d+)\s+years?",
        r"(\d+)\s*[-–]\s*\d+\s*years?\s+(?:of\s+)?(?:experience|exp)",
    ]
    for pat in patterns:
        m = re.search(pat, jd_lower)
        if m:
            return float(m.group(1))
    return 0.0


def compute_education_match(education_level: str) -> float:
    """Score education level against a standard scale."""
    edu_lower = education_level.lower().strip()
    for keyword, score in EDUCATION_SCORES.items():
        if keyword in edu_lower:
            return score
    return 0.5  # Default moderate score


def compute_overall_score(
    candidate: dict[str, Any],
    jd_text: str,
    semantic_similarity: float,
) -> dict[str, float]:
    """
    Compute all component scores and the overall weighted score.

    Args:
        candidate: Extracted candidate data dict
        jd_text: Raw job description text
        semantic_similarity: Pre-computed cosine similarity from ChromaDB

    Returns:
        dict with all scores and overall percentage
    """
    skill_score = compute_skill_match(candidate.get("skills", []), jd_text)
    exp_score = compute_experience_match(candidate.get("experience_years", 0.0), jd_text)
    edu_score = compute_education_match(candidate.get("education_level", ""))
    sem_score = max(0.0, min(1.0, semantic_similarity))

    overall = (
        WEIGHT_SKILL * skill_score
        + WEIGHT_EXPERIENCE * exp_score
        + WEIGHT_SEMANTIC * sem_score
        + WEIGHT_EDUCATION * edu_score
    )

    return {
        "skill_match": round(skill_score * 100, 1),
        "experience_match": round(exp_score * 100, 1),
        "semantic_similarity": round(sem_score * 100, 1),
        "education_match": round(edu_score * 100, 1),
        "overall_score": round(overall * 100, 1),
    }


def rank_candidates(
    candidates: list[dict[str, Any]],
    jd_text: str,
    store,
) -> list[dict[str, Any]]:
    """
    Score and rank all candidates against the JD.

    Args:
        candidates: List of candidate dicts (from resume extractor)
        jd_text: Raw JD text
        store: ChromaStore instance for semantic similarity

    Returns:
        Sorted list of candidates with scores (best first)
    """
    ranked = []
    for candidate in candidates:
        name = candidate.get("name", "Unknown")
        sem_sim = store.get_candidate_similarity_to_jd(name)
        scores = compute_overall_score(candidate, jd_text, sem_sim)
        ranked.append({**candidate, **scores})

    ranked.sort(key=lambda x: x["overall_score"], reverse=True)
    for i, c in enumerate(ranked):
        c["rank"] = i + 1
    return ranked


def get_skill_gaps(candidate_skills: list[str], jd_text: str) -> dict[str, list[str]]:
    """
    Identify skills required by the JD that the candidate lacks.

    Returns:
        dict with 'missing_skills' and 'matched_skills'
    """
    from parser.resume_extractor import TECH_SKILLS
    jd_lower = jd_text.lower()
    candidate_set = set(s.lower() for s in candidate_skills)

    jd_skills = set()
    for skill in TECH_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, jd_lower):
            jd_skills.add(skill)

    missing = sorted(jd_skills - candidate_set)
    matched = sorted(jd_skills & candidate_set)
    return {
        "missing_skills": missing,
        "matched_skills": matched,
        "all_jd_skills": sorted(jd_skills),
    }
