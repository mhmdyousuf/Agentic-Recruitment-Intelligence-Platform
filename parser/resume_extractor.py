"""
Resume Structured Extractor.
Uses Groq LLM to extract structured fields from raw resume text.
Falls back to regex-based heuristics if LLM fails.
"""
import re
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

# ── Common Tech Skills Dictionary ────────────────────────────────────────────
TECH_SKILLS = {
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "r", "scala", "kotlin", "swift", "ruby", "php", "sql", "nosql", "bash",
    "html", "css", "react", "angular", "vue", "node.js", "nodejs", "django",
    "flask", "fastapi", "spring", "rails", "laravel", "express",
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas",
    "numpy", "matplotlib", "seaborn", "plotly", "opencv", "nltk", "spacy",
    "langchain", "langgraph", "llamaindex", "llama", "gpt", "bert", "rag",
    "hugging face", "transformers", "openai", "groq", "ollama",
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
    "terraform", "ansible", "jenkins", "github actions", "ci/cd",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
    "kafka", "rabbitmq", "airflow", "spark", "hadoop", "dbt",
    "git", "linux", "agile", "scrum", "rest", "graphql", "grpc",
    "machine learning", "deep learning", "nlp", "computer vision",
    "data science", "data engineering", "mlops", "devops", "cloud",
    "microservices", "faiss", "chromadb", "pinecone", "weaviate",
    "vector database", "embedding", "fine-tuning", "prompt engineering",
}

EDUCATION_KEYWORDS = {
    "phd", "ph.d", "doctorate", "doctor",
    "master", "msc", "m.sc", "mtech", "m.tech", "mba", "m.b.a", "ms",
    "bachelor", "btech", "b.tech", "bsc", "b.sc", "be", "b.e", "ba", "bs",
    "associate", "diploma", "high school",
}


def extract_structured_resume(raw_text: str, llm=None) -> dict[str, Any]:
    """
    Extract structured fields from raw resume text.
    Tries LLM-based extraction first; falls back to regex heuristics.
    """
    if llm:
        try:
            return _llm_extract(raw_text, llm)
        except Exception as e:
            logger.warning(f"LLM extraction failed, using heuristics: {e}")
    return _heuristic_extract(raw_text)


def _llm_extract(raw_text: str, llm) -> dict[str, Any]:
    """Use Groq LLM to extract structured data as JSON."""
    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = f"""You are an expert resume parser. Extract the following fields from the resume text and return ONLY valid JSON.

Fields to extract:
- name (string): Full name of the candidate
- email (string): Email address or ""
- phone (string): Phone number or ""
- skills (list of strings): ALL technical and soft skills mentioned
- experience_years (float): Total years of work experience (0 if fresher)
- experience_roles (list of strings): Job titles / roles held
- companies (list of strings): Company names where they worked
- education_level (string): Highest education level (PhD/Master/Bachelor/Diploma/etc.)
- education_field (string): Field of study
- certifications (list of strings): Certifications or courses
- projects (list of strings): Project names or descriptions (brief)
- summary (string): 2-3 sentence professional summary

Resume Text:
{raw_text[:4000]}

Return ONLY the JSON object, no markdown, no explanation."""

    messages = [
        SystemMessage(content="You extract structured data from resumes. Return only valid JSON."),
        HumanMessage(content=prompt),
    ]
    response = llm.invoke(messages)
    content = response.content.strip()
    # Strip markdown fences if present
    if content.startswith("```"):
        content = re.sub(r"^```[a-z]*\n?", "", content)
        content = re.sub(r"\n?```$", "", content)
    data = json.loads(content)
    # Normalize skills to lowercase
    data["skills"] = [s.lower().strip() for s in data.get("skills", [])]
    return data


def _heuristic_extract(raw_text: str) -> dict[str, Any]:
    """Regex / keyword-based fallback extractor."""
    text_lower = raw_text.lower()

    # Name: first non-empty line that looks like a name
    name = _extract_name(raw_text)

    # Email
    email_match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", raw_text)
    email = email_match.group(0) if email_match else ""

    # Phone
    phone_match = re.search(r"(\+?\d[\d\s\-().]{7,15}\d)", raw_text)
    phone = phone_match.group(0).strip() if phone_match else ""

    # Skills
    skills = _extract_skills(text_lower)

    # Experience years
    experience_years = _extract_experience_years(text_lower)

    # Education
    education_level = _extract_education_level(text_lower)

    # Experience roles
    roles = _extract_roles(raw_text)

    # Summary: first meaningful paragraph
    lines = [l.strip() for l in raw_text.split("\n") if l.strip()]
    summary = " ".join(lines[:3]) if lines else ""

    return {
        "name": name,
        "email": email,
        "phone": phone,
        "skills": skills,
        "experience_years": experience_years,
        "experience_roles": roles,
        "companies": [],
        "education_level": education_level,
        "education_field": "",
        "certifications": [],
        "projects": [],
        "summary": summary[:500],
    }


def _extract_name(text: str) -> str:
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:5]:
        # Skip lines that look like headers or have digits
        if len(line.split()) in (2, 3) and not any(c.isdigit() for c in line):
            if re.match(r"^[A-Za-z\s\-'\.]+$", line):
                return line
    return lines[0] if lines else "Unknown Candidate"


def _extract_skills(text_lower: str) -> list[str]:
    found = []
    for skill in TECH_SKILLS:
        # Use word-boundary-like matching
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
    return found


def _extract_experience_years(text_lower: str) -> float:
    patterns = [
        r"(\d+\.?\d*)\+?\s*years?\s+(?:of\s+)?(?:experience|exp)",
        r"experience\s*[:\-]?\s*(\d+\.?\d*)\+?\s*years?",
        r"(\d+\.?\d*)\s*yrs?\s+(?:of\s+)?(?:experience|exp)",
    ]
    for pat in patterns:
        m = re.search(pat, text_lower)
        if m:
            return float(m.group(1))
    # Count year ranges like 2019-2023
    year_ranges = re.findall(r"\b(20\d\d)\s*[-–]\s*(20\d\d|present|current)\b", text_lower)
    if year_ranges:
        total = 0.0
        for start, end in year_ranges:
            end_year = 2025 if end in ("present", "current") else int(end)
            total += max(0, end_year - int(start))
        return round(min(total, 40.0), 1)
    return 0.0


def _extract_education_level(text_lower: str) -> str:
    for kw in ["phd", "ph.d", "doctorate", "doctor of"]:
        if kw in text_lower:
            return "PhD"
    for kw in ["master", "msc", "m.sc", "mtech", "m.tech", "mba", "m.b.a"]:
        if kw in text_lower:
            return "Master"
    for kw in ["bachelor", "btech", "b.tech", "bsc", "b.sc", "be", "b.e"]:
        if kw in text_lower:
            return "Bachelor"
    for kw in ["associate", "diploma"]:
        if kw in text_lower:
            return "Diploma"
    return "Not Specified"


def _extract_roles(text: str) -> list[str]:
    common_roles = [
        "Software Engineer", "Data Scientist", "Machine Learning Engineer",
        "AI Engineer", "Backend Engineer", "Frontend Engineer",
        "Full Stack Engineer", "DevOps Engineer", "Cloud Engineer",
        "Data Engineer", "Product Manager", "Project Manager",
        "Research Scientist", "NLP Engineer", "ML Engineer",
        "Senior Engineer", "Junior Engineer", "Lead Engineer",
        "Analyst", "Architect", "Consultant", "Intern",
    ]
    found = []
    for role in common_roles:
        if role.lower() in text.lower():
            found.append(role)
    return found[:5]


def chunk_resume_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split resume text into overlapping chunks for embedding."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i: i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks
