"""
Global configuration for Agentic Recruitment Intelligence Platform.
Set GROQ_API_KEY in a .env file or as an environment variable.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")   # fast & capable
LLM_TEMPERATURE: float = 0.2
LLM_MAX_TOKENS: int = 2048

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"

# ── ChromaDB ─────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR: str = "./vectorstore/chroma_db"
CHROMA_COLLECTION_RESUMES: str = "resumes"
CHROMA_COLLECTION_JD: str = "job_description"

# ── Scoring Weights ───────────────────────────────────────────────────────────
WEIGHT_SKILL: float = 0.40
WEIGHT_EXPERIENCE: float = 0.30
WEIGHT_SEMANTIC: float = 0.20
WEIGHT_EDUCATION: float = 0.10

# ── Education Level Scoring ───────────────────────────────────────────────────
EDUCATION_SCORES: dict = {
    "phd": 1.0,
    "doctorate": 1.0,
    "master": 0.85,
    "msc": 0.85,
    "mtech": 0.85,
    "mba": 0.80,
    "bachelor": 0.70,
    "btech": 0.70,
    "bsc": 0.70,
    "be": 0.70,
    "associate": 0.50,
    "diploma": 0.40,
    "high school": 0.20,
}

# ── Data Paths ────────────────────────────────────────────────────────────────
RESUME_DIR: str = "./data/resumes"
JD_DIR: str = "./data/jd"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_RETRIEVAL: int = 5
