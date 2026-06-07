"""
Agentic Recruitment Intelligence Platform
Main Streamlit Application
"""
import os
import sys
import time
import logging
import streamlit as st
import pandas as pd
from pathlib import Path

# ── Page Config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Recruitment AI Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    GROQ_API_KEY, LLM_MODEL, CHROMA_PERSIST_DIR,
    CHUNK_SIZE, CHUNK_OVERLAP,
)
from parser.pdf_parser import parse_document
from parser.resume_extractor import extract_structured_resume, chunk_resume_text
from embeddings.embedder import get_embedder
from vectorstore.chroma_store import ChromaStore
from agents.supervisor import RecruitmentSupervisor, get_llm
from agents.ranking_agent import get_ranked_candidates
from agents.analytics_agent import compute_analytics
from dashboard.charts import (
    candidate_score_bar, score_breakdown_radar, multi_radar_comparison,
    skill_distribution_bar, experience_histogram, education_pie,
    score_components_grouped_bar, skill_gap_heatmap, wordcloud_figure,
)
from utils.memory import ConversationMemory
from utils.pdf_exporter import generate_shortlist_pdf

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# CSS — Premium Dark Theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0a0a16 0%, #0f0f1e 40%, #111128 100%);
    min-height: 100vh;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d20 0%, #111130 100%) !important;
    border-right: 1px solid rgba(108,99,255,0.2) !important;
}
[data-testid="stSidebar"] * { color: #E0E0FF !important; }


/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(26,26,46,0.9), rgba(20,20,40,0.9));
    border: 1px solid rgba(108,99,255,0.2);
    border-radius: 12px;
    padding: 16px 20px;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(108,99,255,0.25);
}
[data-testid="stMetricLabel"] { color: #9090C0 !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #E0E0FF !important; font-size: 24px !important; font-weight: 700 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6C63FF 0%, #4A44CC 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 24px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(108,99,255,0.5) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(26,26,46,0.6) !important;
    border: 2px dashed rgba(108,99,255,0.4) !important;
    border-radius: 12px !important;
    padding: 16px !important;
    transition: border-color 0.3s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(108,99,255,0.8) !important;
}

/* Text inputs / textareas */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(26,26,46,0.8) !important;
    border: 1px solid rgba(108,99,255,0.25) !important;
    border-radius: 10px !important;
    color: #E0E0FF !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #6C63FF !important;
    box-shadow: 0 0 0 3px rgba(108,99,255,0.15) !important;
}

/* Select boxes */
.stSelectbox > div > div {
    background: rgba(26,26,46,0.8) !important;
    border: 1px solid rgba(108,99,255,0.25) !important;
    border-radius: 10px !important;
    color: #E0E0FF !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: rgba(26,26,46,0.6) !important;
    border-radius: 8px !important;
    color: #E0E0FF !important;
    border: 1px solid rgba(108,99,255,0.15) !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(108,99,255,0.2) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(26,26,46,0.7) !important;
    border: 1px solid rgba(108,99,255,0.15) !important;
    border-radius: 12px !important;
    margin-bottom: 12px !important;
    backdrop-filter: blur(5px) !important;
}

/* Progress bar */
[data-testid="stProgress"] > div {
    background: linear-gradient(90deg, #6C63FF, #43E8D8) !important;
    border-radius: 4px !important;
}

/* Alerts */
.stAlert {
    border-radius: 10px !important;
    border: none !important;
}

/* Cards */
.info-card {
    background: linear-gradient(135deg, rgba(26,26,46,0.9), rgba(20,20,40,0.9));
    border: 1px solid rgba(108,99,255,0.2);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 8px 0;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease;
}
.info-card:hover { transform: translateY(-2px); }

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #43E8D8, #FF6584);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 8px;
}
.hero-subtitle {
    color: #9090C0;
    font-size: 1.05rem;
    font-weight: 400;
    margin-bottom: 24px;
}

.agent-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(108,99,255,0.2), rgba(67,232,216,0.2));
    border: 1px solid rgba(108,99,255,0.4);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 12px;
    color: #43E8D8;
    font-weight: 500;
    margin-bottom: 8px;
}

.rank-badge {
    display: inline-block;
    font-size: 1.4rem;
    margin-right: 8px;
}

.score-high { color: #2ECC71 !important; font-weight: 700; }
.score-mid  { color: #F39C12 !important; font-weight: 700; }
.score-low  { color: #E74C3C !important; font-weight: 700; }

.divider {
    border: none;
    border-top: 1px solid rgba(108,99,255,0.15);
    margin: 16px 0;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(15,15,26,0.5); }
::-webkit-scrollbar-thumb { background: rgba(108,99,255,0.4); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(108,99,255,0.7); }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Session State Initialisation
# ══════════════════════════════════════════════════════════════════════════════
def init_session():
    defaults = {
        "candidates": [],           # list[dict] — extracted candidate profiles
        "jd_text": "",              # raw JD text
        "ranked": [],               # scored + ranked candidates
        "store": None,              # ChromaStore instance
        "supervisor": None,         # RecruitmentSupervisor instance
        "memory": ConversationMemory(max_turns=10),
        "processing_done": False,
        "chat_messages": [],        # list[dict] for display
        "selected_candidate": None,
        "analytics_cache": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


# ══════════════════════════════════════════════════════════════════════════════
# Helper Utilities
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_embedder():
    return get_embedder()


@st.cache_resource(show_spinner=False)
def load_store(persist_dir: str):
    embedder = load_embedder()
    return ChromaStore(persist_dir=persist_dir, embedder=embedder)


def get_score_color(score: float) -> str:
    if score >= 75:
        return "score-high"
    elif score >= 50:
        return "score-mid"
    return "score-low"


def get_rank_emoji(rank: int) -> str:
    return {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")


def format_skills_list(skills: list[str], max_n: int = 12) -> str:
    shown = skills[:max_n]
    extra = len(skills) - max_n
    badges = " ".join(f"`{s}`" for s in shown)
    if extra > 0:
        badges += f" +{extra} more"
    return badges


# ══════════════════════════════════════════════════════════════════════════════
# Processing Pipeline
# ══════════════════════════════════════════════════════════════════════════════
def process_uploads(jd_bytes: bytes, jd_filename: str, resume_files: list) -> bool:
    """Full ingestion pipeline: parse → embed → store → rank."""
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        st.error("❌ Groq API key not set. Add it to the `.env` file.")
        return False

    store = load_store(CHROMA_PERSIST_DIR)
    store.reset_resumes()
    llm = get_llm()

    progress = st.progress(0, text="🚀 Starting pipeline...")
    status = st.empty()

    # 1. Parse JD
    status.markdown("📄 **Parsing Job Description...**")
    jd_text = parse_document(jd_bytes, jd_filename)
    if not jd_text.strip():
        st.error("❌ Could not extract text from JD. Please use a valid PDF/DOCX file.")
        return False

    # Chunk and embed JD
    jd_chunks = chunk_resume_text(jd_text, CHUNK_SIZE, CHUNK_OVERLAP)
    store.add_jd(jd_chunks)
    st.session_state["jd_text"] = jd_text
    progress.progress(10, text="✅ JD processed")

    # 2. Parse Resumes
    candidates = []
    n = len(resume_files)
    for i, rf in enumerate(resume_files):
        candidate_name_temp = rf.name
        status.markdown(f"📝 **Processing resume {i+1}/{n}:** `{rf.name}`")

        raw_text = parse_document(rf.read(), rf.name)
        if not raw_text.strip():
            st.warning(f"⚠️ Could not extract text from `{rf.name}` — skipping.")
            continue

        # Extract structured data
        profile = extract_structured_resume(raw_text, llm=llm)

        # Ensure name is set
        if not profile.get("name") or profile["name"] in ("Unknown Candidate", ""):
            profile["name"] = Path(rf.name).stem.replace("_", " ").replace("-", " ").title()

        profile["filename"] = rf.name
        profile["raw_text"] = raw_text

        # Chunk and embed
        chunks = chunk_resume_text(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
        store.add_resume(
            chunks=chunks,
            candidate_name=profile["name"],
            filename=rf.name,
            extra_meta={
                "skills": ", ".join(profile.get("skills", [])[:20]),
                "experience_years": str(profile.get("experience_years", 0)),
                "education_level": profile.get("education_level", ""),
            },
        )
        candidates.append(profile)
        pct = 10 + int(80 * (i + 1) / n)
        progress.progress(pct, text=f"✅ Processed {i+1}/{n} resumes")

    if not candidates:
        st.error("❌ No valid resumes could be parsed.")
        return False

    # 3. Rank candidates
    status.markdown("🏆 **Ranking candidates...**")
    ranked = get_ranked_candidates(candidates, jd_text, store)
    st.session_state["candidates"] = candidates
    st.session_state["ranked"] = ranked
    st.session_state["store"] = store
    st.session_state["analytics_cache"] = compute_analytics(candidates, jd_text)

    # 4. Build supervisor
    supervisor = RecruitmentSupervisor(store=store)
    st.session_state["supervisor"] = supervisor
    st.session_state["processing_done"] = True

    progress.progress(100, text="🎉 All done!")
    status.empty()
    time.sleep(0.5)
    progress.empty()
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 16px 0 8px 0;">
            <div style="font-size:2.5rem; margin-bottom:4px;">🤖</div>
            <div style="font-family:'Space Grotesk',sans-serif; font-size:1.1rem; font-weight:700;
                        background:linear-gradient(135deg,#6C63FF,#43E8D8);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                Recruitment AI
            </div>
            <div style="color:#9090C0; font-size:0.75rem; margin-top:2px;">
                Agentic Intelligence Platform
            </div>
        </div>
        <hr style="border-color:rgba(108,99,255,0.2); margin:12px 0;">
        """, unsafe_allow_html=True)

        # API key check
        if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
            st.error("⚠️ Groq API key missing!\n\nAdd `GROQ_API_KEY=your_key` to `.env`")
            groq_key = st.text_input("Or enter Groq API Key:", type="password", key="groq_key_input")
            if groq_key:
                os.environ["GROQ_API_KEY"] = groq_key
                st.rerun()
        else:
            st.success(f"✅ Groq Connected\n\nModel: `{LLM_MODEL}`")

        st.markdown("---")

        # Model selector
        st.markdown("#### ⚙️ Model Settings")
        model_choice = st.selectbox(
            "LLM Model",
            options=[
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "mixtral-8x7b-32768",
                "gemma2-9b-it",
            ],
            index=0,
            key="model_select",
        )
        if model_choice != LLM_MODEL:
            os.environ["LLM_MODEL"] = model_choice
            import config
            config.LLM_MODEL = model_choice

        st.markdown("---")
        st.markdown("#### 📁 Upload Documents")

        # JD Upload
        jd_file = st.file_uploader(
            "Job Description (PDF/DOCX)",
            type=["pdf", "docx", "txt"],
            key="jd_upload",
            help="Upload the Job Description",
        )

        # Resume Upload
        resume_files = st.file_uploader(
            "Resumes (PDF/DOCX) — Multiple OK",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="resume_upload",
            help="Upload multiple candidate resumes",
        )

        # Status
        if st.session_state["processing_done"]:
            n_cands = len(st.session_state["candidates"])
            st.markdown(f"""
            <div style="background:rgba(46,204,113,0.1);border:1px solid rgba(46,204,113,0.3);
                        border-radius:10px;padding:12px;margin:8px 0;">
                <div style="color:#2ECC71;font-weight:600;font-size:13px;">✅ Ready</div>
                <div style="color:#9090C0;font-size:12px;margin-top:4px;">
                    {n_cands} candidates indexed<br>
                    {store_count()} chunks in vector store
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Process button
        if st.button("🚀 Process & Analyze", use_container_width=True, key="process_btn"):
            if not jd_file:
                st.error("Please upload a Job Description.")
            elif not resume_files:
                st.error("Please upload at least one resume.")
            else:
                jd_bytes = jd_file.read()
                with st.spinner(""):
                    success = process_uploads(jd_bytes, jd_file.name, resume_files)
                if success:
                    st.success(f"✅ Processed {len(resume_files)} resumes!")
                    st.rerun()

        if st.session_state["processing_done"]:
            if st.button("🗑️ Reset All Data", use_container_width=True, key="reset_btn"):
                store = st.session_state.get("store")
                if store:
                    store.reset_all()
                for key in ["candidates", "jd_text", "ranked", "processing_done",
                             "chat_messages", "analytics_cache", "selected_candidate"]:
                    st.session_state[key] = [] if key in ("candidates", "ranked", "chat_messages") else (
                        "" if key == "jd_text" else (False if key == "processing_done" else None)
                    )
                st.session_state["memory"] = ConversationMemory()
                st.rerun()

        st.markdown("---")
        # Agents info
        st.markdown("""
        #### 🤖 Active Agents
        <div style="font-size:11px;color:#9090C0;line-height:1.8;">
        🔍 Retrieval Agent<br>
        🏆 Ranking Agent<br>
        ⚖️ Comparison Agent<br>
        🎤 Interview Agent<br>
        📊 Analytics Agent<br>
        🎯 Skill Gap Agent<br>
        💼 Hiring Agent
        </div>
        """, unsafe_allow_html=True)


def store_count() -> int:
    store = st.session_state.get("store")
    if store:
        return store.count_resumes()
    return 0


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Rankings
# ══════════════════════════════════════════════════════════════════════════════
def render_rankings_tab():
    ranked = st.session_state.get("ranked", [])

    if not ranked:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;">
            <div style="font-size:4rem;margin-bottom:16px;">📋</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;color:#6C63FF;font-weight:600;">
                No Candidates Ranked Yet
            </div>
            <div style="color:#9090C0;margin-top:8px;">
                Upload a Job Description and resumes, then click "Process & Analyze"
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # KPI Row
    top = ranked[0]
    avg_score = sum(c["overall_score"] for c in ranked) / len(ranked)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🏆 Top Candidate", top["name"], f"{top['overall_score']:.1f}%")
    with col2:
        st.metric("👥 Total Candidates", len(ranked))
    with col3:
        st.metric("📊 Avg Match Score", f"{avg_score:.1f}%")
    with col4:
        qualified = sum(1 for c in ranked if c["overall_score"] >= 70)
        st.metric("✅ Qualified (≥70%)", qualified)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Two columns: leaderboard cards + bar chart
    col_cards, col_chart = st.columns([1, 1.5])

    with col_cards:
        st.markdown("### 🏅 Leaderboard")
        for c in ranked:
            rank = c.get("rank", "?")
            name = c.get("name", "Unknown")
            score = c.get("overall_score", 0)
            skills_preview = ", ".join(c.get("skills", [])[:4])
            exp = c.get("experience_years", 0)
            css_class = get_score_color(score)

            with st.expander(f"{get_rank_emoji(rank)} {name} — {score:.1f}%", expanded=(rank == 1)):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**🛠️ Skills:** {c.get('skill_match', 0):.1f}%")
                    st.markdown(f"**⏳ Exp.:** {c.get('experience_match', 0):.1f}%")
                with c2:
                    st.markdown(f"**🔗 Semantic:** {c.get('semantic_similarity', 0):.1f}%")
                    st.markdown(f"**🎓 Education:** {c.get('education_match', 0):.1f}%")
                st.markdown(f"**Experience:** {exp} yrs | **Education:** {c.get('education_level','N/A')}")
                if skills_preview:
                    st.markdown(f"**Top Skills:** {skills_preview}")

                if st.button("📊 View Radar", key=f"radar_btn_{rank}"):
                    st.session_state["selected_candidate"] = c
                    st.rerun()

    with col_chart:
        st.markdown("### 📊 Score Overview")
        st.plotly_chart(candidate_score_bar(ranked), use_container_width=True)

    # Radar for selected candidate
    selected = st.session_state.get("selected_candidate")
    if selected:
        st.markdown("---")
        col_r1, col_r2 = st.columns([1, 1])
        with col_r1:
            st.plotly_chart(score_breakdown_radar(selected), use_container_width=True)
        with col_r2:
            st.plotly_chart(score_components_grouped_bar(ranked), use_container_width=True)
    else:
        st.plotly_chart(score_components_grouped_bar(ranked), use_container_width=True)

    # Full Rankings Table
    st.markdown("### 📋 Full Rankings Table")
    df = pd.DataFrame([{
        "Rank": get_rank_emoji(c.get("rank", i+1)),
        "Name": c.get("name", "Unknown"),
        "Overall %": f"{c.get('overall_score', 0):.1f}",
        "Skills %": f"{c.get('skill_match', 0):.1f}",
        "Exp. %": f"{c.get('experience_match', 0):.1f}",
        "Semantic %": f"{c.get('semantic_similarity', 0):.1f}",
        "Edu. %": f"{c.get('education_match', 0):.1f}",
        "Exp. Yrs": c.get("experience_years", 0),
        "Education": c.get("education_level", "N/A"),
    } for i, c in enumerate(ranked)])
    st.dataframe(df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Chat
# ══════════════════════════════════════════════════════════════════════════════
def render_chat_tab():
    if not st.session_state.get("processing_done"):
        st.info("📤 Please upload and process documents first using the sidebar.")
        return

    supervisor: RecruitmentSupervisor = st.session_state.get("supervisor")
    memory: ConversationMemory = st.session_state["memory"]

    st.markdown("### 💬 Recruiter Copilot")
    st.markdown("""
    <div style="color:#9090C0;font-size:13px;margin-bottom:16px;">
    Ask anything about the candidates. The AI supervisor routes your query to the right specialist agent.
    </div>
    """, unsafe_allow_html=True)

    # Suggested queries
    st.markdown("**💡 Quick queries:**")
    suggestions = [
        "🏆 Rank all candidates",
        "🐍 Who knows Python?",
        "⚖️ Compare the top 2 candidates",
        "🎤 Generate interview questions",
        "📊 What skills are most common?",
        "🎯 Skill gap for top candidate",
        "💼 Recommend top 3 to hire",
    ]
    cols = st.columns(4)
    for i, sug in enumerate(suggestions[:8]):
        with cols[i % 4]:
            if st.button(sug, key=f"sug_{i}", use_container_width=True):
                st.session_state["prefill_query"] = sug.split(" ", 1)[1]
                st.rerun()

    st.markdown("---")

    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.get("chat_messages", []):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("agent"):
                    st.markdown(
                        f'<div class="agent-badge">🤖 {msg["agent"].replace("_", " ").title()}</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(msg["content"])

    # Chat input
    prefill = st.session_state.pop("prefill_query", "")
    user_input = st.chat_input(
        placeholder="Ask about candidates, rankings, skills, interviews...",
        key="chat_input",
    )
    if prefill and not user_input:
        user_input = prefill

    if user_input:
        # Display user message
        st.session_state["chat_messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                result = supervisor.invoke(
                    query=user_input,
                    candidates=st.session_state["candidates"],
                    jd_text=st.session_state["jd_text"],
                )
            agent_used = result.get("route", "")
            response = result.get("response", "")

            st.markdown(
                f'<div class="agent-badge">🤖 {agent_used.replace("_", " ").title()}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(response)

        st.session_state["chat_messages"].append({
            "role": "assistant",
            "content": response,
            "agent": agent_used,
        })
        memory.add_user(user_input)
        memory.add_assistant(response, agent_used=agent_used)

    # Clear chat
    if st.session_state.get("chat_messages"):
        if st.button("🗑️ Clear Chat", key="clear_chat"):
            st.session_state["chat_messages"] = []
            memory.clear()
            if supervisor:
                supervisor.clear_history()
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Dashboard
# ══════════════════════════════════════════════════════════════════════════════
def render_dashboard_tab():
    candidates = st.session_state.get("candidates", [])
    ranked = st.session_state.get("ranked", [])
    jd_text = st.session_state.get("jd_text", "")

    if not candidates:
        st.info("📤 Upload and process documents to see analytics.")
        return

    analytics = st.session_state.get("analytics_cache") or compute_analytics(candidates, jd_text)

    st.markdown("### 📊 Talent Analytics Dashboard")

    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("👥 Candidates", analytics.get("total_candidates", 0))
    with col2:
        st.metric("⏳ Avg Experience", f"{analytics.get('average_experience', 0)} yrs")
    with col3:
        top_skill = analytics.get("top_skills", [("N/A", 0)])[0][0]
        st.metric("🔥 Top Skill", top_skill.title())
    with col4:
        missing_count = len(analytics.get("commonly_missing_skills", []))
        st.metric("⚠️ Common Gaps", missing_count)

    st.markdown("---")

    # Row 1: Skill distribution + word cloud
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(skill_distribution_bar(candidates), use_container_width=True)
    with col_r:
        st.plotly_chart(wordcloud_figure(candidates), use_container_width=True)

    # Row 2: Experience + Education
    col_l2, col_r2 = st.columns(2)
    with col_l2:
        st.plotly_chart(experience_histogram(candidates), use_container_width=True)
    with col_r2:
        st.plotly_chart(education_pie(candidates), use_container_width=True)

    # Row 3: Skill gap heatmap + radar comparison
    if jd_text:
        st.plotly_chart(skill_gap_heatmap(candidates, jd_text), use_container_width=True)

    if ranked:
        st.plotly_chart(multi_radar_comparison(ranked[:5]), use_container_width=True)

    # Talent insights table
    st.markdown("### 🔍 Top Skills Summary")
    skill_df = pd.DataFrame(
        analytics.get("top_skills", [])[:15],
        columns=["Skill", "Candidates"],
    )
    skill_df["Coverage %"] = (skill_df["Candidates"] / len(candidates) * 100).round(1)
    st.dataframe(skill_df, use_container_width=True, hide_index=True)

    if analytics.get("commonly_missing_skills"):
        st.markdown("### ⚠️ Most Common Skill Gaps (vs JD)")
        gap_df = pd.DataFrame(
            analytics["commonly_missing_skills"],
            columns=["Missing Skill", "# Candidates Lacking"],
        )
        st.dataframe(gap_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Compare Candidates
# ══════════════════════════════════════════════════════════════════════════════
def render_compare_tab():
    candidates = st.session_state.get("candidates", [])
    jd_text = st.session_state.get("jd_text", "")
    store = st.session_state.get("store")

    if not candidates:
        st.info("📤 Upload and process documents to compare candidates.")
        return

    st.markdown("### ⚖️ Candidate Comparison")
    names = [c["name"] for c in candidates]

    col_a, col_b = st.columns(2)
    with col_a:
        cand_a_name = st.selectbox("Candidate A", names, index=0, key="cmp_a")
    with col_b:
        cand_b_name = st.selectbox("Candidate B", names, index=min(1, len(names)-1), key="cmp_b")

    extra_names = st.multiselect("Add more candidates to compare", [n for n in names if n not in [cand_a_name, cand_b_name]], key="cmp_extra")

    compare_names = [cand_a_name, cand_b_name] + extra_names

    if st.button("⚖️ Compare Selected Candidates", use_container_width=True, key="cmp_btn"):
        to_compare = [c for c in candidates if c["name"] in compare_names]

        if len(to_compare) < 2:
            st.warning("Select at least 2 different candidates.")
            return

        # Visual radar comparison
        ranked_subset = [c for c in st.session_state.get("ranked", []) if c["name"] in compare_names]
        if len(ranked_subset) >= 2:
            st.plotly_chart(multi_radar_comparison(ranked_subset), use_container_width=True)

        # Structured comparison table
        st.markdown("#### 📋 Attribute Comparison")
        rows = []
        attrs = [
            ("🎓 Education", "education_level"),
            ("⏳ Experience (yrs)", "experience_years"),
            ("📧 Email", "email"),
        ]
        for label, key in attrs:
            row = {"Attribute": label}
            for c in to_compare:
                row[c["name"]] = str(c.get(key, "N/A"))
            rows.append(row)

        # Skills comparison
        all_skills_union = set()
        for c in to_compare:
            all_skills_union.update(c.get("skills", []))

        for skill in sorted(all_skills_union)[:20]:
            row = {"Attribute": f"🔧 {skill.title()}"}
            for c in to_compare:
                row[c["name"]] = "✅" if skill in c.get("skills", []) else "❌"
            rows.append(row)

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # LLM-generated comparison summary
        st.markdown("#### 🤖 AI Comparison Summary")
        supervisor = st.session_state.get("supervisor")
        if supervisor:
            with st.spinner("🤖 Generating comparison..."):
                query = f"Compare {' and '.join(compare_names)} for this job role"
                result = supervisor.invoke(query, candidates, jd_text)
                st.markdown(result["response"])


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Skill Gap
# ══════════════════════════════════════════════════════════════════════════════
def render_skill_gap_tab():
    candidates = st.session_state.get("candidates", [])
    jd_text = st.session_state.get("jd_text", "")

    if not candidates:
        st.info("📤 Upload and process documents first.")
        return

    st.markdown("### 🎯 Skill Gap Analysis")
    names = [c["name"] for c in candidates]
    selected = st.selectbox("Select Candidate", names, key="gap_select")

    if st.button("🎯 Analyze Skill Gap", use_container_width=True, key="gap_btn"):
        candidate = next((c for c in candidates if c["name"] == selected), None)
        if not candidate:
            st.error("Candidate not found.")
            return

        from ranking.scoring import get_skill_gaps
        gaps = get_skill_gaps(candidate.get("skills", []), jd_text)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### ✅ Matched Skills")
            if gaps["matched_skills"]:
                for skill in gaps["matched_skills"]:
                    st.markdown(f"✅ `{skill}`")
            else:
                st.info("No matched skills found")

        with col_r:
            st.markdown("#### ❌ Missing Skills")
            if gaps["missing_skills"]:
                for skill in gaps["missing_skills"]:
                    st.markdown(f"❌ `{skill}`")
            else:
                st.success("No skill gaps — excellent match!")

        # Match percentage
        total_jd = len(gaps["all_jd_skills"])
        matched = len(gaps["matched_skills"])
        if total_jd:
            pct = matched / total_jd * 100
            st.progress(pct / 100, text=f"Skill Coverage: {pct:.1f}% ({matched}/{total_jd} JD skills)")

        # LLM learning roadmap
        st.markdown("#### 🗺️ AI Learning Roadmap")
        supervisor = st.session_state.get("supervisor")
        if supervisor:
            with st.spinner("🤖 Generating learning roadmap..."):
                result = supervisor.invoke(
                    f"Skill gap analysis and learning roadmap for {selected}",
                    candidates, jd_text,
                )
                st.markdown(result["response"])


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Interview Questions
# ══════════════════════════════════════════════════════════════════════════════
def render_interview_tab():
    candidates = st.session_state.get("candidates", [])
    jd_text = st.session_state.get("jd_text", "")

    if not candidates:
        st.info("📤 Upload and process documents first.")
        return

    st.markdown("### 🎤 Interview Question Generator")
    names = [c["name"] for c in candidates]
    selected = st.selectbox("Select Candidate", names, key="interview_select")

    question_types = st.multiselect(
        "Question Types",
        ["Technical", "Experience-Based", "Behavioral", "Skill Gap Probing"],
        default=["Technical", "Experience-Based", "Behavioral"],
        key="q_types",
    )
    num_questions = st.slider("Number of questions per category", 2, 8, 4, key="q_num")

    if st.button("🎤 Generate Interview Questions", use_container_width=True, key="interview_btn"):
        supervisor = st.session_state.get("supervisor")
        if supervisor:
            with st.spinner(f"🤖 Generating questions for {selected}..."):
                result = supervisor.invoke(
                    f"Generate {num_questions} {', '.join(question_types)} interview questions for {selected}",
                    candidates, jd_text,
                )
                st.markdown(result["response"])

                # Download button
                st.download_button(
                    "📥 Download Questions (.txt)",
                    data=result["response"],
                    file_name=f"interview_questions_{selected.replace(' ', '_')}.txt",
                    mime="text/plain",
                    key="download_qs",
                )


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Export Report
# ══════════════════════════════════════════════════════════════════════════════
def render_export_tab():
    ranked = st.session_state.get("ranked", [])
    jd_text = st.session_state.get("jd_text", "")

    if not ranked:
        st.info("📤 Process candidates first to export a report.")
        return

    st.markdown("### 📥 Export Shortlist Report")

    col_l, col_r = st.columns(2)
    with col_l:
        report_title = st.text_input(
            "Report Title",
            value="Candidate Shortlist Report",
            key="report_title",
        )
        top_n = st.slider("Include Top N Candidates", 1, len(ranked), min(5, len(ranked)), key="top_n")

    with col_r:
        st.markdown("#### Report Preview")
        st.markdown(f"**Title:** {report_title}")
        st.markdown(f"**Candidates:** Top {top_n}")
        st.markdown(f"**Format:** PDF")
        st.markdown(f"**Generated by:** Groq AI ({LLM_MODEL})")

    shortlist = ranked[:top_n]

    # Preview table
    st.markdown("#### 📋 Shortlisted Candidates")
    df = pd.DataFrame([{
        "Rank": get_rank_emoji(c.get("rank", i+1)),
        "Name": c.get("name", "Unknown"),
        "Score": f"{c.get('overall_score', 0):.1f}%",
        "Experience": f"{c.get('experience_years', 0)} yrs",
        "Education": c.get("education_level", "N/A"),
    } for i, c in enumerate(shortlist)])
    st.dataframe(df, use_container_width=True, hide_index=True)

    col_pdf, col_csv = st.columns(2)

    with col_pdf:
        if st.button("📄 Generate PDF Report", use_container_width=True, key="gen_pdf"):
            with st.spinner("Generating PDF..."):
                try:
                    pdf_bytes = generate_shortlist_pdf(shortlist, jd_text, report_title)
                    st.download_button(
                        "📥 Download PDF",
                        data=pdf_bytes,
                        file_name=f"recruitment_report_{report_title.replace(' ', '_')}.pdf",
                        mime="application/pdf",
                        key="dl_pdf",
                    )
                    st.success("✅ PDF ready for download!")
                except Exception as e:
                    st.error(f"PDF generation failed: {e}")

    with col_csv:
        if st.button("📊 Export CSV", use_container_width=True, key="gen_csv"):
            csv_df = pd.DataFrame([{
                "Rank": c.get("rank"),
                "Name": c.get("name"),
                "Overall Score": c.get("overall_score"),
                "Skill Match": c.get("skill_match"),
                "Experience Match": c.get("experience_match"),
                "Semantic Similarity": c.get("semantic_similarity"),
                "Education Match": c.get("education_match"),
                "Experience Years": c.get("experience_years"),
                "Education Level": c.get("education_level"),
                "Email": c.get("email", ""),
                "Skills": ", ".join(c.get("skills", [])[:15]),
            } for c in shortlist])
            csv_bytes = csv_df.to_csv(index=False).encode()
            st.download_button(
                "📥 Download CSV",
                data=csv_bytes,
                file_name="recruitment_shortlist.csv",
                mime="text/csv",
                key="dl_csv",
            )


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Candidate Profiles
# ══════════════════════════════════════════════════════════════════════════════
def render_profiles_tab():
    candidates = st.session_state.get("candidates", [])
    ranked = st.session_state.get("ranked", [])

    if not candidates:
        st.info("📤 Upload and process documents first.")
        return

    # Merge scores into profiles
    score_map = {c["name"]: c for c in ranked}

    st.markdown("### 👤 Candidate Profiles")

    for c in candidates:
        name = c.get("name", "Unknown")
        scores = score_map.get(name, {})
        overall = scores.get("overall_score", 0)
        rank = scores.get("rank", "?")

        with st.expander(f"{get_rank_emoji(rank) if isinstance(rank, int) else rank}  {name}  —  {overall:.1f}%", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"**📧 Email:** {c.get('email', 'N/A')}")
                st.markdown(f"**📞 Phone:** {c.get('phone', 'N/A')}")
                st.markdown(f"**🎓 Education:** {c.get('education_level', 'N/A')}")
                st.markdown(f"**📚 Field:** {c.get('education_field', 'N/A')}")
            with col2:
                st.markdown(f"**⏳ Experience:** {c.get('experience_years', 0)} years")
                roles = c.get("experience_roles", [])
                st.markdown(f"**💼 Roles:** {', '.join(roles[:3]) or 'N/A'}")
                companies = c.get("companies", [])
                st.markdown(f"**🏢 Companies:** {', '.join(companies[:3]) or 'N/A'}")
            with col3:
                if scores:
                    st.markdown(f"**🏆 Overall Score:** {overall:.1f}%")
                    st.markdown(f"**🛠️ Skill Match:** {scores.get('skill_match', 0):.1f}%")
                    st.markdown(f"**🔗 Semantic:** {scores.get('semantic_similarity', 0):.1f}%")

            # Skills
            skills = c.get("skills", [])
            if skills:
                st.markdown("**🛠️ Skills:**")
                skill_md = " ".join([f"`{s}`" for s in skills[:20]])
                st.markdown(skill_md)

            # Summary
            summary = c.get("summary", "")
            if summary:
                st.markdown(f"**📝 Summary:** {summary[:400]}")

            # Radar chart for this candidate
            if scores:
                st.plotly_chart(score_breakdown_radar(scores), use_container_width=True, key=f"radar_{name}")


# ══════════════════════════════════════════════════════════════════════════════
# Main Layout
# ══════════════════════════════════════════════════════════════════════════════
def main():
    render_sidebar()

    # Hero header
    st.markdown("""
    <div style="padding: 8px 0 24px 0;">
        <div class="hero-title">🤖 Recruitment Intelligence Platform</div>
        <div class="hero-subtitle">
            Agentic AI • RAG Pipeline • LangGraph Multi-Agent • Groq LLM
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Status banner
    if not st.session_state.get("processing_done"):
        st.markdown("""
        <div style="background:linear-gradient(135deg,rgba(108,99,255,0.1),rgba(67,232,216,0.05));
                    border:1px solid rgba(108,99,255,0.25);border-radius:12px;
                    padding:16px 20px;margin-bottom:20px;">
            <b>👋 Welcome!</b> Upload a <b>Job Description</b> and <b>candidate resumes</b> in the sidebar,
            then click <b>Process & Analyze</b> to start.<br>
            <span style="color:#9090C0;font-size:13px;">
                Supports PDF, DOCX files. Powered by Groq AI + ChromaDB + sentence-transformers.
            </span>
        </div>
        """, unsafe_allow_html=True)

    # Main tabs
    tabs = st.tabs([
        "🏆 Rankings",
        "💬 Recruiter Chat",
        "📊 Analytics",
        "⚖️ Compare",
        "🎯 Skill Gap",
        "🎤 Interview Qs",
        "👤 Profiles",
        "📥 Export",
    ])

    with tabs[0]:
        render_rankings_tab()
    with tabs[1]:
        render_chat_tab()
    with tabs[2]:
        render_dashboard_tab()
    with tabs[3]:
        render_compare_tab()
    with tabs[4]:
        render_skill_gap_tab()
    with tabs[5]:
        render_interview_tab()
    with tabs[6]:
        render_profiles_tab()
    with tabs[7]:
        render_export_tab()


if __name__ == "__main__":
    main()
