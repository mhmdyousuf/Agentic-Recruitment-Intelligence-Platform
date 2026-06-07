"""
LangGraph Supervisor — Multi-agent orchestrator.
Routes recruiter queries to the appropriate specialist agent.
"""
import logging
import re
from typing import TypedDict, Annotated, Any
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_groq import ChatGroq

from agents.retrieval_agent import run_retrieval_agent
from agents.ranking_agent import run_ranking_agent
from agents.comparison_agent import run_comparison_agent
from agents.interview_agent import run_interview_agent
from agents.skill_gap_agent import run_skill_gap_agent
from agents.analytics_agent import run_analytics_agent
from prompts.prompts import SUPERVISOR_ROUTE_PROMPT, HIRING_SYSTEM
from config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS

logger = logging.getLogger(__name__)


# ── Routing Keywords ──────────────────────────────────────────────────────────
ROUTING_KEYWORDS = {
    "ranking_agent": [
        "rank", "ranking", "leaderboard", "top candidate", "best candidate",
        "score", "scored", "who is best", "who ranked", "highest score",
        "lowest score", "order", "sort",
    ],
    "comparison_agent": [
        "compare", "comparison", "vs", "versus", "difference between",
        "side by side", "who is better", "contrast",
    ],
    "interview_agent": [
        "interview", "question", "ask", "generate question",
        "interview prep", "screening question", "assess",
    ],
    "skill_gap_agent": [
        "skill gap", "missing skill", "gap analysis", "what is missing",
        "lacks", "doesn't have", "need to learn", "upskill", "learning path",
        "skill missing", "not qualified",
    ],
    "analytics_agent": [
        "analytics", "statistics", "trend", "distribution", "common skill",
        "most candidates", "how many", "percentage", "insight", "overview",
        "talent", "workforce",
    ],
    "hiring_agent": [
        "recommend", "hire", "shortlist", "final decision", "should i hire",
        "who to hire", "best fit", "hiring recommendation", "top 3",
    ],
}


def _keyword_route(query: str) -> str:
    """Fast keyword-based routing before calling LLM."""
    query_lower = query.lower()
    scores = {agent: 0 for agent in ROUTING_KEYWORDS}
    for agent, keywords in ROUTING_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                scores[agent] += 1
    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    return "retrieval_agent"  # Default


def _llm_route(query: str, llm) -> str:
    """Use LLM for ambiguous routing decisions."""
    try:
        messages = [
            SystemMessage(content=SUPERVISOR_ROUTE_PROMPT.format(query=query)),
            HumanMessage(content=query),
        ]
        response = llm.invoke(messages)
        route = response.content.strip().lower()
        # Validate it's a known agent
        valid = list(ROUTING_KEYWORDS.keys()) + ["retrieval_agent"]
        for v in valid:
            if v.replace("_", "") in route.replace("_", ""):
                return v
        return "retrieval_agent"
    except Exception:
        return _keyword_route(query)


def get_llm() -> ChatGroq:
    """Create Groq LLM instance."""
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )


class RecruitmentState(TypedDict):
    """State passed through the LangGraph pipeline."""
    query: str
    candidates: list[dict]
    jd_text: str
    route: str
    response: str
    history: list[dict]


class RecruitmentSupervisor:
    """
    Multi-agent supervisor for the Recruitment Intelligence Platform.
    Routes queries to specialist agents and manages conversation history.
    """

    def __init__(self, store):
        self.store = store
        self.llm = get_llm()
        self.conversation_history: list[dict] = []

    def route(self, query: str) -> str:
        """Determine which agent to call."""
        # Fast keyword routing
        route = _keyword_route(query)
        # For ambiguous cases, use LLM routing
        if route == "retrieval_agent" and len(query.split()) > 5:
            route = _llm_route(query, self.llm)
        logger.info(f"Routing to: {route}")
        return route

    def invoke(
        self,
        query: str,
        candidates: list[dict],
        jd_text: str,
    ) -> dict[str, Any]:
        """
        Main entrypoint. Routes query and returns agent response.
        """
        route = self.route(query)

        # Build context-aware query with history
        history_context = ""
        if self.conversation_history:
            recent = self.conversation_history[-3:]  # Last 3 turns
            history_context = "\n".join(
                f"[{h['role'].upper()}]: {h['content'][:200]}" for h in recent
            )

        enriched_query = f"{history_context}\n\nCurrent Query: {query}" if history_context else query

        # Dispatch to agent
        response = self._dispatch(route, enriched_query, candidates, jd_text, query)

        # Update history
        self.conversation_history.append({"role": "user", "content": query})
        self.conversation_history.append({"role": "assistant", "content": response})

        return {
            "route": route,
            "response": response,
            "query": query,
        }

    def _dispatch(
        self,
        route: str,
        query: str,
        candidates: list[dict],
        jd_text: str,
        original_query: str,
    ) -> str:
        """Dispatch to the correct agent."""
        kwargs = {
            "query": query,
            "store": self.store,
            "llm": self.llm,
            "candidates": candidates,
            "jd_text": jd_text,
        }

        dispatch_map = {
            "ranking_agent": run_ranking_agent,
            "retrieval_agent": run_retrieval_agent,
            "comparison_agent": run_comparison_agent,
            "interview_agent": run_interview_agent,
            "skill_gap_agent": run_skill_gap_agent,
            "analytics_agent": run_analytics_agent,
            "hiring_agent": self._run_hiring_agent,
        }

        agent_fn = dispatch_map.get(route, run_retrieval_agent)

        if route == "hiring_agent":
            return self._run_hiring_agent(query, candidates, jd_text)

        return agent_fn(**kwargs)

    def _run_hiring_agent(self, query: str, candidates: list[dict], jd_text: str) -> str:
        """Hiring recommendation agent."""
        try:
            from ranking.scoring import rank_candidates
            ranked = rank_candidates(candidates, jd_text, self.store)

            candidates_data = ""
            for c in ranked[:8]:
                candidates_data += f"""
#{c['rank']} {c['name']} — Score: {c['overall_score']}%
  Skills: {', '.join(c.get('skills', [])[:8])}
  Experience: {c.get('experience_years', 0)} yrs | Education: {c.get('education_level', 'N/A')}
  Skill Match: {c['skill_match']}% | Semantic: {c['semantic_similarity']}%
"""

            messages = [
                SystemMessage(content=HIRING_SYSTEM.format(
                    jd_summary=jd_text[:600],
                    candidates_data=candidates_data,
                    query=query,
                )),
                HumanMessage(content=query),
            ]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"❌ Hiring agent error: {str(e)}"

    def clear_history(self):
        """Reset conversation history."""
        self.conversation_history = []
