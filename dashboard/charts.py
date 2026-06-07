"""
Plotly chart generators for the Recruiter Analytics Dashboard.
All functions return Plotly figures ready for st.plotly_chart().
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from collections import Counter
from typing import Any

# ── Design Tokens ─────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#6C63FF",
    "secondary": "#FF6584",
    "accent": "#43E8D8",
    "success": "#2ECC71",
    "warning": "#F39C12",
    "danger": "#E74C3C",
    "bg": "#0F0F1A",
    "card": "#1A1A2E",
    "text": "#E0E0FF",
}

GRADIENT_COLORS = [
    "#6C63FF", "#43E8D8", "#FF6584", "#F39C12", "#2ECC71",
    "#9B59B6", "#E74C3C", "#1ABC9C", "#3498DB", "#E67E22",
]

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,15,26,0.6)",
    font=dict(family="Inter, sans-serif", color="#E0E0FF", size=12),
    margin=dict(l=40, r=40, t=50, b=40),
)


def candidate_score_bar(ranked_candidates: list[dict]) -> go.Figure:
    """Horizontal bar chart of candidate overall scores."""
    if not ranked_candidates:
        return _empty_figure("No candidates ranked yet")

    names = [c.get("name", "Unknown") for c in ranked_candidates]
    scores = [c.get("overall_score", 0) for c in ranked_candidates]
    colors = [GRADIENT_COLORS[i % len(GRADIENT_COLORS)] for i in range(len(names))]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        text=[f"{s}%" for s in scores],
        textposition="outside",
        textfont=dict(color="#E0E0FF", size=13, family="Inter"),
        hovertemplate="<b>%{y}</b><br>Score: %{x}%<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="🏆 Candidate Rankings", font=dict(size=16, color="#6C63FF")),
        xaxis=dict(
            range=[0, 110],
            gridcolor="rgba(255,255,255,0.05)",
            title="Overall Match Score (%)",
            title_font_color="#E0E0FF",
        ),
        yaxis=dict(autorange="reversed", gridcolor="rgba(255,255,255,0.05)"),
        height=max(300, len(names) * 55),
        showlegend=False,
    )
    return fig


def score_breakdown_radar(candidate: dict) -> go.Figure:
    """Radar chart showing the 4 score dimensions for a candidate."""
    categories = ["Skill Match", "Experience", "Semantic Sim.", "Education"]
    values = [
        candidate.get("skill_match", 0),
        candidate.get("experience_match", 0),
        candidate.get("semantic_similarity", 0),
        candidate.get("education_match", 0),
    ]
    # Close the polygon
    values_closed = values + [values[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(108,99,255,0.25)",
        line=dict(color="#6C63FF", width=2),
        marker=dict(color="#43E8D8", size=8),
        name=candidate.get("name", "Candidate"),
        hovertemplate="%{theta}: %{r:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(
            text=f"📊 {candidate.get('name', 'Candidate')} — Score Breakdown",
            font=dict(size=14, color="#6C63FF"),
        ),
        polar=dict(
            bgcolor="rgba(26,26,46,0.8)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor="rgba(255,255,255,0.1)",
                tickfont=dict(color="#E0E0FF", size=10),
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.1)",
                tickfont=dict(color="#E0E0FF", size=11),
            ),
        ),
        showlegend=False,
        height=380,
    )
    return fig


def multi_radar_comparison(candidates: list[dict]) -> go.Figure:
    """Overlay radar chart comparing multiple candidates."""
    fig = go.Figure()
    categories = ["Skill Match", "Experience", "Semantic Sim.", "Education"]
    categories_closed = categories + [categories[0]]

    for i, c in enumerate(candidates[:5]):
        values = [
            c.get("skill_match", 0),
            c.get("experience_match", 0),
            c.get("semantic_similarity", 0),
            c.get("education_match", 0),
        ]
        values_closed = values + [values[0]]
        color = GRADIENT_COLORS[i]

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor=color.replace(")", ",0.15)").replace("rgb", "rgba") if color.startswith("rgb") else f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.15)",
            line=dict(color=color, width=2),
            name=c.get("name", f"Candidate {i+1}"),
            hovertemplate="%{theta}: %{r:.1f}%<extra></extra>",
        ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="🔭 Candidate Comparison Radar", font=dict(size=16, color="#6C63FF")),
        polar=dict(
            bgcolor="rgba(26,26,46,0.8)",
            radialaxis=dict(
                visible=True, range=[0, 100],
                gridcolor="rgba(255,255,255,0.1)",
                tickfont=dict(color="#E0E0FF", size=10),
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.1)",
                tickfont=dict(color="#E0E0FF", size=11),
            ),
        ),
        legend=dict(
            font=dict(color="#E0E0FF"),
            bgcolor="rgba(26,26,46,0.8)",
            bordercolor="rgba(255,255,255,0.1)",
        ),
        height=420,
    )
    return fig


def skill_distribution_bar(candidates: list[dict], top_n: int = 15) -> go.Figure:
    """Bar chart of top skills across all candidates."""
    if not candidates:
        return _empty_figure("No candidates loaded")

    all_skills = []
    for c in candidates:
        all_skills.extend(c.get("skills", []))

    if not all_skills:
        return _empty_figure("No skills extracted")

    counts = Counter(all_skills).most_common(top_n)
    skills, freqs = zip(*counts)
    pcts = [f * 100 / len(candidates) for f in freqs]

    fig = go.Figure(go.Bar(
        x=list(skills),
        y=pcts,
        marker=dict(
            color=GRADIENT_COLORS * (len(skills) // len(GRADIENT_COLORS) + 1),
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        text=[f"{p:.0f}%" for p in pcts],
        textposition="outside",
        textfont=dict(color="#E0E0FF", size=11),
        hovertemplate="<b>%{x}</b><br>%{y:.1f}% of candidates<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="🛠️ Skill Distribution Across Candidates", font=dict(size=16, color="#6C63FF")),
        xaxis=dict(
            tickangle=-35,
            gridcolor="rgba(255,255,255,0.05)",
            title_font_color="#E0E0FF",
        ),
        yaxis=dict(
            title="% of Candidates",
            gridcolor="rgba(255,255,255,0.05)",
            title_font_color="#E0E0FF",
        ),
        height=420,
        showlegend=False,
    )
    return fig


def experience_histogram(candidates: list[dict]) -> go.Figure:
    """Histogram of years of experience."""
    if not candidates:
        return _empty_figure("No candidates loaded")

    years = [c.get("experience_years", 0) for c in candidates]

    fig = go.Figure(go.Histogram(
        x=years,
        nbinsx=10,
        marker=dict(
            color="#6C63FF",
            line=dict(color="rgba(255,255,255,0.2)", width=1),
            opacity=0.85,
        ),
        hovertemplate="Experience: %{x} yrs<br>Count: %{y}<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="⏳ Experience Distribution", font=dict(size=16, color="#6C63FF")),
        xaxis=dict(
            title="Years of Experience",
            gridcolor="rgba(255,255,255,0.05)",
            title_font_color="#E0E0FF",
        ),
        yaxis=dict(
            title="Number of Candidates",
            gridcolor="rgba(255,255,255,0.05)",
            title_font_color="#E0E0FF",
        ),
        height=340,
        bargap=0.1,
    )
    return fig


def education_pie(candidates: list[dict]) -> go.Figure:
    """Donut chart of education level distribution."""
    if not candidates:
        return _empty_figure("No candidates loaded")

    edu_counts = Counter(c.get("education_level", "Not Specified") for c in candidates)

    fig = go.Figure(go.Pie(
        labels=list(edu_counts.keys()),
        values=list(edu_counts.values()),
        hole=0.55,
        marker=dict(
            colors=GRADIENT_COLORS[:len(edu_counts)],
            line=dict(color="#0F0F1A", width=3),
        ),
        textfont=dict(color="#E0E0FF", size=12),
        hovertemplate="<b>%{label}</b><br>%{value} candidates (%{percent})<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="🎓 Education Distribution", font=dict(size=16, color="#6C63FF")),
        legend=dict(
            font=dict(color="#E0E0FF"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=360,
    )
    return fig


def score_components_grouped_bar(ranked_candidates: list[dict]) -> go.Figure:
    """Grouped bar showing 4 score components per candidate."""
    if not ranked_candidates:
        return _empty_figure("No ranked candidates")

    names = [c.get("name", "?") for c in ranked_candidates[:8]]
    components = {
        "Skill Match": [c.get("skill_match", 0) for c in ranked_candidates[:8]],
        "Experience": [c.get("experience_match", 0) for c in ranked_candidates[:8]],
        "Semantic": [c.get("semantic_similarity", 0) for c in ranked_candidates[:8]],
        "Education": [c.get("education_match", 0) for c in ranked_candidates[:8]],
    }
    component_colors = ["#6C63FF", "#43E8D8", "#FF6584", "#F39C12"]

    fig = go.Figure()
    for (comp, values), color in zip(components.items(), component_colors):
        fig.add_trace(go.Bar(
            name=comp,
            x=names,
            y=values,
            marker_color=color,
            opacity=0.85,
            hovertemplate=f"<b>%{{x}}</b><br>{comp}: %{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="📈 Score Breakdown by Candidate", font=dict(size=16, color="#6C63FF")),
        barmode="group",
        xaxis=dict(
            tickangle=-25,
            gridcolor="rgba(255,255,255,0.05)",
        ),
        yaxis=dict(
            title="Score (%)",
            gridcolor="rgba(255,255,255,0.05)",
            range=[0, 110],
            title_font_color="#E0E0FF",
        ),
        legend=dict(
            font=dict(color="#E0E0FF"),
            bgcolor="rgba(26,26,46,0.8)",
            bordercolor="rgba(255,255,255,0.1)",
        ),
        height=420,
    )
    return fig


def skill_gap_heatmap(candidates: list[dict], jd_text: str) -> go.Figure:
    """Heatmap showing skill presence/absence across candidates."""
    if not candidates or not jd_text:
        return _empty_figure("Upload JD and resumes first")

    from ranking.scoring import get_skill_gaps
    # Gather top JD skills
    sample_gaps = get_skill_gaps([], jd_text)
    jd_skills = sample_gaps.get("all_jd_skills", [])[:15]

    if not jd_skills:
        return _empty_figure("No skills detected in JD")

    names = [c.get("name", "?") for c in candidates[:10]]
    matrix = []
    for c in candidates[:10]:
        row = []
        cand_skills = set(s.lower() for s in c.get("skills", []))
        for skill in jd_skills:
            row.append(1 if skill in cand_skills else 0)
        matrix.append(row)

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=jd_skills,
        y=names,
        colorscale=[[0, "#1A1A2E"], [1, "#6C63FF"]],
        showscale=False,
        text=[["✓" if v else "✗" for v in row] for row in matrix],
        texttemplate="%{text}",
        textfont=dict(size=14, color="white"),
        hovertemplate="<b>%{y}</b><br>%{x}: %{text}<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="🗺️ Skill Coverage Heatmap", font=dict(size=16, color="#6C63FF")),
        xaxis=dict(tickangle=-30, tickfont=dict(size=10)),
        yaxis=dict(tickfont=dict(size=11)),
        height=max(300, len(names) * 45 + 100),
    )
    return fig


def wordcloud_figure(candidates: list[dict]) -> go.Figure:
    """Scatter plot styled as a word cloud for top skills."""
    if not candidates:
        return _empty_figure("No candidates loaded")

    all_skills = []
    for c in candidates:
        all_skills.extend(c.get("skills", []))

    if not all_skills:
        return _empty_figure("No skills extracted")

    import random
    import math
    counts = Counter(all_skills).most_common(30)
    max_count = counts[0][1] if counts else 1

    x_vals, y_vals, sizes, texts, colors_list = [], [], [], [], []
    for i, (skill, count) in enumerate(counts):
        angle = i * (2 * math.pi / len(counts))
        radius = 0.3 + 0.6 * (1 - count / max_count)
        x_vals.append(radius * math.cos(angle) + random.uniform(-0.05, 0.05))
        y_vals.append(radius * math.sin(angle) + random.uniform(-0.05, 0.05))
        sizes.append(max(12, int(60 * count / max_count)))
        texts.append(skill)
        colors_list.append(GRADIENT_COLORS[i % len(GRADIENT_COLORS)])

    fig = go.Figure(go.Scatter(
        x=x_vals,
        y=y_vals,
        mode="text",
        text=texts,
        textfont=dict(size=sizes, color=colors_list, family="Inter"),
        hovertemplate="<b>%{text}</b><extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text="☁️ Skills Word Cloud", font=dict(size=16, color="#6C63FF")),
        xaxis=dict(visible=False, range=[-1.2, 1.2]),
        yaxis=dict(visible=False, range=[-1.2, 1.2]),
        height=380,
    )
    return fig


def _empty_figure(message: str) -> go.Figure:
    """Return an empty placeholder figure."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=16, color="#6C63FF"),
    )
    fig.update_layout(
        **CHART_LAYOUT,
        height=300,
    )
    return fig
