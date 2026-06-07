"""
PDF Report Exporter using ReportLab.
Generates a professional shortlist PDF with candidate profiles, scores, and rankings.
"""
import io
from datetime import datetime
from typing import Any


def generate_shortlist_pdf(
    ranked_candidates: list[dict],
    jd_text: str,
    title: str = "Recruitment Shortlist Report",
) -> bytes:
    """
    Generate a PDF report for the shortlisted candidates.

    Args:
        ranked_candidates: List of scored + ranked candidate dicts
        jd_text: Job description text
        title: Report title

    Returns:
        PDF bytes ready for download
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table,
        TableStyle, HRFlowable, PageBreak,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#4A3F8C"),
        spaceAfter=8,
        alignment=TA_CENTER,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#666699"),
        spaceAfter=4,
        alignment=TA_CENTER,
    )
    section_style = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=colors.HexColor("#4A3F8C"),
        spaceBefore=16,
        spaceAfter=6,
        borderPad=4,
    )
    candidate_title_style = ParagraphStyle(
        "CandidateTitle",
        parent=styles["Heading3"],
        fontSize=13,
        textColor=colors.HexColor("#2C3E50"),
        spaceBefore=12,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#333333"),
        spaceAfter=3,
        leading=14,
    )
    small_style = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#555555"),
        spaceAfter=2,
    )

    story = []

    # ── Header ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph("🤖 Agentic Recruitment Intelligence Platform", title_style))
    story.append(Paragraph(title, subtitle_style))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
        subtitle_style,
    ))
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#4A3F8C")))
    story.append(Spacer(1, 0.5*cm))

    # ── Summary Stats ─────────────────────────────────────────────────────────
    story.append(Paragraph("📊 Summary", section_style))
    if ranked_candidates:
        avg_score = sum(c.get("overall_score", 0) for c in ranked_candidates) / len(ranked_candidates)
        top_score = ranked_candidates[0].get("overall_score", 0)
        summary_data = [
            ["Metric", "Value"],
            ["Total Candidates Evaluated", str(len(ranked_candidates))],
            ["Top Candidate Score", f"{top_score:.1f}%"],
            ["Average Match Score", f"{avg_score:.1f}%"],
            ["Top Candidate", ranked_candidates[0].get("name", "N/A")],
        ]
        summary_table = Table(summary_data, colWidths=[9*cm, 8*cm])
        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4A3F8C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 11),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8F8FF"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCDD")),
            ("FONTSIZE", (0, 1), (-1, -1), 10),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.5*cm))

    # ── Rankings Table ────────────────────────────────────────────────────────
    story.append(Paragraph("🏆 Candidate Rankings", section_style))
    headers = ["Rank", "Name", "Overall", "Skills", "Experience", "Semantic", "Education"]
    ranking_data = [headers]
    for c in ranked_candidates:
        ranking_data.append([
            f"#{c.get('rank', '?')}",
            c.get("name", "Unknown"),
            f"{c.get('overall_score', 0):.1f}%",
            f"{c.get('skill_match', 0):.1f}%",
            f"{c.get('experience_match', 0):.1f}%",
            f"{c.get('semantic_similarity', 0):.1f}%",
            f"{c.get('education_match', 0):.1f}%",
        ])

    col_widths = [1.5*cm, 4*cm, 2.2*cm, 2.2*cm, 2.5*cm, 2.2*cm, 2.4*cm]
    ranking_table = Table(ranking_data, colWidths=col_widths)
    ranking_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4A3F8C")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F0F0FF"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCDD")),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
        # Highlight top 3
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#FFD700") if len(ranking_data) > 1 else colors.white),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#C0C0C0") if len(ranking_data) > 2 else colors.white),
        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#CD7F32") if len(ranking_data) > 3 else colors.white),
    ]))
    story.append(ranking_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Individual Profiles ───────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("👤 Candidate Profiles", section_style))

    for c in ranked_candidates:
        name = c.get("name", "Unknown")
        story.append(Paragraph(
            f"#{c.get('rank', '?')} — {name} | Overall: {c.get('overall_score', 0):.1f}%",
            candidate_title_style,
        ))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CCCCDD")))

        # Profile table
        profile_data = [
            ["Education", c.get("education_level", "N/A")],
            ["Experience", f"{c.get('experience_years', 0)} years"],
            ["Roles", ", ".join(c.get("experience_roles", [])[:3]) or "N/A"],
            ["Email", c.get("email", "N/A")],
        ]
        profile_table = Table(profile_data, colWidths=[4*cm, 13*cm])
        profile_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#4A3F8C")),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#F8F8FF"), colors.white]),
        ]))
        story.append(profile_table)

        # Skills
        skills = c.get("skills", [])[:20]
        if skills:
            story.append(Paragraph(
                f"<b>Skills:</b> {', '.join(skills)}",
                small_style,
            ))

        # Score breakdown
        scores_text = (
            f"<b>Skill Match:</b> {c.get('skill_match', 0):.1f}% | "
            f"<b>Experience:</b> {c.get('experience_match', 0):.1f}% | "
            f"<b>Semantic:</b> {c.get('semantic_similarity', 0):.1f}% | "
            f"<b>Education:</b> {c.get('education_match', 0):.1f}%"
        )
        story.append(Paragraph(scores_text, small_style))
        story.append(Spacer(1, 0.4*cm))

    # ── JD Summary ────────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("📋 Job Description Summary", section_style))
    story.append(Paragraph(jd_text[:2000] + ("..." if len(jd_text) > 2000 else ""), body_style))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#4A3F8C")))
    story.append(Paragraph(
        "Generated by Agentic Recruitment Intelligence Platform • Powered by Groq AI",
        subtitle_style,
    ))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
