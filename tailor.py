from io import BytesIO
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field

from common import normalize_text


class SkillGroup(BaseModel):
    category: str = Field(description="Skill category, e.g. Languages, AI/ML, Frameworks, Tools.")
    items: list[str] = Field(description="Skills in this category present in the original resume.")


class ExperienceEntry(BaseModel):
    role: str = Field(description="Job title exactly as in the original resume.")
    company: str = Field(description="Company/organization name exactly as in the original resume.")
    dates: str = Field(default="", description="Date range as in the original resume.")
    location: str = Field(default="", description="Location if listed in the original resume.")
    bullets: list[str] = Field(
        description="Impactful bullets tailored to the JD wording using ONLY true facts from the original resume."
    )


class ProjectEntry(BaseModel):
    name: str = Field(description="Project name as in the original resume.")
    tech_stack: str = Field(default="", description="Comma-separated technologies actually used in the project.")
    bullets: list[str] = Field(
        description="Concise bullets highlighting relevant aspects for the JD without inventing features or metrics."
    )


class EducationEntry(BaseModel):
    degree: str = Field(description="Degree/program as in the original resume.")
    institution: str = Field(description="University/school name as in the original resume.")
    dates: str = Field(default="", description="Graduation year or date range if present.")
    details: str = Field(default="", description="GPA, honors, or relevant coursework if present.")


class TailoredResume(BaseModel):
    full_name: str = Field(description="Candidate's full name from the original resume.")
    contact_line: str = Field(
        default="",
        description="Single line with email, phone, location, GitHub/LinkedIn links present in the original resume.",
    )
    summary: str = Field(
        description="2-3 concise sentences tailored to the target role using ONLY real experience from the resume."
    )
    skills: list[SkillGroup] = Field(
        default_factory=list,
        description="Grouped skills present in the original resume, prioritizing JD-relevant skills first.",
    )
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    changes_made: list[str] = Field(
        default_factory=list,
        description="3-6 short bullets explaining what was reworded or reordered to align with the JD.",
    )
    missing_skills_note: list[str] = Field(
        default_factory=list,
        description="Missing JD skills honestly excluded because no evidence exists in the original resume.",
    )


_PDF_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u00b7": "|",
    }
)


def _safe_pdf_text(text: str) -> str:
    """Normalize and XML-escape text so standard ReportLab fonts render cleanly."""
    cleaned = normalize_text(text or "").translate(_PDF_CHAR_MAP)
    cleaned = cleaned.encode("latin-1", errors="ignore").decode("latin-1")
    return escape(cleaned)


def generate_tailored_resume(
    llm,
    original_resume_text: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
) -> TailoredResume:
    """Generate an honest, ATS-friendly tailored resume strictly grounded in the original resume."""
    prompt = f"""You are an expert technical resume editor. Rewrite and reorganize the candidate's resume to align strongly with the target job description.

STRICT GROUNDING RULES (MUST FOLLOW):
1. NEVER invent companies, job titles, dates, degrees, certifications, metrics, projects, or skills.
2. ONLY include skills that genuinely appear in (or are clearly demonstrated by) the original resume.
3. Do NOT add the missing JD skills into the resume body or skills list. Instead, list them in `missing_skills_note` with a short note like "Add only if you have real experience with this."
4. Keep every contact detail, date, company name, project name, and metric faithful to the original resume.
5. Reorder skills, experience bullets, and projects so the most JD-relevant items come first.
6. Tighten bullet wording to use clear action verbs and natural JD keywords where factually accurate.
7. If a section (e.g. experience or projects) has no entries in the original resume, return an empty list for it.
8. Summarize what you changed in `changes_made` (3-6 short bullets).

Matched JD skills (emphasize these clearly):
{", ".join(matched_skills) if matched_skills else "None identified"}

Missing JD skills (DO NOT fabricate; put in missing_skills_note):
{", ".join(missing_skills) if missing_skills else "None"}

Target job description:
{job_description}

Original resume:
{original_resume_text}
"""
    return llm.with_structured_output(TailoredResume).invoke(prompt)


def render_resume_markdown(resume: TailoredResume) -> str:
    """Render a TailoredResume as clean Markdown (also reused for re-scoring)."""
    lines = [f"# {resume.full_name}"]
    if resume.contact_line:
        lines.append(resume.contact_line)

    if resume.summary:
        lines.extend(["", "## Summary", resume.summary])

    if resume.skills:
        lines.extend(["", "## Skills"])
        for group in resume.skills:
            if group.items:
                lines.append(f"- **{group.category}:** {', '.join(group.items)}")

    if resume.experience:
        lines.extend(["", "## Experience"])
        for exp in resume.experience:
            meta_parts = [p for p in (exp.company, exp.location, exp.dates) if p]
            lines.append(f"### {exp.role}" + (f" — {' | '.join(meta_parts)}" if meta_parts else ""))
            for bullet in exp.bullets:
                lines.append(f"- {bullet}")
            lines.append("")

    if resume.projects:
        lines.extend(["", "## Projects"])
        for proj in resume.projects:
            header = f"### {proj.name}"
            if proj.tech_stack:
                header += f" ({proj.tech_stack})"
            lines.append(header)
            for bullet in proj.bullets:
                lines.append(f"- {bullet}")
            lines.append("")

    if resume.education:
        lines.extend(["", "## Education"])
        for edu in resume.education:
            meta = " | ".join(p for p in (edu.institution, edu.dates) if p)
            lines.append(f"- **{edu.degree}**" + (f" — {meta}" if meta else ""))
            if edu.details:
                lines.append(f"  {edu.details}")

    return "\n".join(line for line in lines).strip() + "\n"


def build_resume_pdf(resume: TailoredResume) -> bytes:
    """Render a TailoredResume into a clean, ATS-friendly single-column PDF using ReportLab."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import LETTER
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise ImportError(
            "reportlab is not installed in this environment. "
            "Run: `pip install reportlab` inside your `.venv` "
            "(`c:\\Users\\singh\\Desktop\\resume\\.venv\\Scripts\\python.exe -m pip install reportlab`)."
        ) from exc

    accent = colors.HexColor("#0F766E")
    dark_text = colors.HexColor("#0F172A")
    muted_text = colors.HexColor("#475569")
    rule_color = colors.HexColor("#CBD5E1")

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.5 * inch,
        title=f"{resume.full_name} - Resume",
        author=resume.full_name,
    )

    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "ResumeName",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=dark_text,
        alignment=TA_CENTER,
        spaceAfter=3,
    )
    contact_style = ParagraphStyle(
        "ResumeContact",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=muted_text,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "ResumeSection",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=accent,
        spaceBefore=10,
        spaceAfter=2,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "ResumeBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.3,
        leading=13,
        textColor=dark_text,
        spaceAfter=3,
    )
    role_left_style = ParagraphStyle(
        "RoleLeft",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.7,
        leading=12.5,
        textColor=dark_text,
    )
    role_right_style = ParagraphStyle(
        "RoleRight",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12.5,
        textColor=muted_text,
        alignment=2,  # TA_RIGHT
    )
    sub_style = ParagraphStyle(
        "ResumeSub",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=11.5,
        textColor=muted_text,
        spaceAfter=2,
        keepWithNext=True,
    )
    bullet_style = ParagraphStyle(
        "ResumeBullet",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.1,
        leading=12.4,
        textColor=dark_text,
        leftIndent=12,
        firstLineIndent=-7,
        spaceAfter=2,
    )

    content_width = LETTER[0] - doc.leftMargin - doc.rightMargin
    story = []

    def add_section_heading(title: str) -> None:
        story.append(Paragraph(_safe_pdf_text(title.upper()), section_style))
        story.append(HRFlowable(width="100%", thickness=0.8, color=rule_color, spaceBefore=0, spaceAfter=4))

    def add_split_header(left_html: str, right_text: str) -> None:
        tbl = Table(
            [[Paragraph(left_html, role_left_style), Paragraph(_safe_pdf_text(right_text), role_right_style)]],
            colWidths=[content_width * 0.72, content_width * 0.28],
        )
        tbl.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]
            )
        )
        story.append(tbl)

    # Header
    story.append(Paragraph(_safe_pdf_text(resume.full_name or "Candidate Resume"), name_style))
    if resume.contact_line:
        story.append(Paragraph(_safe_pdf_text(resume.contact_line), contact_style))
    story.append(HRFlowable(width="100%", thickness=1.6, color=accent, spaceBefore=2, spaceAfter=6))

    # Summary
    if resume.summary:
        add_section_heading("Summary")
        story.append(Paragraph(_safe_pdf_text(resume.summary), body_style))

    # Skills
    if resume.skills:
        add_section_heading("Skills")
        for group in resume.skills:
            if not group.items:
                continue
            cat = _safe_pdf_text(group.category)
            items = _safe_pdf_text(", ".join(group.items))
            story.append(Paragraph(f"<b>{cat}:</b> {items}", body_style))

    # Experience
    if resume.experience:
        add_section_heading("Experience")
        for exp in resume.experience:
            add_split_header(_safe_pdf_text(exp.role), exp.dates)
            sub_parts = [p for p in (exp.company, exp.location) if p]
            if sub_parts:
                story.append(Paragraph(_safe_pdf_text(" | ".join(sub_parts)), sub_style))
            for bullet in exp.bullets:
                story.append(Paragraph(f"&bull;&nbsp;{_safe_pdf_text(bullet)}", bullet_style))
            story.append(Spacer(1, 3))

    # Projects
    if resume.projects:
        add_section_heading("Projects")
        for proj in resume.projects:
            name_html = _safe_pdf_text(proj.name)
            if proj.tech_stack:
                name_html += f' <font color="#475569" size="8.6">({_safe_pdf_text(proj.tech_stack)})</font>'
            story.append(Paragraph(name_html, role_left_style))
            story.append(Spacer(1, 1.5))
            for bullet in proj.bullets:
                story.append(Paragraph(f"&bull;&nbsp;{_safe_pdf_text(bullet)}", bullet_style))
            story.append(Spacer(1, 3))

    # Education
    if resume.education:
        add_section_heading("Education")
        for edu in resume.education:
            add_split_header(_safe_pdf_text(edu.degree), edu.dates)
            if edu.institution:
                story.append(Paragraph(_safe_pdf_text(edu.institution), sub_style))
            if edu.details:
                story.append(Paragraph(_safe_pdf_text(edu.details), body_style))
            story.append(Spacer(1, 2))

    doc.build(story)
    return buffer.getvalue()
