"""Render a structured resume to a clean, one-column PDF with ReportLab."""
import io
import unicodedata
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (HRFlowable, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FONT, BOLD, ITALIC = "Times-Roman", "Times-Bold", "Times-Italic"
REPLACEMENTS = {"→": "->", "←": "<-", "≥": ">=", "≤": "<=", "✓": "", "★": "*", "​": ""}

STYLES = {
    "name": ParagraphStyle("name", fontName=BOLD, fontSize=20, leading=24, alignment=TA_CENTER),
    "contact": ParagraphStyle("contact", fontName=FONT, fontSize=9.5, leading=12, alignment=TA_CENTER),
    "section": ParagraphStyle("section", fontName=BOLD, fontSize=11.5, leading=14, spaceBefore=8),
    "body": ParagraphStyle("body", fontName=FONT, fontSize=10, leading=12.5),
    "left": ParagraphStyle("left", fontName=BOLD, fontSize=10.5, leading=13),
    "right": ParagraphStyle("right", fontName=FONT, fontSize=10, leading=13, alignment=TA_RIGHT),
    "left_i": ParagraphStyle("left_i", fontName=ITALIC, fontSize=10, leading=12.5),
    "right_i": ParagraphStyle("right_i", fontName=ITALIC, fontSize=10, leading=12.5, alignment=TA_RIGHT),
    "bullet": ParagraphStyle("bullet", fontName=FONT, fontSize=10, leading=12.5),
}


def clean(text: str) -> str:
    """Make text safe for ReportLab's built-in fonts (Windows-1252) and its markup."""
    out = []
    for ch in (text or ""):
        ch = REPLACEMENTS.get(ch, ch)
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            out.append(unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode())
    return escape("".join(out))


def _section(title: str) -> list:
    return [Paragraph(clean(title.upper()), STYLES["section"]),
            HRFlowable(width="100%", thickness=0.7, color=colors.black, spaceBefore=1, spaceAfter=4)]


def _two_col(left: str, right: str, left_style: str, right_style: str, width: float) -> Table:
    t = Table([[Paragraph(clean(left), STYLES[left_style]), Paragraph(clean(right), STYLES[right_style])]],
              colWidths=[width * 0.72, width * 0.28])
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _entry(entry: dict, width: float) -> list:
    rows = [_two_col(entry.get("heading", ""), entry.get("dates", ""), "left", "right", width)]
    if entry.get("subheading") or entry.get("location"):
        rows.append(_two_col(entry.get("subheading", ""), entry.get("location", ""), "left_i", "right_i", width))
    bullets = [b["text"] if isinstance(b, dict) else b for b in entry.get("bullets", [])]
    if bullets:
        rows.append(ListFlowable(
            [ListItem(Paragraph(clean(t), STYLES["bullet"]), leftIndent=12) for t in bullets],
            bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8, bulletOffsetY=-1))
    rows.append(Spacer(1, 4))
    return [KeepTogether(rows)]


def render_resume_pdf(resume: dict) -> bytes:
    """Return the PDF bytes for a structured resume dict."""
    buf = io.BytesIO()
    margin = 0.5 * inch
    doc = SimpleDocTemplate(buf, pagesize=LETTER, leftMargin=margin, rightMargin=margin,
                            topMargin=margin, bottomMargin=margin,
                            title=f"{resume.get('name') or 'Tailored'} Resume")
    width = LETTER[0] - 2 * margin - 12  # the page frame adds 6pt padding on each side
    story = [Paragraph(clean(resume.get("name") or "Your Name"), STYLES["name"])]
    if resume.get("contact"):
        story.append(Paragraph(clean(resume["contact"]), STYLES["contact"]))
    story.append(Spacer(1, 4))

    if resume.get("summary"):
        story += _section("Summary") + [Paragraph(clean(resume["summary"]), STYLES["body"])]
    for key, title in [("experience", "Experience"), ("projects", "Projects")]:
        if resume.get(key):
            story += _section(title)
            for entry in resume[key]:
                story += _entry(entry, width)
    if resume.get("skills"):
        story += _section("Technical Skills")
        for g in resume["skills"]:
            label = f"<b>{clean(g['category'])}:</b> " if g.get("category") else ""
            story.append(Paragraph(label + clean(", ".join(g["items"])), STYLES["body"]))
    if resume.get("education"):
        story += _section("Education")
        for entry in resume["education"]:
            story += _entry(entry, width)
    if resume.get("certifications"):
        story += _section("Certifications")
        story.append(ListFlowable(
            [ListItem(Paragraph(clean(c), STYLES["bullet"]), leftIndent=12) for c in resume["certifications"]],
            bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8, bulletOffsetY=-1))

    doc.build(story)
    return buf.getvalue()