"""LangGraph workflow that tailors a full resume to a job description:

parse_jd -> parse_resume -> retrieve -> tailor -> human_review (pause) -> finalize (PDF)
"""
import copy
import re
import sqlite3
from typing import TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.index import ROOT, bullet_retriever, sample_resume_text
from src.resume_pdf import render_resume_pdf

load_dotenv()
llm = ChatAnthropic(model="claude-sonnet-5-5", max_tokens=8192)
SECTIONS = ("experience", "projects", "education")


# ---------- Structured outputs from Claude ----------
class Requirements(BaseModel):
    requirements: list[str] = Field(
        description="The 5-8 most important skills or qualifications in the job description, each a short phrase"
    )


class Entry(BaseModel):
    heading: str = Field(description="Company, project, or school name")
    subheading: str = Field(description="Job title, degree, or project tech stack; empty string if none")
    dates: str = Field(description="Dates exactly as written; empty string if none")
    location: str = Field(description="Location exactly as written; empty string if none")
    bullets: list[str] = Field(description="The entry's bullet points, copied exactly as written")


class SkillGroup(BaseModel):
    category: str = Field(description="Skill category, e.g. 'Languages'; empty string if uncategorized")
    items: list[str]


class ParsedResume(BaseModel):
    name: str = Field(description="Candidate's full name; empty string if not present")
    contact: str = Field(description="Contact details on one line (phone | email | links); empty string if none")
    summary: str = Field(description="Existing professional summary; empty string if none")
    experience: list[Entry]
    projects: list[Entry]
    education: list[Entry]
    skills: list[SkillGroup]
    certifications: list[str]


class BulletRewrite(BaseModel):
    source_id: str = Field(description="ID of the original bullet being rewritten, e.g. B3")
    text: str = Field(description="The tailored bullet, under ~35 words")
    requirement: str = Field(description="The job requirement this rewrite targets")
    rationale: str = Field(description="One factual sentence: why this rewrite fits the requirement and what experience it uses")


class SummaryDraft(BaseModel):
    text: str = Field(description="A 2-3 sentence professional summary tailored to the job")
    evidence_ids: list[str] = Field(description="Bullet IDs whose facts the summary uses")
    requirement: str = Field(description="The main requirements the summary targets")
    rationale: str = Field(description="One factual sentence explaining why this summary fits the job")


class SkillsDraft(BaseModel):
    groups: list[SkillGroup] = Field(description="Existing skills reordered so the most relevant come first")
    rationale: str = Field(description="One factual sentence explaining the new order")


class Tailoring(BaseModel):
    summary: SummaryDraft
    bullets: list[BulletRewrite]
    skills: SkillsDraft


# ---------- Graph state ----------
class State(TypedDict, total=False):
    jd: str
    resume_text: str      # uploaded resume text ("" = use the bundled sample resume)
    resume_name: str
    requirements: list[str]
    resume: dict          # structured resume with IDs: entries E1.., bullets B1..
    matches: dict         # requirement -> [bullet IDs] from retrieval
    relevance: dict       # bullet ID -> best similarity score
    changes: list[dict]   # proposed edits for human review
    flagged: int          # rewrites dropped by guardrails
    decisions: list[dict]
    final_resume: dict
    accepted: int
    output_path: str


# ---------- Helpers ----------
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def new_numbers(text: str, sources: list[str]) -> set[str]:
    """Numbers in `text` that don't appear in any source text (likely invented)."""
    return set(NUMBER.findall(text)) - set(NUMBER.findall(" ".join(sources)))


def all_bullets(resume: dict) -> list[dict]:
    out = []
    for section in SECTIONS:
        for entry in resume[section]:
            label = " · ".join(x for x in (entry["heading"], entry["subheading"]) if x)
            for b in entry["bullets"]:
                out.append({**b, "section": label})
    return out


def skills_text(groups: list[dict]) -> str:
    return "\n".join(f"{g['category']}: {', '.join(g['items'])}" if g["category"] else ", ".join(g["items"])
                     for g in groups)


def parse_skills_text(text: str) -> list[dict]:
    groups = []
    for line in text.splitlines():
        if not line.strip():
            continue
        category, _, items = line.partition(":") if ":" in line else ("", "", line)
        groups.append({"category": category.strip(),
                       "items": [i.strip() for i in items.split(",") if i.strip()]})
    return groups


def resume_outline(resume: dict) -> str:
    """The resume as text with IDs, for the tailoring prompt."""
    lines = [f"Summary: {resume['summary'] or '(none)'}"]
    for section in SECTIONS:
        for entry in resume[section]:
            parts = [entry["heading"], entry["subheading"], entry["dates"]]
            lines.append(f"[{entry['id']}] {' | '.join(p for p in parts if p)}")
            lines += [f"  [{b['id']}] {b['text']}" for b in entry["bullets"]]
    lines.append("Skills:\n" + (skills_text(resume["skills"]) or "(none)"))
    return "\n".join(lines)


# ---------- Nodes ----------
def parse_jd(state: State) -> State:
    result = llm.with_structured_output(Requirements, method="json_schema").invoke(
        "Extract the key requirements from this job description. "
        "Ignore eligibility, visa, and work-authorization requirements.\n\n" + state["jd"]
    )
    return {"requirements": result.requirements}


def parse_resume(state: State) -> State:
    """Claude turns the resume text into structured sections, copying text verbatim."""
    text = state.get("resume_text") or sample_resume_text()
    parsed = llm.with_structured_output(ParsedResume, method="json_schema").invoke(
        "Extract this resume into structured sections. Copy every piece of text exactly "
        "as written. Do not rewrite, shorten, or add anything. Put jobs and internships in "
        "experience, personal or academic projects in projects, and degrees in education. "
        "If the text uses markdown headings, treat each top-level heading as one entry "
        "and its bullet lines as that entry's bullets.\n\n" + text
    )
    resume = parsed.model_dump()
    count = 0
    for section in SECTIONS:
        for i, entry in enumerate(resume[section], 1):
            entry["id"] = f"{section[0].upper()}{i}"
            bullets = []
            for t in entry["bullets"]:
                count += 1
                bullets.append({"id": f"B{count}", "text": t})
            entry["bullets"] = bullets
    return {"resume": resume}


def retrieve(state: State) -> State:
    """LlamaIndex: find the bullets that best match each requirement."""
    bullets = all_bullets(state["resume"])
    if not bullets:
        return {"matches": {}, "relevance": {}}
    retriever = bullet_retriever(bullets, top_k=3)
    matches, relevance = {}, {}
    for req in state["requirements"]:
        hits = retriever.retrieve(req)
        matches[req] = [h.node.node_id for h in hits]
        for h in hits:
            relevance[h.node.node_id] = max(relevance.get(h.node.node_id, 0.0), h.score or 0.0)
    return {"matches": matches, "relevance": relevance}


TAILOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You tailor resumes to job descriptions. Rules:\n"
     "- Rewrite a bullet only when tailoring meaningfully helps; prioritize bullets matched "
     "to the job's requirements. At most one rewrite per original bullet.\n"
     "- A rewrite may use ONLY facts in its source bullet. Never add tools, numbers, titles, "
     "scope, or results that the source bullet does not state. Keep every number exactly.\n"
     "- Use the job's terminology where it truthfully describes the work. Start with a strong "
     "verb, keep it under ~35 words, no first person.\n"
     "- Write a 2-3 sentence professional summary using only facts from the resume, and list "
     "the bullet IDs it draws on.\n"
     "- Reorder the existing skills so the most relevant come first. You may drop irrelevant "
     "skills but never add a skill that isn't already listed.\n"
     "- Give every change a one-sentence, factual rationale that names the requirement and "
     "the experience it draws on."),
    ("human",
     "Job requirements:\n{requirements}\n\n"
     "Best-matching bullets per requirement (from retrieval):\n{matches}\n\n"
     "Resume:\n{resume}"),
])


def tailor(state: State) -> State:
    """Claude proposes changes; guardrails drop anything not grounded in the resume."""
    resume = state["resume"]
    bullets = {b["id"]: b for b in all_bullets(resume)}
    matches = "\n".join(f"- {req}: {', '.join(ids) or 'no match'}" for req, ids in state["matches"].items())
    chain = TAILOR_PROMPT | llm.with_structured_output(Tailoring, method="json_schema")
    draft = chain.invoke({
        "requirements": "\n".join(f"- {r}" for r in state["requirements"]),
        "matches": matches or "(none)",
        "resume": resume_outline(resume),
    })

    changes, flagged, seen = [], 0, set()

    def add(**change):
        changes.append({"id": f"C{len(changes) + 1}", **change})

    # Summary: must cite real bullets and invent no numbers
    s = draft.summary
    cited = [bullets[i] for i in s.evidence_ids if i in bullets]
    if s.text.strip() and cited:
        if new_numbers(s.text, [b["text"] for b in cited]):
            flagged += 1
        else:
            add(kind="summary", target="summary", section="Professional summary",
                original=resume["summary"], proposed=s.text.strip(), requirement=s.requirement,
                rationale=s.rationale, sources=[{"id": b["id"], "text": b["text"]} for b in cited])

    # Bullets: one rewrite per real source bullet, no new numbers, in resume order
    order = {bid: i for i, bid in enumerate(bullets)}
    for r in sorted(draft.bullets, key=lambda r: order.get(r.source_id, 1e9)):
        src = bullets.get(r.source_id)
        if not src or r.source_id in seen or r.text.strip() == src["text"].strip():
            continue
        if new_numbers(r.text, [src["text"]]):
            flagged += 1
            continue
        seen.add(r.source_id)
        add(kind="bullet", target=src["id"], section=src["section"], original=src["text"],
            proposed=r.text.strip(), requirement=r.requirement, rationale=r.rationale,
            sources=[{"id": src["id"], "text": src["text"]}])

    # Skills: only skills that were already on the resume
    allowed = {i.lower().strip() for g in resume["skills"] for i in g["items"]}
    groups = [{"category": g.category, "items": [i for i in g.items if i.lower().strip() in allowed]}
              for g in draft.skills.groups]
    groups = [g for g in groups if g["items"]]
    if groups and skills_text(groups) != skills_text(resume["skills"]):
        add(kind="skills", target="skills", section="Technical skills",
            original=skills_text(resume["skills"]), proposed=skills_text(groups), groups=groups,
            requirement="Skills most relevant to the job first", rationale=draft.skills.rationale,
            sources=[])

    return {"changes": changes, "flagged": flagged}


def human_review(state: State) -> State:
    """Pause until a human accepts, edits, or rejects (keeps the original of) each change."""
    decisions = interrupt({"changes": state["changes"]})
    return {"decisions": decisions}


def finalize(state: State, config: RunnableConfig) -> State:
    """Apply the approved changes, order bullets by relevance, and render the PDF."""
    final = copy.deepcopy(state["resume"])
    by_id = {b["id"]: b for section in SECTIONS for e in final[section] for b in e["bullets"]}
    accepted = 0
    for change, d in zip(state["changes"], state["decisions"]):
        if d["action"] == "reject":
            continue
        accepted += 1
        text = d["text"] if d["action"] == "edit" else change["proposed"]
        if change["kind"] == "summary":
            final["summary"] = text
        elif change["kind"] == "bullet":
            by_id[change["target"]]["text"] = text
        elif change["kind"] == "skills":
            final["skills"] = change["groups"] if d["action"] == "accept" else parse_skills_text(text)

    # Most job-relevant bullets first within each entry (stable for ties)
    relevance = state.get("relevance", {})
    for section in SECTIONS:
        for entry in final[section]:
            entry["bullets"].sort(key=lambda b: -relevance.get(b["id"], 0.0))

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    run_id = config["configurable"].get("thread_id", "run")[:8]
    path = out_dir / f"tailored_resume_{run_id}.pdf"
    path.write_bytes(render_resume_pdf(final))
    return {"final_resume": final, "accepted": accepted, "output_path": str(path)}


# ---------- Build ----------
def build_graph():
    g = StateGraph(State)
    for name, fn in [("parse_jd", parse_jd), ("parse_resume", parse_resume), ("retrieve", retrieve),
                     ("tailor", tailor), ("human_review", human_review), ("finalize", finalize)]:
        g.add_node(name, fn)

    g.add_edge(START, "parse_jd")
    g.add_edge("parse_jd", "parse_resume")
    g.add_edge("parse_resume", "retrieve")
    g.add_edge("retrieve", "tailor")
    g.add_edge("tailor", "human_review")
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)

    conn = sqlite3.connect(str(ROOT / "checkpoints.db"), check_same_thread=False)
    return g.compile(checkpointer=SqliteSaver(conn))