# Resume Tailor AI Agent

A human-in-the-loop AI agent that tailors your **entire resume** to a specific job description, using **only facts from your real experience**, and gives you the result as a PDF.

**Live demo:** https://resume-tailor-ai-agent.onrender.com

Upload your resume (PDF) and paste a job posting → the agent extracts what the employer wants → reads your resume into sections → matches your bullets to the job → Claude proposes a tailored summary, rewritten bullets, and reordered skills, each with a reason → **you accept, edit, or keep the original for every change** → download the tailored resume as a PDF.

Built with **LangGraph**, **LangChain**, **LlamaIndex**, the **Anthropic API (Claude)**, and **FastAPI** with **Server-Sent Events** for live progress.

<!-- Add screenshots: save them in docs/ and uncomment
![Live progress](docs/progress.png)
![Review screen](docs/review.png)
-->

## Features

- **Upload your own resume (PDF)**, or try it with the built-in sample resume
- **Full-resume tailoring:** a new professional summary, rewritten bullets, and reordered skills, with the most relevant bullets moved to the top of each role
- **Live progress** streamed to the browser with Server-Sent Events
- **"Why this change" explanations** and **source tags** on every proposed change, shown next to the original text
- **Accept / edit / keep original** for each change; edits are kept when you accept
- **Fact-check guardrails** drop rewrites that invent numbers or cite bullets that don't exist, and skills that weren't on the resume
- **Download the tailored resume as a PDF** (with an on-page preview), and **Start over** with one click
- **Public demo** protected by rate limits; uploaded resumes are deleted from the server after review

---

## Why this project

Tailoring a resume for every application is slow, and generic AI rewriting tools tend to **invent** skills, numbers, and tools. This agent is designed around two ideas:

1. **Grounding:** every change must trace back to a real bullet on your resume. Rewrites that add numbers not in their source bullet, cite bullets that don't exist, or add skills that weren't listed are dropped automatically.
2. **Human control:** the workflow pauses before building the resume so a person reviews every change. Nothing reaches the PDF without approval, and "keep original" is always an option.

---

## Architecture

### Agent workflow (LangGraph)

```mermaid
flowchart LR
    A["parse_jd<br/>Claude extracts requirements"] --> R["parse_resume<br/>Claude structures the resume"]
    R --> B["retrieve<br/>LlamaIndex matches bullets"]
    B --> C["tailor<br/>Claude proposes changes<br/>+ guardrails"]
    C --> D{{"human_review<br/>interrupt: graph pauses"}}
    D -->|"accept / edit / keep original"| E["finalize<br/>apply changes, build PDF"]
```

| Node | What it does | Tech |
|---|---|---|
| `parse_jd` | Extracts the 5–8 key requirements from the job description | Claude via LangChain (`with_structured_output`) |
| `parse_resume` | Turns the resume text into structured sections (contact, summary, experience, projects, education, skills, certifications), copying text verbatim; each bullet gets an ID | Claude via LangChain (structured output) |
| `retrieve` | Builds an in-memory index with one node per bullet and finds the best-matching bullets for each requirement; scores also decide bullet order | LlamaIndex + local `bge-small-en-v1.5` embeddings (FastEmbed) |
| `tailor` | Proposes a summary, bullet rewrites, and a skills order, each with a one-sentence rationale; guardrails drop rewrites with new numbers or invalid sources, and skills not on the resume | Claude via a LangChain prompt chain |
| `human_review` | Pauses the graph and waits for a decision on every change | LangGraph `interrupt()` |
| `finalize` | Applies approved changes, orders bullets by relevance, and renders the PDF | ReportLab |

### System

```mermaid
flowchart LR
    U["Browser<br/>HTML/JS UI"] -- "POST /api/runs<br/>(job description + resume PDF)" --> API["FastAPI"]
    API -- "SSE: live progress" --> U
    U -- "POST /api/runs/{id}/review" --> API
    API --> G["LangGraph agent"]
    G --> C["Claude API"]
    G --> L["LlamaIndex<br/>vector index"]
    G --> S[("SQLite<br/>checkpointer")]
    G --> P["ReportLab<br/>PDF"]
```

### How human-in-the-loop works

- When the graph reaches `human_review`, LangGraph's `interrupt()` **pauses execution** and the full state is saved by a **SQLite checkpointer**.
- The paused run is identified by a `thread_id`, so the review can happen in a later HTTP request, even after a server restart.
- The UI sends the decisions back and the graph **resumes** with `Command(resume=decisions)`, then runs `finalize`.

---

## Tech stack

| Layer | Tools |
|---|---|
| LLM | Anthropic Claude (`claude-sonnet-5-5`) |
| Orchestration | LangGraph (state graph, `interrupt`, SQLite checkpointer) |
| LLM framework | LangChain (`ChatAnthropic`, prompt templates, structured output) |
| Retrieval | LlamaIndex (`VectorStoreIndex`, Markdown node parser) + FastEmbed (ONNX) embeddings |
| Backend | FastAPI, Server-Sent Events (streaming progress), pypdf (reading PDFs), ReportLab (writing PDFs) |
| Frontend | Plain HTML/CSS/JavaScript (`EventSource` for SSE) |
| Deployment | Docker, Render |

---

## Project structure

```
resume-tailor/
├── src/
│   ├── index.py        # LlamaIndex: per-bullet vector index for retrieval
│   ├── graph.py        # LangGraph workflow (nodes, prompts, guardrails, checkpointer)
│   ├── resume_pdf.py   # Renders the tailored resume to PDF
│   └── api.py          # FastAPI backend + SSE streaming
├── static/
│   └── index.html      # Web UI: upload, live progress, review cards, resume preview + PDF download
├── data/
│   ├── experience/     # Sample resume: one Markdown file per job, project, skills, education
│   └── jobs/jd.txt     # Sample job description
├── main.py             # CLI version of the review flow
├── test_graph.py       # End-to-end smoke test (scripted human decisions)
├── setup_data.py       # Generates the experience files
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Getting started

**Requirements:** Python 3.10+ and an [Anthropic API key](https://console.anthropic.com).

```bash
git clone https://github.com/Dan-Ak26/resume-tailor-AI-Agent.git
cd resume-tailor-AI-Agent
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

### Your resume

In the web app, **upload your resume as a PDF**: its text is extracted with `pypdf` and used for that run only. Without an upload, the app uses the sample resume in `data/experience/`.

To warm up the embedding model and test retrieval on the sample resume:

```bash
python src/index.py
```

### Run the web app

```bash
uvicorn src.api:app --reload
```

Open **http://127.0.0.1:8000**, upload your resume (optional), paste a job description, click **Tailor my resume**, review each change, then **Download PDF**.

### Or use the CLI

```bash
python main.py   # tailors the sample resume to data/jobs/jd.txt; review in the terminal, saves a PDF
```

### Run with Docker

```bash
docker build -t resume-tailor .
docker run -p 8000:8000 --env-file .env resume-tailor
```

Open **http://127.0.0.1:8000**.

### Public deployment safeguards

The app is open to anyone, so it limits usage to protect the API budget:

| Setting | Default | Purpose |
|---|---|---|
| `RUNS_PER_HOUR` | 5 | Runs per visitor (IP) per hour |
| `RUNS_PER_DAY` | 100 | Total runs per day across all visitors |
| Job description | 15,000 chars | Max input size |
| Resume PDF | 5 MB | Max upload size |

Uploaded resumes, checkpoints, and output files are deleted from the server after the review is saved. Optionally set `APP_PASSWORD` to put the whole app behind a password.

### Run the test

```bash
python test_graph.py
```

Runs the full graph, pauses at review, resumes with scripted decisions (accept / edit / keep original), and checks that the tailored resume and PDF reflect them.

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/runs` | Start a run. Multipart form: `jd` (text) and optional `resume` (PDF, ≤ 5 MB) → `{"run_id": "..."}` |
| `GET` | `/api/runs/{run_id}/stream` | SSE stream: `progress` events per node, then a `review` event with the proposed changes |
| `POST` | `/api/runs/{run_id}/review` | Body: `{"decisions": [{"action": "accept" \| "edit" \| "reject", "text": "..."}]}` (`reject` keeps the original) → tailored resume JSON + PDF (base64) |
| `GET` | `/api/sample-jd` | Returns `data/jobs/jd.txt` |
| `GET` | `/healthz` | Health check |

Interactive docs are at **http://127.0.0.1:8000/docs**.

---

## Roadmap

- [ ] Swap the in-memory vector store for **Chroma** or **pgvector**
- [ ] Evaluation suite: grounding rate, duplicate rate, and acceptance rate across multiple job postings
- [x] Export the full tailored resume as a PDF
- [ ] Export to `.docx`
- [x] Dockerfile and deployment to Render
- [x] Rate limiting and input size caps for the public demo

---

## Author

**Daniel Aklilu** 