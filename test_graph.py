"""Smoke test for the LangGraph workflow (makes real Claude calls, costs a few cents).

Runs the graph to the human_review pause, checks the state, then resumes with
scripted decisions (accept #1, edit #2, keep the original for the rest) and checks
that the tailored resume and PDF reflect them.

    python test_graph.py
"""
import uuid
from pathlib import Path

from langgraph.types import Command

from src.graph import ROOT, build_graph

SAMPLE_JD = """Machine Learning Engineer
We're looking for an engineer to build and evaluate LLM-powered applications.
Requirements:
- Strong Python; experience with LLMs, RAG, and agentic workflows
- Experience optimizing inference latency and memory usage
- Building REST APIs (FastAPI or Django) and deploying with Docker
- Designing evaluation and benchmarking pipelines for models
"""


def check(condition, message):
    if not condition:
        raise AssertionError(f"FAIL: {message}")
    print(f"PASS: {message}")


def main():
    jd_path = ROOT / "data" / "jobs" / "jd.txt"
    jd = jd_path.read_text(encoding="utf-8").strip() if jd_path.exists() else ""
    jd = jd or SAMPLE_JD

    graph = build_graph()
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}

    # ---- Phase 1: run until the human review pause ----
    graph.invoke({"jd": jd}, config)
    state = graph.get_state(config)
    v = state.values
    bullet_ids = {b["id"] for k in ("experience", "projects", "education") for e in v["resume"][k] for b in e["bullets"]}

    check(state.next == ("human_review",), "graph paused at human_review")
    check(len(v["requirements"]) > 0, f"parse_jd found {len(v['requirements'])} requirements")
    check(len(bullet_ids) > 0, f"parse_resume found {len(bullet_ids)} bullets")
    check(len(v["matches"]) > 0, "retrieve matched bullets to requirements")
    check(len(v["changes"]) > 0, f"tailor proposed {len(v['changes'])} changes ({v.get('flagged', 0)} dropped by guardrails)")
    check(all(c["target"] in bullet_ids for c in v["changes"] if c["kind"] == "bullet"),
          "every bullet change targets a real resume bullet")
    check(all(c["rationale"].strip() for c in v["changes"]), "every change has a rationale")

    # ---- Phase 2: resume with scripted human decisions ----
    changes = v["changes"]
    decisions = []
    for i, c in enumerate(changes):
        if i == 0:
            decisions.append({"action": "accept"})
        elif i == 1:
            decisions.append({"action": "edit", "text": "EDITED: " + c["proposed"]})
        else:
            decisions.append({"action": "reject"})

    result = graph.invoke(Command(resume=decisions), config)
    final = result["final_resume"]
    final_text = str(final)
    print()

    check(result["accepted"] == min(len(changes), 2), f"{result['accepted']} change(s) applied")
    if len(changes) > 1:
        check("EDITED: " in final_text, "edit was applied to the final resume")
    if len(changes) > 2 and changes[2]["kind"] == "bullet":
        check(changes[2]["original"] in final_text, "rejected change kept the original text")
    pdf = Path(result["output_path"])
    check(pdf.exists() and pdf.read_bytes()[:4] == b"%PDF", f"PDF written to {pdf}")
    check(graph.get_state(config).next == (), "graph finished")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()