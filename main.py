"""Run the resume tailor from the command line (uses the sample resume):
    python main.py
"""
import uuid

from langgraph.types import Command
from src.graph import ROOT, build_graph

def review(changes: list[dict]) -> list[dict]:
    """Human-in-the-loop: accept, edit, or keep the original for each proposed change."""
    decisions = []
    for i, c in enumerate(changes, 1):
        print(f"\n[{i}/{len(changes)}] {c['section']}")
        print(f"    New:      {c['proposed']}")
        print(f"    Original: {c['original'] or '(none)'}")
        print(f"    Why:      {c['rationale']}")
        choice = ""
        while choice not in ("a", "e", "k"):
            choice = input("    (a)ccept / (e)dit / (k)eep original? ").strip().lower()
        if choice == "a":
            decisions.append({"action": "accept"})
        elif choice == "k":
            decisions.append({"action": "reject"})
        else:
            decisions.append({"action": "edit", "text": input("    New text: ").strip()})
    return decisions

def main():
    jd = (ROOT / "data" / "jobs" / "jd.text").read_text(encoding = "utf-8")
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    print("Reading the job description and tailoring the sample resume...")
    # runs until the human_review pause
    graph.invoke({"jd": jd}, config)

    state = graph.get_state(config)
    print("\nRequirements found:")
    for r in state.values["requirements"]:
        print(f"   - {r}")

    decisions = review(state.values["changes"])
    # resume after review
    result = graph.invoke(Command(resume=decisions), config)                                                                                                                        

    print(f"\nApplied {result['accepted']} of {len(decisions)} changes.")
    print(f"Tailored resume saved to {result['output_path']}")

if __name__ == "__main__":
    main()
