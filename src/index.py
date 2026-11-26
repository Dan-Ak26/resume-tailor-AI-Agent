"""LlamaIndex retrieval: match resume bullets to job requirements.

Each resume bullet becomes its own node in a temporary, in-memory vector index
(never saved to disk). For every job requirement we retrieve the closest bullets,
which tells the agent which experience to emphasize and how to order bullets.

Run directly to download the embedding model and test retrieval on the sample resume:
    python src/index.py
"""
from pathlib import Path

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.fastembed import FastEmbedEmbedding

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "experience"

# Free local embedding model via FastEmbed (ONNX, no PyTorch -> small Docker image).
Settings.embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")
# LlamaIndex only does retrieval here; Claude is called through LangChain.
Settings.llm = None


def sample_resume_text() -> str:
    """The bundled sample resume (data/experience/*.md), used when no PDF is uploaded."""
    return "\n\n".join(p.read_text(encoding="utf-8") for p in sorted(SAMPLE_DIR.glob("*.md")))


def bullet_retriever(bullets: list[dict], top_k: int = 3):
    """Build an in-memory index with one node per bullet: [{"id": "B1", "text": "..."}]."""
    nodes = [TextNode(text=b["text"], id_=b["id"], metadata={"bullet_id": b["id"]}) for b in bullets]
    index = VectorStoreIndex(nodes)
    return index.as_retriever(similarity_top_k=min(top_k, max(len(nodes), 1)))


if __name__ == "__main__":
    # Pull "- ..." lines from the sample files as test bullets
    lines = [l.strip()[2:] for l in sample_resume_text().splitlines() if l.strip().startswith("- ")]
    bullets = [{"id": f"B{i}", "text": t} for i, t in enumerate(lines, 1)]
    retriever = bullet_retriever(bullets, top_k=3)

    query = "LLM inference optimization and latency reduction"
    print(f"Indexed {len(bullets)} bullets\nQuery: {query}\n")
    for hit in retriever.retrieve(query):
        print(f"[{hit.score:.2f}] {hit.node.node_id}: {hit.node.get_content()[:120]}...")