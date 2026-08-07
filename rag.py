"""The RAG step: retrieve the relevant chunks, then ground the answer in them."""

from pathlib import Path

from providers import generate
from store import retrieve

system_prompt = """answer only from the notes; cite inline as [n]; if it's not in the notes, say so and don't invent. Be blunt"""


def ask(question, db, k=5, dev=False, provider=None):
    """Ask a question and return the answer.

    With dev=True, also prints the retrieved chunks the citation markers point at,
    with their distances, so you can check what the answer was actually grounded in.
    """

    hits = retrieve(question, db, k=k)

    content = f"""
        Question: {question}
        Results: """

    for i, hit in enumerate(hits):
        content += f"""
            [{i + 1}] (source: {hit["source"]})
            <{hit["document"]}>
        """

    message = generate(provider, content, system_prompt)

    if dev:
        print(f"retrieved {len(hits)} chunks (lower distance = closer in meaning)")
        for i, hit in enumerate(hits, 1):
            print(f"  [{i}] {hit['distance']:.3f}  {Path(hit['source']).resolve()}")
        print()

    return message
