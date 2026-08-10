"""The RAG step: retrieve the relevant chunks, then ground the answer in them.

`ask` is the whole pipeline - retrieve, then have a model answer from what came back.
`search` stops halfway and hands the chunks straight out, for when the thing asking is
already a model and wants the notes themselves rather than another model's summary.
"""

from pathlib import Path

from providers import generate
from store import retrieve

system_prompt = """answer only from the notes; cite inline as [n]; if it's not in the notes, say so and don't invent. Be blunt"""


def search(question, db, k=5):
    """Retrieve the chunks for a question and return them as text. No model call.

    Paths are resolved so whatever reads this can open the source note directly.
    Retrieval always returns k chunks whether or not any of them are relevant, and
    the distances don't have a usable cutoff - so the caller has to read the chunks
    and judge, which is exactly what a model on the other end is for.
    """

    hits = retrieve(question, db, k=k)

    if not hits:
        return f'no chunks indexed - run "frag.py index" first (query: {question!r})'

    out = [
        f"{len(hits)} chunks for: {question!r}",
        "lower distance = closer in meaning; no reliable cutoff, judge by the text.",
        "",
    ]

    for i, hit in enumerate(hits, 1):
        out.append(
            f"[{i}] distance {hit['distance']:.3f}  {Path(hit['source']).resolve()}"
        )
        out.append(hit["document"])
        out.append("")

    return "\n".join(out)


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
