"""The Chroma vector store: building the index, and querying it."""

import re

import chromadb

from notes import chunk, iter_markdown, read_note


def build_index(vault, db, debug=False):
    """Build an index of all notes in the vault and store it in the database."""
    db = chromadb.PersistentClient(path=db)
    collection = db.get_or_create_collection("notes")
    for note in iter_markdown(vault):
        note_id = re.sub(r"[/ ]", "-", str(note))

        text = read_note(note)
        chunks = chunk(text, 1000, 100)
        for i, chunk_text in enumerate(chunks):
            if not chunk_text.strip():
                continue
            collection.upsert(
                documents=[chunk_text],
                metadatas=[
                    {
                        "chunk": i,
                        "source": str(note),
                    }
                ],
                ids=[f"{note_id}_{i}"],
            )
            if debug:
                print(f"Indexed {note.name} chunk {i} ({len(chunk_text)} characters)")

    print("total chunks stored:", collection.count())

    if debug:
        sample = collection.peek(limit=3)
        print(sample["ids"])
        print(sample["metadatas"])


def retrieve(question, db, k=5):
    """Retrieve the top k most relevant chunks for a given question."""
    db = chromadb.PersistentClient(path=db)
    collection = db.get_or_create_collection("notes")

    raw = collection.query(
        query_texts=[question],
        n_results=k,
    )

    hits = []
    for d, s, dist, cid in zip(
        raw["documents"][0], raw["metadatas"][0], raw["distances"][0], raw["ids"][0]
    ):
        hits.append(
            {
                "document": d,
                "source": s["source"],
                "distance": dist,
                "id": cid,
            }
        )

    return hits
