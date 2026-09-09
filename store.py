"""The Chroma vector store: building the index, and querying it."""

import os
import re

import chromadb

from embedder import embedder
from notes import chunk, iter_markdown, read_note

# Chunks embedded per call. Embedding is a matrix multiply, so one call with 64
# chunks costs meaningfully less CPU than 64 calls with one chunk each.
BATCH_SIZE = 64


def _collection(db):
    """Open the notes collection with the thread-capped embedder."""
    client = chromadb.PersistentClient(path=db)
    return client.get_or_create_collection("notes", embedding_function=embedder())


def build_index(vault, db, debug=False):
    """Build an index of all notes in the vault and store it in the database."""
    collection = _collection(db)

    # Indexing is a background chore, so let anything interactive go first. The
    # thread cap limits how many cores it takes; this limits how hard it competes
    # for the ones it does take.
    os.nice(10)

    documents = []
    metadatas = []
    ids = []

    def flush():
        if not documents:
            return
        collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        documents.clear()
        metadatas.clear()
        ids.clear()

    for note in iter_markdown(vault):
        note_id = re.sub(r"[/ ]", "-", str(note))

        text = read_note(note)
        chunks = chunk(text, 1000, 100)
        for i, chunk_text in enumerate(chunks):
            if not chunk_text.strip():
                continue
            documents.append(chunk_text)
            metadatas.append({"chunk": i, "source": str(note)})
            ids.append(f"{note_id}_{i}")
            if debug:
                print(f"Indexed {note.name} chunk {i} ({len(chunk_text)} characters)")

            # Batches fill across note boundaries on purpose - most notes are
            # smaller than a batch, so flushing per note would waste the win.
            if len(documents) >= BATCH_SIZE:
                flush()

    flush()

    print("total chunks stored:", collection.count())

    if debug:
        sample = collection.peek(limit=3)
        print(sample["ids"])
        print(sample["metadatas"])


def retrieve(question, db, k=5):
    """Retrieve the top k most relevant chunks for a given question."""
    collection = _collection(db)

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
