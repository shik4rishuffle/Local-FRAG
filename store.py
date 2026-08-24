"""The Chroma vector store: building the index, and querying it."""

import re
from pathlib import Path

import chromadb

from notes import chunk, iter_markdown, read_note


def open_collection(db):
    """Open the notes collection. Callers that index repeatedly should hold on to it.

    Building the client loads the embedding model, which is most of the couple of
    seconds a one-shot `index` run spends. A long-lived process - `watch` - pays that
    once and then indexes a note in milliseconds.
    """
    return chromadb.PersistentClient(path=db).get_or_create_collection("notes")


def vault_spelling(raw, vault, vault_real=None):
    """Respell a path the way `build_index` would have written it, or None if it can't.

    `build_index` walks with rglob from `VAULT_PATH`, so every stored `source` starts
    with the configured prefix - symlinks and all - and chunk ids are derived from that
    same string. A caller holding another spelling of the same file (resolved, relative)
    has to be brought back to the canonical one, or a delete finds nothing and the note
    gets indexed a second time under its second name.

    Returns None for anything that isn't markdown or isn't under the vault.
    """
    vault = Path(vault)
    vault_real = vault_real or vault.resolve()
    note_real = Path(raw).resolve()

    if note_real.suffix.lower() != ".md":
        return None

    try:
        rel = note_real.relative_to(vault_real)
    except ValueError:
        return None

    # Same exclusions build_index applies, so watch and index agree on what a note is.
    if any(part.startswith(".") for part in rel.parts):
        return None
    if any(part.lower() == "templates" for part in rel.parts):
        return None

    return vault / rel


def forget_note(collection, note):
    """Drop every chunk belonging to a note that is no longer on disk."""
    collection.delete(where={"source": str(note)})


def _index_note(collection, note, debug=False):
    """Chunk one note and write it to the collection, replacing what was there.

    The delete is what keeps a shrinking note honest. Ids are `{note}_{i}`, so an
    upsert only overwrites the chunks the new version happens to reach - edit a note
    down from five chunks to three and chunks 3 and 4 survive, still retrievable,
    still holding text that is no longer in the note. Clearing the note's existing
    chunks first is the only way the store ends up matching the file on disk.
    """
    note_id = re.sub(r"[/ ]", "-", str(note))

    collection.delete(where={"source": str(note)})

    text = read_note(note)
    chunks = chunk(text, 1000, 100)
    written = 0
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
        written += 1
        if debug:
            print(f"Indexed {note.name} chunk {i} ({len(chunk_text)} characters)")

    return written


def build_index(vault, db, debug=False):
    """Build an index of all notes in the vault and store it in the database."""
    collection = open_collection(db)
    for note in iter_markdown(vault):
        _index_note(collection, note, debug=debug)

    print("total chunks stored:", collection.count())

    if debug:
        sample = collection.peek(limit=3)
        print(sample["ids"])
        print(sample["metadatas"])


def index_paths(paths, vault, db, debug=False):
    """Re-index just the given notes, leaving the rest of the store alone.

    Every path is respelled to match how `build_index` would have written it, which
    is `VAULT_PATH` + the note's position under it - the configured spelling, symlinks
    and all, because rglob keeps the prefix it was handed. Chunk ids and the `source`
    metadata are both derived from that string, so a caller passing the same file by
    another name (a resolved path, a relative one) would delete nothing and insert a
    second copy of the note under the second name. Comparison happens on the resolved
    forms; only the stored spelling is rebuilt from the configured one.

    A path that has been deleted or renamed since it was written still gets its old
    chunks cleared: the note is gone, so its chunks should be too.
    """
    collection = open_collection(db)

    vault = Path(vault)
    vault_real = vault.resolve()

    indexed = 0
    for raw in paths:
        note = vault_spelling(raw, vault, vault_real)

        if note is None:
            print(f"skipped (not a vault note): {raw}")
            continue

        if not Path(raw).resolve().is_file():
            forget_note(collection, note)
            print(f"gone, chunks cleared: {note.name}")
            continue

        written = _index_note(collection, note, debug=debug)
        indexed += 1
        print(f"indexed {note.name} ({written} chunks)")

    return indexed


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
