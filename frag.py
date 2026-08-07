import argparse
import os
import re
import sys
from pathlib import Path

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(".env.local")

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
system_prompt = """answer only from the notes; cite inline as [n]; if it's not in the notes, say so and don't invent. Be blunt"""


def iter_markdown(vault):
    """Yield each real .md note under `vault`,
    skipping hidden + template files."""

    vault = Path(vault)

    for note in vault.rglob("*.md"):
        if any(part.startswith(".") for part in note.parts):
            continue
        if any(part.lower() == "templates" for part in note.parts):
            continue
        yield note


def read_note(path):
    """Read a note and return its content as a string."""
    text = path.read_text(encoding="utf-8", errors="ignore")

    return re.sub(r"\A---.*?---", "", text, count=1, flags=re.DOTALL).strip()


def chunk(text, size, overlap, debug=False):
    """Split a string into chunks of a given size with a given overlap."""
    crate = ""
    chunks = []
    if overlap == 0:
        overlap = 1

    split_text = [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
    if debug:
        print(f"Split text into {len(split_text)} paragraphs")

    normalized = []

    for paragraph in split_text:
        if len(paragraph) > size:
            if debug:
                print(f"Paragraph too long: {len(paragraph)} characters")
            for i in range(0, len(paragraph), size):
                normalized.append(paragraph[i : i + size])

        else:
            normalized.append(paragraph)
    for paragraph in normalized:
        if len(paragraph) > (size - len(crate)):
            if debug:
                print("Crate Full")
            chunks.append(crate.strip())
            crate = crate[-overlap:]

        crate += paragraph + "\n\n"

    if crate:
        chunks.append(crate.strip())

    if debug:
        print([len(c) for c in chunks])
    return chunks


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


def ask(question, db, k=5, dev=False):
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
    message = client.messages.create(
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": content}],
        model="claude-haiku-4-5-20251001",
    )

    if dev:
        print(f"retrieved {len(hits)} chunks (lower distance = closer in meaning)")
        for i, hit in enumerate(hits, 1):
            print(f"  [{i}] {hit['distance']:.3f}  {Path(hit['source']).resolve()}")
        print()

    return message.content[0].text


if __name__ == "__main__":
    vault = os.environ.get("VAULT_PATH")
    db = os.environ.get("DB_PATH")

    commands = ["index", "ask", "chat"]

    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(dest="command")

    index_command = subparsers.add_parser("index")

    ask_command = subparsers.add_parser("ask")
    ask_command.add_argument("question")
    ask_command.add_argument(
        "--dev",
        action="store_true",
        help="print the retrieved chunks and their distances alongside the answer",
    )

    chat_command = subparsers.add_parser("chat")
    chat_command.add_argument(
        "--dev",
        action="store_true",
        help="print the retrieved chunks and their distances alongside each answer",
    )

    first = sys.argv[1] if len(sys.argv) > 1 else None

    if first is not None and first not in commands and not first.startswith("-"):
        sys.argv.insert(1, "ask")

    args = parser.parse_args()

    if args.command == "index":
        print("indexing...")
        build_index(vault, db)
        print("all done :)")

    elif args.command == "ask":
        message = ask(args.question, db, dev=args.dev)
        print(message)

    elif args.command == "chat":
        while True:
            try:
                cat = input("> ")
                if cat.lower() in ["exit", "quit", ""]:
                    break
                print(ask(cat, db, dev=args.dev))
            except (EOFError, KeyboardInterrupt):
                break

    else:
        parser.print_help()
        sys.exit()
