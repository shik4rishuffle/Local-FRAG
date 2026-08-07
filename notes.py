"""Finding, reading and chunking the markdown notes in a vault."""

import re
from pathlib import Path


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
