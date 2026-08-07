# Obby-RAG - TODOs & Improvements

Running list of pipeline improvements to pick up when there's time. Origin: a
discussion about whether the Obsidian vault (atomic notes + a large linked
"handbook" overview doc) retrieves well, and how to make markdown-with-wikilinks
work better in the RAG pipeline.

## Retrieval-quality improvements

### 1. Header-aware (semantic) chunking

**What:** Chunk markdown by heading structure (split on `##` / `###`), not
fixed-size character/token windows.

**Why:** Fixed-size chunking cuts mid-section and glues the tail of one topic to
the head of the next, producing incoherent chunks that retrieve badly. The vault
notes (and the handbook) have clean H2/H3 structure precisely so each section
becomes a self-contained chunk. This is the single highest-leverage change - it
does more for retrieval than any file reshuffle.

**How:** Use a header-aware splitter (e.g. LangChain `MarkdownHeaderTextSplitter`,
LlamaIndex `MarkdownNodeParser`, or a custom split on heading regex). Keep a
secondary size cap so an over-long section still gets sub-split, but split on
headings first.

### 2. Prepend context to each chunk before embedding

**What:** Before embedding a chunk, prepend the note title + the section heading
path, and ideally the frontmatter `summary`.

**Why:** An embedded chunk is retrieved out of context. On its own, a chunk that
reads "the role must own its database..." is ambiguous; prefixed with
"skeleton-crew-handbook > Shared Postgres model" it embeds and matches far
better. The vault notes all carry a `summary:` in frontmatter - reuse it.

**How:** At ingest, build each chunk's text as:
`"{note_title} > {heading_path}\n{summary}\n\n{chunk_body}"`. Store title /
heading / summary as metadata too so they can also be surfaced at query time.

## Follow-on recommendations

- **Do not split the handbook (or other overview docs) into per-section files.**
  The detail already lives in atomic, single-topic notes. Splitting the overview
  would create near-duplicate chunks that compete in the vector search and dilute
  precision. Keep the two layers: atomic notes = detail chunks, handbook =
  overview/router chunk that answers "big picture / how it all fits" queries.
- **Wikilinks are inert for standard RAG.** A vector DB embeds text; `[[foo]]` is
  literal characters, not a pointer it resolves. Links help humans + Obsidian +
  graph-RAG only. Making a doc link-heavier or lighter won't change retrieval in
  a naive pipeline. (See the link-aware and graph-RAG todos below to change that.)
- **Exclude low-value sections from embedding.** A bare list of `[[links]]` (e.g.
  a handbook "Index of platform notes" section) is near-useless as a chunk.
  Skip these at ingest (see skippable-markers todo).
- **Lean on frontmatter.** `tags` and `summary` are good metadata for filtering
  and for the prepend step. Keep summaries tight and descriptive.

## TODOs

- [ ] **Check if the indexer is link-aware.** Confirm whether the current ingest
      resolves/uses `[[wikilinks]]` at all, or treats them as plain text. Decides
      whether links can drive retrieval or are purely navigational today.
- [ ] **Create skippable markers.** Add a convention (e.g. an HTML comment
      `<!-- rag:skip -->` ... `<!-- rag:endskip -->`, or a frontmatter/section
      flag) so link-index sections and other non-semantic content are excluded
      from embedding. Then wire the ingest step to honour it.
- [ ] **Research graph-RAG.** Evaluate making `[[links]]` matter for retrieval:
      either (a) preprocess links into a short "related:" context appended to each
      chunk, or (b) store note-to-note edges as metadata and expand retrieval
      along edges. Assess complexity vs. retrieval gain before committing.
- [ ] **Auto-index scribe-touched notes into the vector DB.** After the `/scribe`
      skill creates or updates any vault note, trigger an incremental re-embed of
      just those files (upsert by note path/id) so RAG never serves stale content.
      Implement as a post-write hook at the end of the scribe run (or a
      file-watcher on the vault) that re-chunks + re-embeds only the changed notes
      rather than reindexing the whole vault.
