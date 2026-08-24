# Local-FRAG — chat with your Obsidian vault

A command-line RAG tool that answers questions about your own notes. It retrieves the
notes relevant to your question and has Claude answer *from them*, with inline citations —
and refuses to answer when the notes don't cover it, rather than inventing something.

Your notes are embedded **locally** — the full text never leaves your machine. Only the
handful of chunks retrieved for a given question are sent to the model as context.

Works with **Claude, GPT or Gemini** — pick one in `.env.local`. Because embedding and
retrieval both run locally, swapping provider doesn't touch the index.

Built from scratch, by hand. No RAG framework — just `pathlib`, `re`, Chroma, and the
providers' own SDKs.

## How it works

Four moving parts, in order:

**Chunk** — This breaks documents into smaller pieces. An LLM can't usefully process a
huge document in one go, so you split it into manageable segments. Also, one vector for a
whole note is a blurry average of everything in it, so the one relevant paragraph can
never surface on its own. Small chunk = one topic = retrievable.

In this RAG we chunk by 1000 chars with an overlap of 100.

- **Overlap** - This ensures that text that straddles a cut retains its accuracy. The
  setup on one side of a cut and the answer on the other will lose the value of that
  information completely. This takes care of the stragglers.

**Embed** — Convert each chunk into a vector (a long list of numbers) that represents its
meaning. You use an embedding model - not a chat model, a specialised one.

Embedder used here: Chroma's default, `all-MiniLM-L6-v2`, which runs locally.

The key property: chunks with similar meaning end up with similar vectors. "How to treat a
cold" and "remedies for the common cold" would be close together in vector space even
though they use different words.

The vectors live locally in `.frag-db/`.

**Retrieve** — Your question gets embedded by the same model, then Chroma finds the chunks
whose vectors sit nearest to it and hands them back with their source note and a distance
value. Lower distance = closer in meaning. Two things worth knowing: it always returns `k`
chunks (5 by default) whether or not any of them are actually relevant, and there's no
universal distance cutoff that separates good hits from bad — an on-topic hit might land
around 1.26 and a totally unrelated one around 1.54, which isn't a gap you can reliably
draw a line through. Retrieval stops here; it just returns the hits.

**Ground** — By adding hard rules in the system prompt for the model call, we force it
to answer only on the information in the retrieved chunks, cite them inline as `[1]`,
`[2]`, and say so plainly when the notes don't cover the question. No external context.
This is what does the refusing — not a distance threshold.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+.

```
git clone https://github.com/shik4rishuffle/Local-FRAG.git
cd Local-FRAG
uv sync
```

Copy `.env.example` to `.env.local` and fill it in:

```
cp .env.example .env.local
```

| variable | required | what it's for |
|---|---|---|
| `CHOSEN_LLM` | yes | which model answers: `anthropic`, `openai` or `gemini` |
| `ANTHROPIC_API_KEY` | if chosen | key from [console.anthropic.com](https://console.anthropic.com/settings/keys) |
| `OPENAI_API_KEY` | if chosen | key from [platform.openai.com](https://platform.openai.com/api-keys) |
| `GEMINI_API_KEY` | if chosen | key from [aistudio.google.com](https://aistudio.google.com/apikey) |
| `VAULT_PATH` | yes | absolute path to your Obsidian vault, or a copy of it |
| `DB_PATH` | yes | where the Chroma vector store is written — use an **absolute** path (see below). `.frag-db` in the repo root is gitignored |

> **Make `DB_PATH` absolute.** It's passed straight to Chroma, so a relative value like
> `.frag-db` resolves against whatever directory you happen to be in. Index from the repo
> and then query from somewhere else and you'll get `no chunks indexed - run "frag.py index"
> first` — the index is fine, you're just pointing at a directory that has no store in it.
> An absolute path (`/Users/you/Local-FRAG/.frag-db`) makes the tool work from anywhere,
> which is what the [agent usage](#for-coding-agents) below assumes.

You only need a key for the provider you actually pick. Retrieval is identical either way —
the provider choice only affects which model writes the final answer, so you can switch
between them without re-indexing.

`.env.local` is gitignored, so your keys and the location of your notes never leave your
machine.

Point `VAULT_PATH` at your real vault if you're happy to — the tool only ever **reads**,
it never writes to your notes. If you'd rather be careful while you try it out, copy some
notes into `./vault/` in the repo (that folder is gitignored too) and point `VAULT_PATH`
there.

Hidden folders like `.obsidian/` and `.trash/`, plus any `templates/` folder, are skipped
automatically.

## Usage

```
uv run frag.py index
```
Walks the vault, chunks every note, embeds the chunks and writes them to the local Chroma
store. Run it again whenever your notes change — it upserts, so re-running refreshes
rather than duplicating.

```
uv run frag.py ask "what do I know about docker containers"
```
One question, one cited answer. The `ask` verb is optional — a bare
`uv run frag.py "your question"` works too.

```
uv run frag.py search "docker containers" -k 5
```
Retrieval only — prints the chunks, their distances and the full path to each source
note, with no model call and no API key needed. This is the entry point for *another*
agent (see [For coding agents](#for-coding-agents)): when the thing asking is already a
model, it wants the notes themselves, not a second model's summary of them. `-k` sets
how many chunks come back (5 by default).

```
uv run frag.py watch
```
Stays running and re-indexes notes as they change, so you never have to remember to
re-run `index`. It's also the fastest way to index: the embedding model is loaded once
at startup rather than per run, so a saved note is indexed in milliseconds.

On startup it stats every note and compares against the mtimes from its last run,
re-indexing only what drifted while it wasn't running — so restarts are cheap and a
stretch of downtime isn't a hole in the index. Deletes and renames are handled too,
which a plain re-scan can't do: a note that no longer exists looks identical to one
that was never indexed, so its stale chunks would otherwise sit there forever.

Filesystem events arrive in bursts — a single editor save emits several — so each path
is debounced for two seconds and coalesced, then indexed by a single worker.

```
uv run frag.py chat
```
A prompt loop for asking several questions in a row. `exit`, `quit`, an empty line, Ctrl-C
or Ctrl-D all leave.

### `--dev`

Both `ask` and `chat` take a `--dev` flag, which prints the chunks that were actually
retrieved — with their distances and the full path to the source note — so you can check
what each `[n]` marker points at and whether the answer was grounded in the right thing:

```
uv run frag.py ask "what do I know about docker containers" --dev

retrieved 5 chunks (lower distance = closer in meaning)
  [1] 1.263  /Users/you/vault/dev/docker-compose-project-names.md
  [2] 1.291  /Users/you/vault/dev/traefik-labels.md
  ...
```

This is the main debugging tool for bad answers. A wrong answer is nearly always a
retrieval problem, not a prompt problem — `--dev` tells you which.

### Running `watch` in the background (macOS)

A `launchd` agent keeps it alive across crashes, logout and reboot. Point
`ProgramArguments` at `uv`, pass `run --project /path/to/Local-FRAG
/path/to/Local-FRAG/frag.py watch`, and set `RunAtLoad` and `KeepAlive` to true. Give it
a `ThrottleInterval` — without one, a watcher that dies at startup respawns in a tight
loop. Load it with `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/<label>.plist`.

> **Vaults in iCloud, Google Drive or Dropbox need Full Disk Access.** Anything under
> `~/Library/CloudStorage` is TCC-protected. A terminal has usually been granted access
> already, so `watch` runs fine by hand — but a `launchd` agent inherits nothing and
> cannot put up a prompt, so it is simply refused. Grant Full Disk Access to the binary
> named in `ProgramArguments` (System Settings → Privacy & Security → Full Disk Access),
> then restart the agent. `watch` checks for this at startup and exits with a message
> rather than sitting there doing nothing.

## For coding agents

`search` makes the vault readable by an agent that already has a shell — Claude Code, or
anything else that can run a command. It needs two things: a way to run the tool, and a
rule for *when* your notes are worth consulting.

**Running it from anywhere** — `--project` points uv at this repo without changing
directory. Set `DB_PATH` and `VAULT_PATH` in `.env.local` to absolute paths and cwd stops
mattering — a relative `DB_PATH` is the usual reason this works in the repo and nowhere else:

```
uv run --project /path/to/Local-FRAG /path/to/Local-FRAG/frag.py search "traefik labels"
```

**Knowing when to look** — that's the harder half, and it isn't solved in this repo. In
Claude Code it's a skill: the one-line `description` in its frontmatter is what gets
matched against the conversation, so it has to describe the *situations* ("the user
refers to a past decision they documented", "the question is about their own setup") and
not just the tool. The skill body then covers the things retrieval won't tell you —
that `k` chunks always come back whether or not any are relevant, that the distances have
no usable cutoff, and that a truncated chunk means go and read the source note.

A skill costs nothing until it fires, which is why this is a CLI rather than an MCP
server: an MCP server's tool descriptions sit in every session's context whether you
touch your notes or not. If you want the vault available somewhere with no shell (Claude
Desktop, say), wrap `search` in an MCP server instead — the retrieval side doesn't change.

## Roadmap

See [todos-and-improvements.md](todos-and-improvements.md) — header-aware chunking,
prepending note/heading context before embedding, incremental re-indexing, and notes on
making `[[wikilinks]]` matter for retrieval.

## Licence

MIT — see [LICENSE](LICENSE).
