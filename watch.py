"""Watch the vault and keep the index in step with it.

A long-lived alternative to re-running `index` by hand. It earns its keep two ways:
the embedding model is loaded once instead of per run, so a note is indexed in
milliseconds rather than seconds; and it sees deletes and renames, which a scan of
what currently exists on disk can't tell apart from "never indexed".

Three moving parts:

**Catch-up** - on startup, stat every note and compare against the mtimes recorded on
the last run. Only what actually drifted gets re-indexed, so a restart is cheap. This
is also what makes the queue below safe to keep in memory: anything lost to a crash is
found again by the next catch-up.

**Queue** - FSEvents callbacks arrive on the observer's own thread, so they do nothing
but record a path and a deadline. Indexing on that thread would block the callback and
let events pile up in watchdog's buffer until they're dropped. Coalescing by path
matters more than it sounds: a single editor save produces several modify events.

**Worker** - one thread, draining the queue once a path has been quiet for the debounce
window. One and not a pool because the store is sqlite underneath, which takes a single
writer; serialising here is simpler than discovering that under load.
"""

import json
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from notes import iter_markdown
from store import _index_note, forget_note, open_collection, vault_spelling

# How long a path must sit unchanged before it is indexed. One save generates a burst
# of events; this collapses the burst into one write.
DEBOUNCE_SECONDS = 2.0

# How often the worker looks for paths whose debounce window has closed.
POLL_SECONDS = 0.5


def _state_file(db):
    return Path(str(db) + "-watch-state.json")


def _load_state(db):
    try:
        return json.loads(_state_file(db).read_text())
    except (OSError, ValueError):
        return {}


def _save_state(db, state):
    try:
        _state_file(db).write_text(json.dumps(state))
    except OSError as e:
        print(f"could not write watch state: {e}", flush=True)


class _Queue:
    """Paths waiting to be indexed, coalesced by path.

    A path already waiting has its deadline pushed back rather than being queued twice,
    so a file being saved repeatedly is indexed once after the writing stops - not once
    per save, and never while it is still being written.
    """

    def __init__(self, debounce=DEBOUNCE_SECONDS):
        self._debounce = debounce
        self._pending = {}
        self._lock = threading.Lock()

    def put(self, note):
        with self._lock:
            self._pending[str(note)] = time.monotonic() + self._debounce

    def take_ready(self):
        """Return the paths whose quiet period has elapsed, removing them."""
        now = time.monotonic()
        with self._lock:
            ready = [p for p, deadline in self._pending.items() if deadline <= now]
            for p in ready:
                del self._pending[p]
        return ready

    def depth(self):
        with self._lock:
            return len(self._pending)


class _Handler(FileSystemEventHandler):
    """Turns filesystem events into queued paths. Runs on the observer thread.

    Deliberately does no work beyond filtering - see the module docstring.
    """

    def __init__(self, queue, vault, vault_real):
        self._queue = queue
        self._vault = vault
        self._vault_real = vault_real

    def _note(self, path):
        return vault_spelling(path, self._vault, self._vault_real)

    def _touch(self, path):
        note = self._note(path)
        if note is not None:
            self._queue.put(note)

    def on_created(self, event):
        if not event.is_directory:
            self._touch(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._touch(event.src_path)

    def on_deleted(self, event):
        # Queued rather than deleted here: the worker re-checks the disk, so a
        # delete-then-recreate (how some editors save) settles on the right answer.
        if not event.is_directory:
            self._touch(event.src_path)

    def on_moved(self, event):
        # Both ends matter - the old name has chunks to drop, the new one has none yet.
        if not event.is_directory:
            self._touch(event.src_path)
            self._touch(event.dest_path)


def _apply(collection, note, state):
    """Index a note, or forget it if it has gone. Returns a line to log, or None."""
    key = str(note)

    if not note.exists():
        forget_note(collection, note)
        state.pop(key, None)
        return f"removed {note.name}"

    written = _index_note(collection, note)
    state[key] = note.stat().st_mtime
    return f"indexed {note.name} ({written} chunks)"


def _catch_up(collection, vault, state):
    """Index whatever changed while the watcher wasn't running.

    Stat-only for unchanged notes, so this stays fast on a big vault - the expensive
    part is embedding, and that only happens for files whose mtime actually moved.
    """
    seen = set()
    changed = 0

    for note in iter_markdown(vault):
        key = str(note)
        seen.add(key)
        mtime = note.stat().st_mtime
        if state.get(key) == mtime:
            continue
        _index_note(collection, note)
        state[key] = mtime
        changed += 1

    # Anything we indexed before but can no longer find has been deleted or renamed
    # while we were off. Its chunks are still in the store, pointing at nothing.
    gone = [key for key in state if key not in seen]
    for key in gone:
        forget_note(collection, Path(key))
        del state[key]

    return changed, len(gone)


def watch(vault, db):
    """Index the vault, then keep indexing it as it changes. Blocks until interrupted."""
    vault = Path(vault)
    vault_real = vault.resolve()

    if not vault_real.is_dir():
        raise SystemExit(f"vault not found: {vault}")

    # Read one entry before settling in. On macOS a vault under ~/Library/CloudStorage
    # (iCloud, Google Drive, Dropbox) is TCC-protected: a process launched by launchd
    # is refused, and unlike a terminal it has no way to ask. Left unchecked that shows
    # up as a daemon sitting at 0% CPU forever, which looks like a hang in this code
    # rather than a permission that was never granted.
    try:
        next(vault_real.iterdir(), None)
    except PermissionError:
        raise SystemExit(
            f"cannot read {vault}: permission denied.\n"
            "If this is running under launchd, grant Full Disk Access to the binary "
            "in the agent's ProgramArguments (System Settings > Privacy & Security > "
            "Full Disk Access), then restart the agent."
        )

    print(f"loading index ({db})...", flush=True)
    collection = open_collection(db)
    state = _load_state(db)

    print(f"catching up on {vault}...", flush=True)
    changed, gone = _catch_up(collection, vault, state)
    _save_state(db, state)
    print(
        f"caught up: {changed} changed, {gone} removed, {collection.count()} chunks total",
        flush=True,
    )

    queue = _Queue()
    observer = Observer()
    observer.schedule(_Handler(queue, vault, vault_real), str(vault_real), recursive=True)
    observer.start()
    print(f"watching {vault} (ctrl-c to stop)", flush=True)

    try:
        while True:
            time.sleep(POLL_SECONDS)

            ready = queue.take_ready()
            if not ready:
                continue

            for path in ready:
                try:
                    line = _apply(collection, Path(path), state)
                except Exception as e:
                    # One bad note must not take the watcher down with it.
                    print(f"failed on {path}: {e}", flush=True)
                    continue
                if line:
                    print(line, flush=True)

            _save_state(db, state)
    except KeyboardInterrupt:
        print("stopping...", flush=True)
    finally:
        observer.stop()
        observer.join()
        _save_state(db, state)
