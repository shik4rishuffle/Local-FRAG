"""Settings, loaded once from .env.local."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Anchored to this file, not the working directory, so the tool works from anywhere.
load_dotenv(Path(__file__).parent / ".env.local")


def _setting(name, default):
    """Read an env var, falling back to `default` when it's missing OR empty.

    A bare os.environ.get(name, default) only covers the missing case - a key that
    exists with an empty value (VAULT_PATH= in the file) returns "" and skips the
    default entirely.
    """
    return os.environ.get(name, "").strip() or default


def _int_setting(name, default):
    """Read an env var that has to be a positive integer, ignoring anything else."""
    value = _setting(name, "")
    return int(value) if value.isdigit() and int(value) > 0 else default


VAULT_PATH = _setting("VAULT_PATH", "vault")
DB_PATH = _setting("DB_PATH", ".frag-db")
CHOSEN_LLM = _setting("CHOSEN_LLM", "").lower()

# How many CPU threads the local embedding model may use. Left uncapped it takes
# the whole machine; 2 keeps indexing usable in the background - see embedder.py.
EMBED_THREADS = _int_setting("EMBED_THREADS", 2)
