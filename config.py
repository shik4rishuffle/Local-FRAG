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


VAULT_PATH = _setting("VAULT_PATH", "vault")
DB_PATH = _setting("DB_PATH", ".frag-db")
CHOSEN_LLM = _setting("CHOSEN_LLM", "").lower()
