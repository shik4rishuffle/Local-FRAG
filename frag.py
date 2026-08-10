"""Command-line entry point: index / ask / chat."""

import argparse
import sys

try:
    # Importing it is the whole point - it's what makes input() editable.
    import readline
except ImportError:
    readline = None

from config import CHOSEN_LLM, DB_PATH, VAULT_PATH
from providers import provider_names, valid_provider
from rag import ask, search
from store import build_index

COMMANDS = ["index", "ask", "chat", "search"]


def enable_line_editing():
    """Bind alt/ctrl + arrow to word jumps at the chat prompt.

    Plain input() has no line editing at all - left-arrow prints an escape code
    instead of moving the cursor. Importing readline fixes that on its own, and
    brings history (up-arrow) with it.

    Word jumps still need binding, because terminals disagree about what alt+arrow
    sends: some emit `esc b`/`esc f` (already bound), others one of the `esc [1;3D`
    family, which isn't. Binding the lot is harmless - an unused sequence just sits
    there. macOS Python links against libedit rather than GNU readline, and the two
    want different syntax for the same binding.
    """
    if readline is None:
        return

    libedit = "libedit" in (readline.__doc__ or "")

    backward, forward = (
        ("ed-prev-word", "em-next-word")
        if libedit
        else ("backward-word", "forward-word")
    )

    sequences = {
        r"\e[1;3D": backward,  # alt+left
        r"\e[1;3C": forward,  # alt+right
        r"\e[1;5D": backward,  # ctrl+left
        r"\e[1;5C": forward,  # ctrl+right
        r"\e\e[D": backward,  # alt+left, as esc-prefixed arrow
        r"\e\e[C": forward,
    }

    for sequence, action in sequences.items():
        if libedit:
            readline.parse_and_bind(f'bind "{sequence}" {action}')
        else:
            readline.parse_and_bind(f'"{sequence}": {action}')


def build_parser():
    parser = argparse.ArgumentParser(
        description="Ask questions about your Obsidian vault, answered from your own notes."
    )

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("index", help="build or refresh the vector store")

    ask_command = subparsers.add_parser("ask", help="ask a single question")
    ask_command.add_argument("question")
    ask_command.add_argument(
        "--dev",
        action="store_true",
        help="print the retrieved chunks and their distances alongside the answer",
    )

    search_command = subparsers.add_parser(
        "search", help="print the retrieved chunks without asking a model"
    )
    search_command.add_argument("question")
    search_command.add_argument(
        "-k",
        type=int,
        default=5,
        help="how many chunks to retrieve (default 5)",
    )

    chat_command = subparsers.add_parser("chat", help="ask questions in a loop")
    chat_command.add_argument(
        "--dev",
        action="store_true",
        help="print the retrieved chunks and their distances alongside each answer",
    )

    return parser


if __name__ == "__main__":
    parser = build_parser()

    # A bare question implies `ask`, so `frag.py "what do I know about X"` works.
    first = sys.argv[1] if len(sys.argv) > 1 else None

    if first is not None and first not in COMMANDS and not first.startswith("-"):
        sys.argv.insert(1, "ask")

    args = parser.parse_args()

    # Checked once at startup rather than per question - indexing doesn't need a model.
    if args.command in ("ask", "chat") and not valid_provider(CHOSEN_LLM):
        sys.exit(
            f"CHOSEN_LLM must be one of: {provider_names()} "
            f"(got {CHOSEN_LLM!r}). Set it in .env.local - see .env.example."
        )

    if args.command == "index":
        print("indexing...")
        build_index(VAULT_PATH, DB_PATH)
        print("all done :)")

    elif args.command == "search":
        print(search(args.question, DB_PATH, k=args.k))

    elif args.command == "ask":
        message = ask(args.question, DB_PATH, dev=args.dev, provider=CHOSEN_LLM)
        print(message)

    elif args.command == "chat":
        enable_line_editing()
        while True:
            try:
                cat = input("> ")
                if cat.lower() in ["exit", "quit", ""]:
                    break
                print(ask(cat, DB_PATH, dev=args.dev, provider=CHOSEN_LLM))
            except (EOFError, KeyboardInterrupt):
                break

    else:
        parser.print_help()
        sys.exit()
