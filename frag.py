"""Command-line entry point: index / ask / chat."""

import argparse
import sys

from config import CHOSEN_LLM, DB_PATH, VAULT_PATH
from providers import provider_names, valid_provider
from rag import ask
from store import build_index

COMMANDS = ["index", "ask", "chat"]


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

    elif args.command == "ask":
        message = ask(args.question, DB_PATH, dev=args.dev, provider=CHOSEN_LLM)
        print(message)

    elif args.command == "chat":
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
