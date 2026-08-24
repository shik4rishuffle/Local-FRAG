"""Command-line entry point: index / ask / chat."""

import argparse
import sys

from config import CHOSEN_LLM, DB_PATH, VAULT_PATH
from providers import provider_names, valid_provider
from rag import ask, search
from store import build_index, index_paths
from watch import watch

COMMANDS = ["index", "ask", "chat", "search", "watch"]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Ask questions about your Obsidian vault, answered from your own notes."
    )

    subparsers = parser.add_subparsers(dest="command")

    index_command = subparsers.add_parser(
        "index", help="build or refresh the vector store"
    )
    index_command.add_argument(
        "paths",
        nargs="*",
        help="notes to re-index; omit to walk the whole vault",
    )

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

    subparsers.add_parser(
        "watch", help="stay running and re-index notes as they change"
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
        if args.paths:
            index_paths(args.paths, VAULT_PATH, DB_PATH)
        else:
            print("indexing...")
            build_index(VAULT_PATH, DB_PATH)
            print("all done :)")

    elif args.command == "watch":
        watch(VAULT_PATH, DB_PATH)

    elif args.command == "search":
        print(search(args.question, DB_PATH, k=args.k))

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
