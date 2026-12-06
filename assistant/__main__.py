"""CLI entrypoint for quick interactive or single-question demos."""
from __future__ import annotations

import json
import shutil
import sys
import textwrap

from .qa import answer


def _wrap_width() -> int:
    cols = shutil.get_terminal_size((90, 24)).columns
    return max(40, min(cols - 10, 88))


def _print_result(result: dict) -> None:
    width = _wrap_width()
    wrapped_answer = textwrap.fill(
        result["answer"],
        width=width,
        initial_indent="Answer : ",
        subsequent_indent="         ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    sec_text = str(result["section"]) if result["section"] is not None else "None"
    wrapped_section = textwrap.fill(
        sec_text,
        width=width,
        initial_indent="Section: ",
        subsequent_indent="         ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    print(wrapped_answer)
    print(wrapped_section)


def main() -> None:
    args = sys.argv[1:]
    if args:
        if args[0] == "--json":
            query = " ".join(args[1:])
            print(json.dumps(answer(query), indent=2, ensure_ascii=False))
            return
        query = " ".join(args)
        _print_result(answer(query))
        return

    print("HR Policy Assistant (type 'exit' to quit)")
    while True:
        try:
            query = input("\nQuestion: ").strip()
        except EOFError:
            break
        if not query or query.lower() in {"exit", "quit"}:
            break
        _print_result(answer(query))


if __name__ == "__main__":
    main()
