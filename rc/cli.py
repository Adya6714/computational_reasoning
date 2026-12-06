"""CLI entry point for the rc package.

Subcommands are stubs until their checklist items are implemented.
"""

from __future__ import annotations

import argparse

# subcommand -> checklist item shown in the stub message
SUBCOMMANDS: dict[str, str] = {
    "fetch": "1.1",
    "inventory": "1.2",
    "screen": "1.3",
    "show": "1.4",
    "select": "1.7",
    "split": "1.13",
    "reproduce": "1.5",
    "label-packet": "1.10",
    "run": "2.4",
    "report": "3.3",
}
IMPLEMENTED = {"run-all"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rc.cli",
        description="Computational Reasoning CLI (skeleton stubs).",
    )
    sub = parser.add_subparsers(dest="command")
    for name in SUBCOMMANDS:
        sub.add_parser(name, help=f"checklist item {SUBCOMMANDS[name]}")
    ra = sub.add_parser("run-all", help="resumable toy CPU campaign")
    ra.add_argument("--config", required=True)
    ra.add_argument("--only", nargs="*")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "fetch":
        from rc.data.swebp import fetch_dataset

        path, sha = fetch_dataset()
        print(f"dataset ready: {path} sha256={sha}")
        return 0
    if args.command == "inventory":
        from rc.data.swebp import build_inventory

        rows, _ = build_inventory()
        print(f"question ledger written: {len(rows)} rows")
        return 0
    if args.command == "run-all":
        from rc.campaign import run_all
        st = run_all(args.config, args.only)
        return 0 if all(v.get("status") == "done" for v in st["tasks"].values()) else 1
    item = SUBCOMMANDS[args.command]
    print(f"not implemented yet (checklist item {item})")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
