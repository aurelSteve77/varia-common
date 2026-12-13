"""Command line entry point: ``varia-common export-schemas <dir>``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from varia_common.schemas import export_schemas


def app(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="varia-common")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export-schemas", help="Write JSON Schemas for varia-front.")
    export.add_argument("out_dir", nargs="?", default="schemas")
    args = parser.parse_args(argv)
    if args.command == "export-schemas":
        for path in export_schemas(args.out_dir):
            print(path)


if __name__ == "__main__":
    app()
