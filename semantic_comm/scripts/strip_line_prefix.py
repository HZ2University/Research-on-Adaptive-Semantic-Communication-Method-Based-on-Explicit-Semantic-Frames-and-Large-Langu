#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remove a leading numeric index and following whitespace from each line.

Matches: optional BOM, then digits at line start, then tab or spaces.
Lines without this prefix are left unchanged.

用法（在 semantic_comm 目录下）::

  python scripts/strip_line_prefix.py data/gen_lp5b.txt -o data/gen_lp5b_clean.txt

  # 直接覆盖原文件（先写临时文件再替换）
  python scripts/strip_line_prefix.py data/gen_lp5b.txt --in-place
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

_LINE_PREFIX = re.compile(r"^\d+\s+")

_ROOT = Path(__file__).resolve().parent.parent


def strip_lines(text: str) -> str:
    if text.startswith("\ufeff"):
        text = text[1:]
    ends_with_newline = bool(text) and text.endswith(("\n", "\r\n"))
    lines = text.splitlines()
    stripped = [_LINE_PREFIX.sub("", line, count=1) for line in lines]
    out = "\n".join(stripped)
    if ends_with_newline:
        out += "\n"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Strip leading line numbers from a text file.")
    parser.add_argument("input", type=Path, help="Input .txt path")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path (default: print to stdout if not --in-place)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite INPUT after stripping (atomic replace on same filesystem)",
    )
    args = parser.parse_args()

    inp = args.input if args.input.is_absolute() else _ROOT / args.input
    if not inp.is_file():
        print(f"Not a file: {inp}", file=sys.stderr)
        return 1

    raw = inp.read_text(encoding="utf-8", errors="replace")
    result = strip_lines(raw)

    if args.in_place:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            prefix="strip_prefix_",
            suffix=".tmp",
            dir=inp.parent,
        ) as tmp:
            tmp.write(result)
            tmp_path = tmp.name
        try:
            shutil.move(tmp_path, inp, copy_function=shutil.copy2)
        except OSError:
            Path(tmp_path).unlink(missing_ok=True)
            raise
        return 0

    if args.output is not None:
        out = args.output if args.output.is_absolute() else _ROOT / args.output
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result, encoding="utf-8", newline="")
        return 0

    sys.stdout.write(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
