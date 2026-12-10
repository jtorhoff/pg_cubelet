#!/usr/bin/env python3
"""The pg_pinecone -> pg_cubelet rename, as text rules.

Rewrites the files named in place, or stdin to stdout with none. Run an upstream pg_pinecone patch
through it before applying it here (paths included):

    git -C ../pg_pinecone format-patch -1 <sha> --stdout | scripts/rename-map.py | git am -3

Leaves the company, its service and its URLs (Pinecone, pinecone.io, pinecone-io/...) alone: those
are not the extension's name.
"""
import re
import sys

RULES = [
    (re.compile(r"pg_pinecone"), "pg_cubelet"),
    (re.compile(r"PG_PINECONE"), "PG_CUBELET"),
    (re.compile(r"pg-pinecone"), "pg-cubelet"),
    (re.compile(r"PgPinecone"), "PgCubelet"),
    (re.compile(r"Pinecone for Postgres"), "pg_cubelet"),
    # Default index names: <table>_<column>_pinecone_idx.
    (re.compile(r"_pinecone_idx\b"), "_cubelet_idx"),
    # The schema, the access method and the GUC prefix: the bare word, not pinecone.io or pinecone-io.
    (re.compile(r"(?<![\w./@-])pinecone(?![\w-])(?!\.io\b)"), "cubelet"),
]


def rename(text: str) -> str:
    for pattern, replacement in RULES:
        text = pattern.sub(replacement, text)
    return text


def main() -> int:
    if len(sys.argv) == 1:
        sys.stdout.write(rename(sys.stdin.read()))
        return 0
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        renamed = rename(text)
        if renamed != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(renamed)
    return 0


sys.exit(main())
