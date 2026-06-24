#!/usr/bin/env python3
"""Phase 2a: stream chapters_44khz.json and keep chapters for collaborative books.

Collaborative book set is taken from librivox_census.csv (project_type == collaborative).
Filters by book_id (2nd path component of chapter_filepath), across ALL readers, so it
is a superset of research/flagged_chapters.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def load_collab_books(census_csv: Path) -> set[str]:
    books = set()
    with census_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["project_type"] == "collaborative":
                books.add(row["book_id"])
    return books


def stream(gcs_uri: str, account: str):
    cmd = ["gcloud", "storage", "cat", gcs_uri, "--account", account]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    try:
        for line in proc.stdout:
            line = line.strip()
            if line:
                yield json.loads(line)
    finally:
        err = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"gcloud cat failed rc={rc}: {err.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", default="research/librivox_census.csv", type=Path)
    ap.add_argument("--gcs-uri", default="gs://hifitts-2-dataset/chapters_44khz.json")
    ap.add_argument("--account", default="jason@hear360.io")
    ap.add_argument("--output", default="research/collab_chapters.jsonl", type=Path)
    args = ap.parse_args()

    collab = load_collab_books(args.census)
    print(f"collaborative books: {len(collab)}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = scanned = 0
    with args.output.open("w", encoding="utf-8") as out:
        for ch in stream(args.gcs_uri, args.account):
            scanned += 1
            parts = ch.get("chapter_filepath", "").split("/")
            book = parts[1] if len(parts) >= 2 else None
            if book in collab:
                out.write(json.dumps(ch, ensure_ascii=False) + "\n")
                kept += 1
            if scanned % 50000 == 0:
                print(f"  scanned={scanned:,} kept={kept:,}", file=sys.stderr, flush=True)
    print(json.dumps({"scanned": scanned, "kept": kept, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
