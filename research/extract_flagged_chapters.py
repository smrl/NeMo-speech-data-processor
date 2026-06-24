#!/usr/bin/env python3
"""Stream chapters_44khz.json from GCS and extract rows for flagged reader_book units."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def load_flagged_units(flag_sheet: Path) -> set[str]:
    units: set[str] = set()
    with flag_sheet.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            book = row["book"].strip()
            if book:
                units.add(book)
    return units


def reader_book_from_chapter(chapter: dict) -> str | None:
    chapter_fp = chapter.get("chapter_filepath", "")
    parts = chapter_fp.split("/")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return None


def stream_chapters(gcs_uri: str, account: str):
    cmd = ["gcloud", "storage", "cat", gcs_uri, "--account", account]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
    finally:
        stderr = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"gcloud storage cat failed (rc={rc}): {stderr.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flag-sheet",
        default="research/flag_sheet.csv",
        type=Path,
    )
    parser.add_argument(
        "--gcs-uri",
        default="gs://hifitts-2-dataset/chapters_44khz.json",
    )
    parser.add_argument(
        "--account",
        default="jason@hear360.io",
    )
    parser.add_argument(
        "--output",
        default="research/flagged_chapters.jsonl",
        type=Path,
    )
    args = parser.parse_args()

    flagged = load_flagged_units(args.flag_sheet)
    print(f"Loaded {len(flagged)} flagged reader_book units from {args.flag_sheet}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    scanned = 0
    with args.output.open("w", encoding="utf-8") as out:
        for chapter in stream_chapters(args.gcs_uri, args.account):
            scanned += 1
            unit = reader_book_from_chapter(chapter)
            if unit in flagged:
                out.write(json.dumps(chapter, ensure_ascii=False) + "\n")
                kept += 1
            if scanned % 50000 == 0:
                print(f"  scanned={scanned:,} kept={kept:,}", file=sys.stderr)

    print(
        json.dumps(
            {
                "scanned_chapters": scanned,
                "kept_chapters": kept,
                "flagged_units": len(flagged),
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
