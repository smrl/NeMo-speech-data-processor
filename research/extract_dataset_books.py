#!/usr/bin/env python3
"""Phase 0: enumerate distinct dataset books from speaker_ids.json sidecars.

Each speaker_ids.json has the form:
    {"<hdf5_filename>": {"<hdf5_key>": "<speaker_id>", ...}}

The hdf5_key is audio_filepath with "/" replaced by "_":
    "92/3550/92_3550_blackbeauty_..._0.flac" -> "92_3550_92_3550_blackbeauty_..._0.flac"

So key.split("_")[0] = reader_id, key.split("_")[1] = book_id (== LibriVox project id).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def iter_key_speaker(path: Path):
    with path.open(encoding="utf-8") as f:
        outer = json.load(f)
    for _fname, inner in outer.items():
        for key, speaker in inner.items():
            yield key, speaker


def reader_book_from_key(key: str) -> tuple[str, str]:
    parts = key.split("_", 2)
    return parts[0], parts[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--speaker-ids",
        nargs="+",
        default=[
            "research/data/hifitts2_speech_train.hdf5.speaker_ids.json",
            "research/data/hifitts2_speech_test.hdf5.speaker_ids.json",
            "research/data/hifitts2_speech_val.hdf5.speaker_ids.json",
        ],
        type=Path,
    )
    parser.add_argument("--output", default="research/dataset_books.json", type=Path)
    args = parser.parse_args()
    args.speaker_ids = [Path(p) for p in args.speaker_ids]

    # book_id -> aggregate info
    book_clips: Counter[str] = Counter()
    book_readers: dict[str, set[str]] = defaultdict(set)
    book_speakers: dict[str, set[str]] = defaultdict(set)
    reader_book_clips: Counter[str] = Counter()
    total_clips = 0
    per_file_counts: dict[str, int] = {}

    for sid_path in args.speaker_ids:
        if not sid_path.exists():
            print(f"WARNING: missing {sid_path}")
            continue
        n = 0
        for key, speaker in iter_key_speaker(sid_path):
            reader, book = reader_book_from_key(key)
            book_clips[book] += 1
            book_readers[book].add(reader)
            book_speakers[book].add(str(speaker))
            reader_book_clips[f"{reader}_{book}"] += 1
            n += 1
        per_file_counts[sid_path.name] = n
        total_clips += n
        print(f"  {sid_path.name}: {n:,} clips")

    books = {}
    for book, clips in book_clips.items():
        books[book] = {
            "n_clips": clips,
            "readers": sorted(book_readers[book]),
            "n_readers_in_dataset": len(book_readers[book]),
            "speaker_ids": sorted(book_speakers[book]),
        }

    out = {
        "total_clips": total_clips,
        "n_distinct_books": len(books),
        "n_distinct_reader_book_units": len(reader_book_clips),
        "per_file_clip_counts": per_file_counts,
        "books": books,
        "reader_book_clips": dict(reader_book_clips),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(out, f)

    multi_reader_books = sum(1 for b in books.values() if b["n_readers_in_dataset"] > 1)
    print(
        json.dumps(
            {
                "total_clips": total_clips,
                "n_distinct_books": len(books),
                "n_distinct_reader_book_units": len(reader_book_clips),
                "books_with_multiple_dataset_readers": multi_reader_books,
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
