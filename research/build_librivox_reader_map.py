#!/usr/bin/env python3
"""Phase 2b: build the per-utterance LibriVox section-reader map (PRIMARY relabel basis).

For each utterance in collaborative books:
  - HDF5 key = audio_filepath.replace("/", "_")
  - chapter url -> archive.org identifier + section mp3 stem
  - match section stem to LibriVox section file_name in librivox_cache -> readers[]

Single-reader section  -> key assignable to that reader_id (metadata-sufficient).
Multi-reader section    -> record all reader_ids, mark needs_embedding=True
                           (metadata cannot say which utterance is which voice).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


def norm_stem(url: str) -> str:
    """Normalize an archive.org url/listen_url to a comparable section stem.

    Chapter url:  .../exercisesinknitting_11_mee.mp3            -> exercisesinknitting_11_mee
    LibriVox listen_url: .../exercisesinknitting_11_mee_64kb.mp3 -> exercisesinknitting_11_mee
    """
    bn = os.path.basename(url or "")
    bn = re.sub(r"\.(mp3|ogg|m4b|flac)$", "", bn, flags=re.IGNORECASE)
    bn = re.sub(r"_\d+kb$", "", bn)
    return bn


def archive_id_and_stem(url: str):
    m = re.search(r"archive\.org/download/([^/]+)/([^/?#]+)", url)
    ident = m.group(1) if m else None
    return ident, norm_stem(url)


def normalize_sections(sections):
    if isinstance(sections, list):
        return sections
    if isinstance(sections, dict):
        return list(sections.values())
    return []


def load_book_sections(book_id: str, cache_dir: Path):
    """Return {section_stem: [reader_ids]} and {section_stem: [display_names]} for a book."""
    p = cache_dir / f"librivox_{book_id}.json"
    if not p.exists():
        return {}, {}
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}, {}
    books = payload.get("books") or []
    if not books:
        return {}, {}
    stem_readers, stem_names = {}, {}
    for s in normalize_sections(books[0].get("sections")):
        stem = norm_stem(s.get("listen_url", ""))
        if not stem:
            continue
        rs = s.get("readers") or []
        stem_readers[stem] = [str(r.get("reader_id", "")) for r in rs if r.get("reader_id")]
        stem_names[stem] = [r.get("display_name", "") for r in rs]
    return stem_readers, stem_names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collab-chapters", default="research/collab_chapters.jsonl", type=Path)
    ap.add_argument("--cache-dir", default="research/librivox_cache", type=Path)
    ap.add_argument("--output", default="research/librivox_reader_map.json", type=Path)
    ap.add_argument("--coverage-out", default="research/reader_map_coverage.json", type=Path)
    args = ap.parse_args()

    section_cache: dict[str, tuple] = {}
    reader_map: dict[str, dict] = {}
    stats = {
        "keys_total": 0,
        "keys_single_reader": 0,
        "keys_multi_reader": 0,
        "keys_section_unmatched": 0,
        "keys_book_uncached": 0,
        "chapters": 0,
    }

    with args.collab_chapters.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ch = json.loads(line)
            stats["chapters"] += 1
            parts = ch.get("chapter_filepath", "").split("/")
            if len(parts) < 2:
                continue
            book_id = parts[1]
            ident, stem = archive_id_and_stem(ch.get("url", ""))

            if book_id not in section_cache:
                section_cache[book_id] = load_book_sections(book_id, args.cache_dir)
            stem_readers, stem_names = section_cache[book_id]

            readers = stem_readers.get(stem) if stem else None
            names = stem_names.get(stem) if stem else None

            for utt in ch.get("utterances", []) or []:
                key = utt["audio_filepath"].replace("/", "_")
                stats["keys_total"] += 1
                entry = {
                    "project_id": book_id,
                    "archive_identifier": ident,
                    "section_stem": stem,
                }
                if not stem_readers:
                    entry["status"] = "book_uncached"
                    stats["keys_book_uncached"] += 1
                elif readers is None:
                    entry["status"] = "section_unmatched"
                    stats["keys_section_unmatched"] += 1
                elif len(readers) == 1:
                    entry["status"] = "single_reader"
                    entry["librivox_reader_id"] = readers[0]
                    entry["display_name"] = names[0] if names else ""
                    entry["needs_embedding"] = False
                    stats["keys_single_reader"] += 1
                else:
                    entry["status"] = "multi_reader"
                    entry["librivox_reader_ids"] = readers
                    entry["display_names"] = names
                    entry["needs_embedding"] = True
                    stats["keys_multi_reader"] += 1
                reader_map[key] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(reader_map, f)

    t = stats["keys_total"] or 1
    coverage = {
        **stats,
        "pct_single_reader": round(100 * stats["keys_single_reader"] / t, 2),
        "pct_multi_reader": round(100 * stats["keys_multi_reader"] / t, 2),
        "pct_unmatched": round(100 * stats["keys_section_unmatched"] / t, 2),
        "output": str(args.output),
    }
    Path(args.coverage_out).write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    print(json.dumps(coverage, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
