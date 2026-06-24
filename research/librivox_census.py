#!/usr/bin/env python3
"""Phase 1: full LibriVox census of every distinct dataset book.

For each book_id (== LibriVox project id) present in dataset_books.json, fetch and
cache LibriVox project metadata, classify solo/collaborative, and record reader and
section structure. Produces a complete, embedding-independent inventory and a
recall-gap report versus the embedding-similarity flag set (flag_sheet.csv).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LIBRIVOX_API = "https://librivox.org/api/feed/audiobooks"


def fetch_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "hifitts2-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def normalize_sections(sections) -> list[dict]:
    if isinstance(sections, list):
        return sections
    if isinstance(sections, dict):
        return list(sections.values())
    return []


def cache_path_for(book_id: str, cache_dir: Path) -> Path:
    return cache_dir / f"librivox_{book_id}.json"


def is_cached(book_id: str, cache_dir: Path) -> bool:
    p = cache_path_for(book_id, cache_dir)
    if not p.exists():
        return False
    try:
        json.loads(p.read_text(encoding="utf-8"))
        return True
    except json.JSONDecodeError:
        return False


def fetch_one(book_id: str, cache_dir: Path) -> None:
    """Fetch a single book into cache (no-op if already cached)."""
    if is_cached(book_id, cache_dir):
        return
    url = f"{LIBRIVOX_API}?format=json&extended=1&id={book_id}"
    try:
        data = fetch_json(url)
    except urllib.error.HTTPError as exc:
        data = {"error": f"HTTPError {exc.code}", "book_id": book_id}
    except Exception as exc:  # noqa: BLE001
        data = {"error": str(exc), "book_id": book_id}
    cache_path_for(book_id, cache_dir).write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )


def prefetch(book_ids, cache_dir: Path, workers: int, progress_every: int) -> None:
    todo = [b for b in book_ids if not is_cached(b, cache_dir)]
    print(f"prefetch: {len(todo)} uncached of {len(book_ids)} (workers={workers})",
          file=sys.stderr, flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, b, cache_dir): b for b in todo}
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % progress_every == 0:
                print(f"  prefetched {done}/{len(todo)}", file=sys.stderr, flush=True)


def load_cached(book_id: str, cache_dir: Path) -> dict:
    p = cache_path_for(book_id, cache_dir)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"error": "corrupt_cache", "book_id": book_id}
    return {"error": "not_fetched", "book_id": book_id}


def summarize(book_id: str, payload: dict) -> dict:
    books = payload.get("books") or []
    if not books:
        return {
            "book_id": book_id,
            "librivox_title": "",
            "project_type": "unresolved",
            "n_readers": 0,
            "n_sections": 0,
            "sections_with_multi_readers": 0,
            "reader_ids": "",
            "api_error": payload.get("error", "no_books"),
        }
    book = books[0]
    sections = normalize_sections(book.get("sections"))
    readers: set[str] = set()
    multi = 0
    for s in sections:
        rs = s.get("readers") or []
        if len(rs) > 1:
            multi += 1
        for r in rs:
            rid = str(r.get("reader_id", ""))
            if rid:
                readers.add(rid)
    n_readers = len(readers)
    return {
        "book_id": book_id,
        "librivox_title": book.get("title", ""),
        "project_type": "solo" if n_readers <= 1 else "collaborative",
        "n_readers": n_readers,
        "n_sections": len(sections),
        "sections_with_multi_readers": multi,
        "reader_ids": "|".join(sorted(readers)),
        "api_error": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-books", default="research/dataset_books.json", type=Path)
    parser.add_argument("--flag-sheet", default="research/flag_sheet.csv", type=Path)
    parser.add_argument("--cache-dir", default="research/librivox_cache", type=Path)
    parser.add_argument("--census-out", default="research/librivox_census.csv", type=Path)
    parser.add_argument("--recall-out", default="research/recall_gap_report.json", type=Path)
    parser.add_argument("--sleep", type=float, default=0.25)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ds = json.loads(args.dataset_books.read_text(encoding="utf-8"))
    books = ds["books"]  # book_id -> {n_clips, readers, ...}

    flagged_units = set()
    flagged_books = set()
    with args.flag_sheet.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            unit = row["book"].strip()
            flagged_units.add(unit)
            flagged_books.add(unit.split("_", 1)[1])

    book_ids = sorted(books.keys(), key=lambda b: int(b) if b.isdigit() else 0)
    total = len(book_ids)

    prefetch(book_ids, args.cache_dir, args.workers, args.progress_every)

    rows = []
    for i, book_id in enumerate(book_ids, 1):
        payload = load_cached(book_id, args.cache_dir)
        s = summarize(book_id, payload)
        s["n_clips_in_dataset"] = books[book_id]["n_clips"]
        s["n_readers_in_dataset"] = books[book_id]["n_readers_in_dataset"]
        s["in_embedding_flagset"] = book_id in flagged_books
        rows.append(s)
        if i % args.progress_every == 0:
            print(f"  census {i}/{total} (last book {book_id})", file=sys.stderr, flush=True)

    fieldnames = [
        "book_id", "librivox_title", "project_type", "n_readers", "n_sections",
        "sections_with_multi_readers", "n_clips_in_dataset", "n_readers_in_dataset",
        "in_embedding_flagset", "reader_ids", "api_error",
    ]
    with args.census_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Recall gap: collaborative books NOT in the embedding flag set
    collab = [r for r in rows if r["project_type"] == "collaborative"]
    collab_missed = [r for r in collab if not r["in_embedding_flagset"]]
    solo = [r for r in rows if r["project_type"] == "solo"]
    unresolved = [r for r in rows if r["project_type"] == "unresolved"]

    missed_clips = sum(r["n_clips_in_dataset"] for r in collab_missed)
    total_clips = sum(r["n_clips_in_dataset"] for r in rows)

    recall = {
        "total_books": total,
        "solo_books": len(solo),
        "collaborative_books": len(collab),
        "unresolved_books": len(unresolved),
        "collab_books_in_embedding_flagset": len(collab) - len(collab_missed),
        "collab_books_missed_by_embeddings": len(collab_missed),
        "collab_clips_missed_by_embeddings": missed_clips,
        "total_clips": total_clips,
        "pct_collab_clips_missed": round(100.0 * missed_clips / total_clips, 3) if total_clips else 0,
        "missed_books_sample": [
            {"book_id": r["book_id"], "title": r["librivox_title"][:50],
             "n_readers": r["n_readers"], "n_clips": r["n_clips_in_dataset"]}
            for r in sorted(collab_missed, key=lambda x: x["n_clips_in_dataset"], reverse=True)[:30]
        ],
    }
    args.recall_out.write_text(json.dumps(recall, indent=2), encoding="utf-8")
    print(json.dumps(recall, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
