#!/usr/bin/env python3
"""Resolve LibriVox project metadata for flagged HiFiTTS-2 reader_book units."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


LIBRIVOX_API = "https://librivox.org/api/feed/audiobooks"
ARCHIVE_META = "https://archive.org/metadata/{identifier}"


def archive_id_from_url(url: str) -> str | None:
    m = re.search(r"archive\.org/download/([^/]+)/", url)
    return m.group(1) if m else None


def book_id_from_unit(unit: str) -> str:
    return unit.split("_", 1)[1]


def reader_id_from_unit(unit: str) -> str:
    return unit.split("_", 1)[0]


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


def fetch_librivox_project(project_id: str, cache_dir: Path, sleep_s: float) -> dict:
    cache_path = cache_dir / f"librivox_{project_id}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = f"{LIBRIVOX_API}?format=json&extended=1&id={project_id}"
    try:
        data = fetch_json(url)
    except urllib.error.HTTPError as exc:
        data = {"error": str(exc), "project_id": project_id}
    except Exception as exc:  # noqa: BLE001
        data = {"error": str(exc), "project_id": project_id}

    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    time.sleep(sleep_s)
    return data


def summarize_project(project_id: str, payload: dict, hifitts_reader: str) -> dict:
    books = payload.get("books") or []
    if not books:
        return {
            "librivox_project_id": project_id,
            "librivox_title": "",
            "url_iarchive": "",
            "archive_identifier": "",
            "project_type": "unknown",
            "n_sections": 0,
            "n_readers": 0,
            "readers_json": "[]",
            "sections_with_multi_readers": 0,
            "hifitts_reader_in_project": False,
            "hifitts_reader_section_count": 0,
            "other_readers_section_count": 0,
            "api_error": payload.get("error", ""),
        }

    book = books[0]
    sections = normalize_sections(book.get("sections"))
    reader_sections: Counter[str] = Counter()
    reader_names: dict[str, str] = {}
    sections_multi = 0

    for section in sections:
        readers = section.get("readers") or []
        if len(readers) > 1:
            sections_multi += 1
        for reader in readers:
            rid = str(reader.get("reader_id", ""))
            if not rid:
                continue
            reader_sections[rid] += 1
            reader_names[rid] = reader.get("display_name", "")

    n_readers = len(reader_sections)
    project_type = "solo" if n_readers <= 1 else "collaborative"
    hifitts_count = reader_sections.get(str(hifitts_reader), 0)
    other_count = sum(c for rid, c in reader_sections.items() if rid != str(hifitts_reader))

    archive_identifier = ""
    url_iarchive = book.get("url_iarchive") or ""
    m = re.search(r"/details/([^/?#]+)", url_iarchive)
    if m:
        archive_identifier = m.group(1)

    readers_list = [
        {"reader_id": rid, "display_name": reader_names.get(rid, ""), "section_count": cnt}
        for rid, cnt in reader_sections.most_common()
    ]

    return {
        "librivox_project_id": project_id,
        "librivox_title": book.get("title", ""),
        "url_iarchive": url_iarchive,
        "archive_identifier": archive_identifier,
        "project_type": project_type,
        "n_sections": len(sections),
        "n_readers": n_readers,
        "readers_json": json.dumps(readers_list, ensure_ascii=False),
        "sections_with_multi_readers": sections_multi,
        "hifitts_reader_in_project": hifitts_count > 0,
        "hifitts_reader_section_count": hifitts_count,
        "other_readers_section_count": other_count,
        "api_error": "",
    }


def load_flagged_chapters(path: Path) -> dict[str, list[dict]]:
    by_unit: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            chapter = json.loads(line)
            parts = chapter.get("chapter_filepath", "").split("/")
            if len(parts) >= 2:
                unit = f"{parts[0]}_{parts[1]}"
                by_unit[unit].append(chapter)
    return by_unit


def classify_hypothesis(row: dict, reader_book_counts: Counter[str]) -> str:
    speaker = row["speaker"]
    minority_ratio = 0.0
    total = int(row.get("book_total_clips") or 0)
    minority = int(row.get("est_minority_clips") or 0)
    if total > 0:
        minority_ratio = minority / total

    if row.get("api_error"):
        return "api_unresolved"

    project_type = row.get("project_type", "")
    n_readers = int(row.get("n_readers") or 0)
    other_sections = int(row.get("other_readers_section_count") or 0)
    hifitts_sections = int(row.get("hifitts_reader_section_count") or 0)

    if project_type == "collaborative" and n_readers > 1:
        if other_sections > 0 and hifitts_sections > 0:
            return "collab_multireader"
        if other_sections > 0 and hifitts_sections == 0:
            return "wrong_reader_directory"
        return "collab_multireader"

    if project_type == "solo":
        if minority_ratio <= 0.05 and minority <= 10:
            return "intro_outro_boilerplate"
        if reader_book_counts[speaker] >= 4 and float(row.get("sep") or 0) >= 0.84:
            return "reader_account_drift"
        if float(row.get("sep") or 0) >= 0.88 and minority_ratio >= 0.15:
            return "voice_variation_or_quality"
        return "false_positive_candidate"

    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flag-sheet", default="research/flag_sheet.csv", type=Path)
    parser.add_argument("--flagged-chapters", default="research/flagged_chapters.jsonl", type=Path)
    parser.add_argument("--cache-dir", default="research/librivox_cache", type=Path)
    parser.add_argument("--output", default="research/flag_sheet_enriched.csv", type=Path)
    parser.add_argument("--sleep", type=float, default=0.35, help="Delay between uncached API calls")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    chapters_by_unit = load_flagged_chapters(args.flagged_chapters)

    rows: list[dict] = []
    with args.flag_sheet.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    reader_book_counts = Counter(r["speaker"] for r in rows)
    project_cache: dict[str, dict] = {}

    enriched: list[dict] = []
    for row in rows:
        unit = row["book"].strip()
        speaker = row["speaker"].strip()
        project_id = book_id_from_unit(unit)
        archive_ids = sorted(
            {
                aid
                for ch in chapters_by_unit.get(unit, [])
                if (aid := archive_id_from_url(ch.get("url", "")))
            }
        )

        if project_id not in project_cache:
            payload = fetch_librivox_project(project_id, args.cache_dir, args.sleep)
            project_cache[project_id] = summarize_project(project_id, payload, speaker)
        summary = dict(project_cache[project_id])
        summary["hifitts_reader"] = speaker
        summary["reader_book"] = unit
        summary["archive_identifiers_in_unit"] = "|".join(archive_ids)
        summary["n_flagged_chapters"] = len(chapters_by_unit.get(unit, []))

        out = {**row, **summary}
        out["hypothesis"] = classify_hypothesis(out, reader_book_counts)
        enriched.append(out)

    fieldnames = list(enriched[0].keys()) if enriched else []
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched)

    hypothesis_counts = Counter(r["hypothesis"] for r in enriched)
    project_types = Counter(r["project_type"] for r in enriched)
    print(
        json.dumps(
            {
                "units": len(enriched),
                "unique_librivox_projects": len(project_cache),
                "project_type_counts": dict(project_types),
                "hypothesis_counts": dict(hypothesis_counts),
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
