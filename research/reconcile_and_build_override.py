#!/usr/bin/env python3
"""Phase 4: reconcile LibriVox metadata + optional embedding clusters.

Outputs per split:
  - speaker_id_override.{split}.json  — relabels only (misattributions; embed splits if enabled)
  - excluded_clips.{split}.jsonl      — cast-section clips removed from training (for evaluation)
  - excluded_keys.{split}.json          — flat key list for apply script
  - remap_reconciliation.{split}.csv    — full audit

Cast multi-reader sections without embedding assignment are EXCLUDED (not quarantined with
a synthetic speaker id). They are written to excluded_clips for listening/evaluation but
must not appear in speaker_index speaker_to_indices.

Solo-book / single-reader embedding splits are OFF by default (hold for listening verification).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_current_speaker_ids(path: Path) -> dict[str, str]:
    outer = json.loads(Path(path).read_text(encoding="utf-8"))
    return next(iter(outer.values()))


def reader_book(key: str) -> str:
    p = key.split("_", 2)
    return f"{p[0]}_{p[1]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader-map", default="research/librivox_reader_map.json", type=Path)
    ap.add_argument("--speaker-ids", required=True, type=Path)
    ap.add_argument("--clusters", type=Path, default=None)
    ap.add_argument("--split", default="train", help="Label for output filenames (train/test/val)")
    ap.add_argument("--override-out", type=Path, default=None)
    ap.add_argument("--excluded-out", type=Path, default=None)
    ap.add_argument("--excluded-keys-out", type=Path, default=None)
    ap.add_argument("--csv-out", type=Path, default=None)
    ap.add_argument(
        "--allow-embed-solo-split",
        action="store_true",
        help="Apply embedding splits on solo/single-reader units (default: hold for listening).",
    )
    args = ap.parse_args()

    split = args.split
    args.override_out = args.override_out or Path(f"research/speaker_id_override.{split}.json")
    args.excluded_out = args.excluded_out or Path(f"research/excluded_clips.{split}.jsonl")
    args.excluded_keys_out = args.excluded_keys_out or Path(f"research/excluded_keys.{split}.json")
    args.csv_out = args.csv_out or Path(f"research/remap_reconciliation.{split}.csv")

    current = load_current_speaker_ids(args.speaker_ids)
    reader_map = json.loads(args.reader_map.read_text(encoding="utf-8"))
    clusters = {}
    if args.clusters and args.clusters.exists():
        clusters = json.loads(args.clusters.read_text(encoding="utf-8"))

    key_cluster: dict[str, int] = {}
    split_units: set[str] = set()
    for rb, info in clusters.items():
        split_units.add(rb)
        for k, c in info.get("labels", {}).items():
            key_cluster[k] = c

    override: dict[str, str] = {}
    excluded: list[dict] = []
    rows = []
    counts: dict[str, int] = {}

    for key, orig in current.items():
        rb = reader_book(key)
        info = reader_map.get(key)
        new = orig
        source = "unchanged"

        if info and info.get("status") == "single_reader":
            new = str(info["librivox_reader_id"])
            source = "librivox_single_fix" if new != orig else "librivox_single_confirm"
        elif info and info.get("status") == "multi_reader":
            if key in key_cluster:
                new = f"mix_{rb}_c{key_cluster[key]}"
                source = "librivox_multi_embed"
            else:
                source = "cast_exclude"
                excluded.append({
                    "hdf5_key": key,
                    "orig_speaker": orig,
                    "reader_book": rb,
                    "project_id": info.get("project_id"),
                    "section_stem": info.get("section_stem"),
                    "librivox_reader_ids": info.get("librivox_reader_ids"),
                    "display_names": info.get("display_names"),
                    "reason": "cast_multi_reader_section",
                })
        elif info and info.get("status") in ("section_unmatched", "book_uncached"):
            source = "needs_review"
        elif args.allow_embed_solo_split and rb in split_units and key in key_cluster and key_cluster[key] != 0:
            new = f"{orig}__c{key_cluster[key]}"
            source = "embed_solo_split"

        counts[source] = counts.get(source, 0) + 1
        if source == "cast_exclude":
            pass  # not in override; omitted from sidecar via excluded_keys
        elif new != orig:
            override[key] = new
        rows.append((key, orig, new if source != "cast_exclude" else "", source, rb))

    args.override_out.parent.mkdir(parents=True, exist_ok=True)
    with args.override_out.open("w", encoding="utf-8") as f:
        json.dump(override, f)

    excluded_keys = [e["hdf5_key"] for e in excluded]
    with args.excluded_out.open("w", encoding="utf-8") as f:
        for rec in excluded:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    args.excluded_keys_out.write_text(json.dumps(excluded_keys, indent=0), encoding="utf-8")

    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hdf5_key", "orig_speaker", "new_speaker", "decision_source", "reader_book"])
        w.writerows(rows)

    summary = {
        "split": split,
        "keys_total": len(current),
        "keys_overridden": len(override),
        "keys_excluded": len(excluded_keys),
        "decision_counts": counts,
        "had_embeddings": bool(clusters),
        "allow_embed_solo_split": args.allow_embed_solo_split,
        "override_out": str(args.override_out),
        "excluded_out": str(args.excluded_out),
        "excluded_keys_out": str(args.excluded_keys_out),
        "csv_out": str(args.csv_out),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
