#!/usr/bin/env python3
"""Compare embedding clusters to metadata-based exclusion (analysis only)."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def reader_book(key: str) -> str:
    p = key.split("_", 2)
    return f"{p[0]}_{p[1]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--clusters", required=True, type=Path)
    ap.add_argument("--excluded-clips", type=Path, default=None)
    ap.add_argument("--embedding-only", type=Path, default=None)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    clusters = json.loads(args.clusters.read_text(encoding="utf-8")) if args.clusters.exists() else {}

    excluded_units: set[str] = set()
    if args.excluded_clips and args.excluded_clips.exists():
        with args.excluded_clips.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    excluded_units.add(rec["reader_book"])

    embed_only_units: set[str] = set()
    if args.embedding_only and args.embedding_only.exists():
        data = json.loads(args.embedding_only.read_text(encoding="utf-8"))
        for e in data.get("embedding_only_suspects", []):
            embed_only_units.add(e["unit"])

    cluster_units = set(clusters.keys())
    cast_cluster = cluster_units & excluded_units
    cast_cluster_only = cast_cluster
    cast_excl_only = excluded_units - cluster_units
    cluster_only = cluster_units - excluded_units

    embed_only_cluster = cluster_units & embed_only_units

    # per-unit cluster counts where both apply
    unit_k = {rb: info.get("k", 0) for rb, info in clusters.items()}

    out = {
        "split": args.split,
        "n_cluster_units": len(cluster_units),
        "n_metadata_excluded_units": len(excluded_units),
        "n_overlap_cast": len(cast_cluster),
        "n_cast_excluded_not_clustered": len(cast_excl_only),
        "n_clustered_not_in_exclusion": len(cluster_only),
        "n_embedding_only_suspects": len(embed_only_units),
        "n_embedding_only_also_clustered": len(embed_only_cluster),
        "embedding_only_clustered_sample": sorted(
            [{"unit": u, "k": unit_k.get(u), "sep": clusters[u].get("top_sep")}
             for u in embed_only_cluster],
            key=lambda x: -(x.get("sep") or 0),
        )[:25],
        "cast_excluded_not_clustered_sample": sorted(cast_excl_only)[:25],
        "cluster_only_sample": sorted(cluster_only)[:25],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
