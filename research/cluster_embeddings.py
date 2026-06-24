#!/usr/bin/env python3
"""Phase 3 (RUN ON VM where embeddings live): per-book voice clustering.

Implements the handoff's validated method as a validation/refinement layer:
 - Embedding rows are in ALPHABETICAL key order (= list(f['speech'].keys())),
   NOT manifest order. speaker_index.json indices align to these rows.
 - Per-speaker key<->row pairing: zip(sorted(speaker_to_indices[S]), sorted(keys_of_S)).
 - Per book (reader_book): divisive 2-means on unit-norm ECAPA; split iff
   n>=6 AND centroid_sep (1-cos) >= 0.55 AND minority>=3; recurse for k>2.

Inputs (on the VM):
  --embeddings   hifitts2_speech_train.hdf5.embeddings.hdf5
  --emb-group    embeddings/wespeaker-voxceleb-ecapa-tdnn512/data
  --speaker-index hifitts2_speech_train.hdf5.speaker_index.json
  --speaker-ids   hifitts2_speech_train.hdf5.speaker_ids.json   (for sorted key list)

Output:
  research/embedding_clusters.json : { "<reader_book>": {n,k,sep,labels:{key:cluster}} }

NOTE: This script is authored to run on the dataloader VM; the embedding matrix
(~5.9 GB) is not present on the analysis box.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover - VM has h5py
    h5py = None


def load_speaker_index(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_sorted_keys(speaker_ids_path: Path) -> list[str]:
    """Return HDF5 keys in alphabetical order (matches embedding row order)."""
    outer = json.loads(Path(speaker_ids_path).read_text(encoding="utf-8"))
    inner = next(iter(outer.values()))
    return sorted(inner.keys())


def reader_book(key: str) -> str:
    p = key.split("_", 2)
    return f"{p[0]}_{p[1]}"


def unit_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def two_means(x: np.ndarray, seed: int = 0):
    """Return (labels, centroid_sep) for a 2-means split on unit vectors."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=2, n_init=10, random_state=seed)
    labels = km.fit_predict(x)
    c = km.cluster_centers_
    c = unit_norm(c)
    sep = float(1.0 - np.dot(c[0], c[1]))
    return labels, sep


def divisive(keys, x, min_n=6, min_minority=3, sep_thr=0.55, depth=0, max_depth=4):
    """Recursively split; return dict key->cluster_id (ints, book-local)."""
    n = len(keys)
    if n < min_n or depth >= max_depth:
        return {k: 0 for k in keys}
    labels, sep = two_means(x)
    sizes = np.bincount(labels, minlength=2)
    minority = int(sizes.min())
    if sep < sep_thr or minority < min_minority:
        return {k: 0 for k in keys}
    # accept split; recurse each side
    out = {}
    next_id = 0
    for side in (0, 1):
        idx = np.where(labels == side)[0]
        sub_keys = [keys[i] for i in idx]
        sub = divisive(sub_keys, x[idx], min_n, min_minority, sep_thr, depth + 1, max_depth)
        # offset sub-cluster ids into a flat namespace
        local_ids = sorted(set(sub.values()))
        remap = {lid: next_id + j for j, lid in enumerate(local_ids)}
        for k in sub_keys:
            out[k] = remap[sub[k]]
        next_id += len(local_ids)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True, type=Path)
    ap.add_argument("--emb-group", default="embeddings/wespeaker-voxceleb-ecapa-tdnn512/data")
    ap.add_argument("--speaker-index", required=True, type=Path)
    ap.add_argument("--speaker-ids", required=True, type=Path)
    ap.add_argument("--books", type=Path, default=None,
                    help="Optional JSON list of reader_book units to restrict to.")
    ap.add_argument("--output", default="research/embedding_clusters.json", type=Path)
    ap.add_argument("--sep-thr", type=float, default=0.55)
    ap.add_argument("--min-n", type=int, default=6)
    ap.add_argument("--min-minority", type=int, default=3)
    ap.add_argument("--self-check", action="store_true",
                    help="Verify sorted-key<->index alignment and exit-status only.")
    args = ap.parse_args()

    if h5py is None:
        print("ERROR: h5py not available on this machine; run on the VM.", file=sys.stderr)
        return 2

    sidx = load_speaker_index(args.speaker_index)
    speaker_to_indices = sidx["speaker_to_indices"]
    index_to_speaker = sidx.get("index_to_speaker")
    sorted_keys = load_sorted_keys(args.speaker_ids)
    n_rows = len(sorted_keys)
    print(f"sorted keys: {n_rows:,}", file=sys.stderr)

    # Build row -> key via the handoff rule: per speaker, sorted indices <-> sorted keys.
    keys_by_speaker: dict[str, list[str]] = defaultdict(list)
    for k in sorted_keys:
        keys_by_speaker[k.split("_", 1)[0]].append(k)

    row_to_key: dict[int, str] = {}
    mism = 0
    checked = 0
    for spk, idxs in speaker_to_indices.items():
        sk = sorted(keys_by_speaker.get(spk, []))
        si = sorted(int(i) for i in idxs)
        if len(sk) != len(si):
            mism += 1
            continue
        for row, key in zip(si, sk):
            row_to_key[row] = key

    if args.self_check:
        # Verify a sample: index_to_speaker[row] should equal key prefix.
        if index_to_speaker:
            ok = tot = 0
            step = max(1, n_rows // 50000)
            for row in range(0, n_rows, step):
                key = row_to_key.get(row)
                if key is None:
                    continue
                tot += 1
                if str(index_to_speaker[row]) == key.split("_", 1)[0]:
                    ok += 1
            frac = ok / tot if tot else 0.0
            print(json.dumps({"alignment_match_frac": round(frac, 4),
                              "speakers_size_mismatch": mism,
                              "checked": tot}, indent=2))
            return 0 if frac > 0.99 else 1
        print("no index_to_speaker for self-check", file=sys.stderr)
        return 1

    restrict = None
    if args.books:
        restrict = set(json.loads(args.books.read_text(encoding="utf-8")))

    # Group rows by reader_book
    rows_by_book: dict[str, list[int]] = defaultdict(list)
    for row, key in row_to_key.items():
        rb = reader_book(key)
        if restrict is None or rb in restrict:
            rows_by_book[rb].append(row)

    print(f"books to cluster: {len(rows_by_book):,}", file=sys.stderr)

    results = {}
    with h5py.File(args.embeddings, "r") as f:
        dset = f[args.emb_group]
        for bi, (rb, rows) in enumerate(rows_by_book.items(), 1):
            if len(rows) < args.min_n:
                continue
            rows_sorted = sorted(rows)
            x = np.asarray(dset[rows_sorted], dtype=np.float32)
            x = unit_norm(x)
            keys = [row_to_key[r] for r in rows_sorted]
            labels0, sep = two_means(x)
            sizes = np.bincount(labels0, minlength=2)
            if sep < args.sep_thr or int(sizes.min()) < args.min_minority:
                continue  # single voice
            labels = divisive(keys, x, args.min_n, args.min_minority, args.sep_thr)
            k = len(set(labels.values()))
            if k <= 1:
                continue
            results[rb] = {
                "n": len(keys),
                "k": k,
                "top_sep": round(sep, 4),
                "labels": labels,
            }
            if bi % 200 == 0:
                print(f"  clustered {bi}/{len(rows_by_book)}", file=sys.stderr, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(results, f)
    print(json.dumps({"books_split": len(results), "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
