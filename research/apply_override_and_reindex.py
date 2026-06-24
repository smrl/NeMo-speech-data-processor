#!/usr/bin/env python3
"""Apply speaker-id override, drop excluded keys, and regenerate aligned speaker_index.

Excluded keys (cast sections) are removed from speaker_ids output and omitted from
speaker_to_indices. index_to_speaker keeps one entry per HDF5 row (null for excluded)
so embedding row indices stay aligned with the unchanged embeddings matrix.

Can run locally without HDF5 (uses sorted keys from speaker_ids).
"""

from __future__ import annotations

import argparse
import json
from array import array
from collections import Counter
from pathlib import Path

try:
    import h5py
except ImportError:
    h5py = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker-ids", required=True, type=Path)
    ap.add_argument("--override", required=True, type=Path)
    ap.add_argument("--excluded-keys", type=Path, default=None,
                    help="JSON list of HDF5 keys to exclude from the sidecar.")
    ap.add_argument("--hdf5", type=Path, default=None)
    ap.add_argument("--hdf5-group", default="speech")
    ap.add_argument("--out-speaker-ids", required=True, type=Path)
    ap.add_argument("--out-speaker-index", required=True, type=Path)
    ap.add_argument("--qc-out", default="research/remap_qc.json", type=Path)
    args = ap.parse_args()

    outer = json.loads(args.speaker_ids.read_text(encoding="utf-8"))
    hdf5_filename = next(iter(outer.keys()))
    key_to_speaker = outer[hdf5_filename]
    override = json.loads(args.override.read_text(encoding="utf-8"))
    excluded: set[str] = set()
    if args.excluded_keys and args.excluded_keys.exists():
        excluded = set(json.loads(args.excluded_keys.read_text(encoding="utf-8")))

    before_speaker = dict(key_to_speaker)
    moved = 0
    for key, new_spk in override.items():
        if key in key_to_speaker and key not in excluded:
            if key_to_speaker[key] != new_spk:
                moved += 1
            key_to_speaker[key] = new_spk

    # Drop excluded keys from speaker_ids sidecar
    for key in excluded:
        key_to_speaker.pop(key, None)

    args.out_speaker_ids.parent.mkdir(parents=True, exist_ok=True)
    with args.out_speaker_ids.open("w", encoding="utf-8") as f:
        json.dump({hdf5_filename: key_to_speaker}, f)

    if args.hdf5 is not None:
        if h5py is None:
            raise SystemExit("h5py required to read HDF5 key order; run on the VM.")
        with h5py.File(args.hdf5, "r") as hf:
            ordered_keys = list(hf[args.hdf5_group].keys())
    else:
        # All keys in embedding order = sorted union of kept + excluded
        ordered_keys = sorted(set(key_to_speaker) | excluded)

    speaker_to_indices: dict[str, array] = {}
    index_to_speaker: list[str | None] = []
    excluded_in_index = 0
    for i, key in enumerate(ordered_keys):
        if key in excluded:
            index_to_speaker.append(None)
            excluded_in_index += 1
            continue
        spk = key_to_speaker.get(key)
        index_to_speaker.append(spk)
        if spk is not None:
            speaker_to_indices.setdefault(spk, array("I")).append(i)

    with args.out_speaker_index.open("w", encoding="utf-8") as f:
        f.write("{\"speaker_to_indices\":{")
        first = True
        for spk, idxs in speaker_to_indices.items():
            if not first:
                f.write(",")
            first = False
            f.write(json.dumps(spk))
            f.write(":[")
            f.write(",".join(str(int(i)) for i in idxs))
            f.write("]")
        f.write("},\"index_to_speaker\":[")
        f.write(",".join("null" if s is None else json.dumps(s) for s in index_to_speaker))
        f.write("],")
        f.write(f"\"total_samples\":{len(index_to_speaker)}}}")

    after_groups = Counter(key_to_speaker.values())
    qc = {
        "total_hdf5_keys": len(ordered_keys),
        "keys_in_speaker_ids": len(key_to_speaker),
        "keys_excluded": len(excluded),
        "keys_excluded_in_index": excluded_in_index,
        "keys_relabeled": moved,
        "speakers_before": len(set(before_speaker.values())),
        "speakers_after": len(after_groups),
        "total_samples_index": len(index_to_speaker),
        "index_aligns_to_hdf5": len(index_to_speaker) == len(ordered_keys),
    }
    Path(args.qc_out).write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
