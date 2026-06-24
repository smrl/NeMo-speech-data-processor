#!/usr/bin/env python3
"""Run metadata-only remediation for train, test, and val splits."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SPLITS = [
    ("train", "research/data/hifitts2_speech_train.hdf5.speaker_ids.json"),
    ("test", "research/data/hifitts2_speech_test.hdf5.speaker_ids.json"),
    ("val", "research/data/hifitts2_speech_val.hdf5.speaker_ids.json"),
]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    summaries = []

    for split, sid_path in SPLITS:
        sid = root / sid_path
        if not sid.exists():
            print(f"SKIP {split}: missing {sid}", file=sys.stderr)
            continue

        print(f"\n=== {split} ===", file=sys.stderr)
        for script, extra in [
            ("research/reconcile_and_build_override.py", ["--split", split, "--speaker-ids", sid_path]),
            ("research/apply_override_and_reindex.py", [
                "--speaker-ids", sid_path,
                "--override", f"research/speaker_id_override.{split}.json",
                "--excluded-keys", f"research/excluded_keys.{split}.json",
                "--out-speaker-ids", f"research/data/hifitts2_speech_{split}.hdf5.speaker_ids.cleaned.json",
                "--out-speaker-index", f"research/data/hifitts2_speech_{split}.hdf5.speaker_index.cleaned.json",
                "--qc-out", f"research/remap_qc.{split}.json",
            ]),
        ]:
            rc = subprocess.call(["python3", str(root / script), *extra], cwd=root)
            if rc != 0:
                return rc

        qc = json.loads((root / f"research/remap_qc.{split}.json").read_text())
        summaries.append({"split": split, **qc})

    out = root / "research/remediation_summary.json"
    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
