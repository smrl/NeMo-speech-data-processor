#!/usr/bin/env python3
"""
Rebuild DeepFilterNet-style speaker sidecars from a manifest and HDF5 file.

Use this when the .speaker_ids.json or .speaker_index.json produced by
ExportPersonalizationArtifacts is corrupted (e.g. truncated or invalid JSON),
so that you can regenerate them from the source manifest without re-exporting
the HDF5.

Outputs (written next to the HDF5):
  - <hdf5_path>.speaker_ids.json
  - <hdf5_path>.speaker_index.json

Example (after running the HiFiTTS-2 DeepFilterNet export pipeline):

  # Rebuild sidecars for the val split (use same base_audio_dir as in the export config)
  python scripts/rebuild_personalization_sidecars.py \\
    --manifest ${hdf5_output_dir}/manifest_val.json \\
    --hdf5 ${hdf5_output_dir}/hifitts2_speech_val.hdf5 \\
    --base-audio-dir /path/to/audio_48khz

  # Or using the combined split manifest and --split
  python scripts/rebuild_personalization_sidecars.py \\
    --manifest ${workspace_dir}/manifest_split_personalization.json \\
    --hdf5 ${hdf5_output_dir}/hifitts2_speech_val.hdf5 \\
    --base-audio-dir /path/to/audio_48khz \\
    --split val
"""

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_SCRIPT = REPO_ROOT / "REFERENCE" / "rebuild_personalization_sidecars.py"


def main():
    spec = importlib.util.spec_from_file_location(
        "rebuild_sidecars_impl",
        REFERENCE_SCRIPT,
    )
    if spec is None or spec.loader is None:
        sys.exit(f"Could not load {REFERENCE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rebuild_sidecars_impl"] = mod
    spec.loader.exec_module(mod)
    mod.main()


if __name__ == "__main__":
    main()
