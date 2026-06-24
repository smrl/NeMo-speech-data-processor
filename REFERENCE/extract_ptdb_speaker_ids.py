#!/usr/bin/env python3
"""
Extract speaker IDs from PTDB audio paths and map them to HDF5 keys.

This is analogous to `extract_vctk_speaker_ids.py` and
`extract_ears_speaker_ids.py`, but tailored to the PTDB directory
layout:

    dataset/PTDB/SPEECH DATA/FEMALE/MIC/F01/mic_F01_sx308.wav
    dataset/PTDB/SPEECH DATA/MALE/MIC/M10/mic_M10_si2341.wav
    ...

We derive speaker IDs from the `FXX` / `MXX` directory name (e.g. F01,
M10) and format them as `ptdb_F01`, `ptdb_M10` to keep them unique and
dataset‑specific while staying consistent with the VCTK / EARS
conventions (`vctk_pXXX`, `ears_pXXX`).

The JSON output format matches `extract_vctk_speaker_ids.py` so that
`create_speaker_index.py` can be reused without modification:

{
  "<hdf5_filename>": {
    "<hdf5_key>": "ptdb_F01",
    ...
  }
}
"""

import argparse
import json
import os
import re
from typing import Dict, List


_PTDB_SPK_PATTERN = re.compile(r"/(F\d{2}|M\d{2})/")


def extract_speaker_id_from_path(path: str) -> str:
    """
    Extract PTDB speaker ID from a path.

    The PTDB MIC subset is organized under:

        .../PTDB/SPEECH DATA/FEMALE/MIC/F01/...
        .../PTDB/SPEECH DATA/MALE/MIC/M10/...

    We locate the `FXX` / `MXX` directory component and return a
    dataset‑specific speaker ID of the form `ptdb_F01`.

    Args:
        path: Full audio file path

    Returns:
        Speaker ID string (e.g. "ptdb_F01") or None if not found
    """
    norm_path = path.replace("\\", "/")
    match = _PTDB_SPK_PATTERN.search(norm_path)
    if match:
        speaker_token = match.group(1)  # e.g. "F01"
        return f"ptdb_{speaker_token}"
    return None


def compute_hdf5_key(audio_path: str, working_dir: str | None = None) -> str:
    """
    Compute the expected HDF5 key from an audio path.

    For PTDB we mirror the logic in `prepare_data.write_to_h5`:

        rel_path = os.path.relpath(audio_path, working_dir)
        hdf5_key = rel_path.replace("/", "_")

    so that the keys we generate here match exactly the dataset keys
    stored in the HDF5 file.

    Args:
        audio_path: Full path to audio file
        working_dir: Working directory used when creating HDF5 (optional)

    Returns:
        HDF5 key string
    """
    if working_dir:
        rel_path = os.path.relpath(audio_path, working_dir)
    else:
        # Fallback: try to strip everything up to the "SPEECH DATA" root
        norm = audio_path.replace("\\", "/")
        if "/SPEECH DATA/" in norm:
            rel_path = norm.split("/SPEECH DATA/", 1)[1]
        else:
            rel_path = os.path.basename(audio_path)

    return rel_path.replace("/", "_")


def extract_speaker_ids_from_paths(
    audio_paths: List[str],
    hdf5_file: str,
    working_dir: str | None = None,
) -> Dict[str, Dict[str, str]]:
    """
    Extract speaker IDs and map them to HDF5 keys from an in‑memory list
    of audio paths.

    This helper is primarily intended to be imported by other scripts
    (e.g. a PTDB preparation pipeline) while keeping the on‑disk JSON
    format compatible with `create_speaker_index.py`.

    Args:
        audio_paths: List of audio file paths
        hdf5_file: Path to HDF5 file (used for filename in output)
        working_dir: Working directory used when creating HDF5 (optional)

    Returns:
        Nested dict of the form {hdf5_filename: {hdf5_key: speaker_id}}
    """
    key_to_speaker: Dict[str, str] = {}
    for audio_path in audio_paths:
        audio_path = audio_path.strip()
        if not audio_path:
            continue

        speaker_id = extract_speaker_id_from_path(audio_path)
        if not speaker_id:
            print(f"Warning: Could not extract speaker ID from path: {audio_path}")
            continue

        hdf5_key = compute_hdf5_key(audio_path, working_dir)
        key_to_speaker[hdf5_key] = speaker_id

    hdf5_filename = os.path.basename(hdf5_file)
    return {hdf5_filename: key_to_speaker}


def extract_speaker_ids(
    audio_paths_file: str,
    hdf5_file: str,
    working_dir: str | None = None,
) -> Dict[str, Dict[str, str]]:
    """
    Extract speaker IDs and map them to HDF5 keys from a text file
    containing one audio path per line.

    This mirrors the CLI interface of `extract_vctk_speaker_ids.py`.

    Args:
        audio_paths_file: Path to file containing audio paths (one per line)
        hdf5_file: Path to HDF5 file (used for filename in output)
        working_dir: Working directory used when creating HDF5 (optional)

    Returns:
        Nested dict of the form {hdf5_filename: {hdf5_key: speaker_id}}
    """
    with open(audio_paths_file, "r") as f:
        audio_paths = [line.rstrip("\n") for line in f]

    return extract_speaker_ids_from_paths(audio_paths, hdf5_file, working_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Extract PTDB speaker IDs from audio paths and map to HDF5 keys"
    )
    parser.add_argument(
        "--audio_paths",
        type=str,
        required=True,
        help="Path to file containing audio paths (one per line)",
    )
    parser.add_argument(
        "--hdf5",
        type=str,
        required=True,
        help="Path to HDF5 file (used for filename reference)",
    )
    parser.add_argument(
        "--working_dir",
        type=str,
        default=None,
        help="Working directory used when creating HDF5 (optional)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON file path",
    )

    args = parser.parse_args()

    output_data = extract_speaker_ids(
        args.audio_paths,
        args.hdf5,
        args.working_dir,
    )

    os.makedirs(
        os.path.dirname(args.output) if os.path.dirname(args.output) else ".",
        exist_ok=True,
    )
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)

    # Some basic statistics for sanity‑checking
    hdf5_filename = os.path.basename(args.hdf5)
    key_to_speaker = output_data.get(hdf5_filename, {})
    print(f"Extracted {len(key_to_speaker)} speaker ID mappings")

    speaker_counts: Dict[str, int] = {}
    for speaker_id in key_to_speaker.values():
        speaker_counts[speaker_id] = speaker_counts.get(speaker_id, 0) + 1

    print(f"Found {len(speaker_counts)} unique speakers")
    print(f"Speaker distribution (sorted): {dict(sorted(speaker_counts.items()))}")


if __name__ == "__main__":
    main()

