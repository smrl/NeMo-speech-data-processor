#!/usr/bin/env python3
"""
Extract speaker IDs from VCTK audio paths and map them to HDF5 keys.

This script is VCTK-specific and extracts speaker IDs from the path structure.
For VCTK, speaker IDs are in the format p{number} (e.g., p272).
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict


def extract_speaker_id_from_path(path: str) -> str:
    """
    Extract speaker ID from VCTK path.
    
    VCTK paths typically have format: .../vctk_wav48_silence_trimmed/p272/p272_179_mic1.wav
    The speaker ID is the directory name before the filename (e.g., p272).
    
    Args:
        path: Full audio file path
        
    Returns:
        Speaker ID (e.g., "p272") or None if not found
    """
    # Match pattern: /p{number}/ where {number} is digits
    match = re.search(r'/(p\d+)/', path)
    if match:
        return match.group(1)
    return None


def compute_hdf5_key(audio_path: str, working_dir: str = None) -> str:
    """
    Compute the expected HDF5 key from an audio path.
    
    The HDF5 key is the relative path with '/' replaced by '_'.
    This matches the logic in prepare_data.py.
    
    Args:
        audio_path: Full path to audio file
        working_dir: Working directory used when creating HDF5 (optional)
        
    Returns:
        HDF5 key string
    """
    if working_dir:
        rel_path = os.path.relpath(audio_path, working_dir)
    else:
        # Try to find the relative part after vctk_wav48_silence_trimmed
        if 'vctk_wav48_silence_trimmed' in audio_path:
            parts = audio_path.split('vctk_wav48_silence_trimmed/')
            if len(parts) > 1:
                rel_path = parts[1]
            else:
                rel_path = os.path.basename(audio_path)
        else:
            rel_path = os.path.basename(audio_path)
    
    # Replace '/' with '_' to match HDF5 key format
    hdf5_key = rel_path.replace("/", "_")
    return hdf5_key


def extract_speaker_ids(
    audio_paths_file: str,
    hdf5_file: str,
    working_dir: str = None
) -> Dict[str, str]:
    """
    Extract speaker IDs and map them to HDF5 keys.
    
    Args:
        audio_paths_file: Path to file containing audio paths (one per line)
        hdf5_file: Path to HDF5 file (used for filename in output)
        working_dir: Working directory used when creating HDF5 (optional)
        
    Returns:
        Dictionary mapping HDF5 key to speaker ID (format: vctk_{speaker_id})
    """
    key_to_speaker = {}
    hdf5_filename = os.path.basename(hdf5_file)
    
    with open(audio_paths_file, 'r') as f:
        for line in f:
            audio_path = line.strip()
            if not audio_path:
                continue
            
            # Extract speaker ID
            speaker_id = extract_speaker_id_from_path(audio_path)
            if not speaker_id:
                print(f"Warning: Could not extract speaker ID from path: {audio_path}")
                continue
            
            # Compute HDF5 key
            hdf5_key = compute_hdf5_key(audio_path, working_dir)
            
            # Format speaker ID as vctk_{speaker_id}
            formatted_speaker_id = f"vctk_{speaker_id}"
            
            key_to_speaker[hdf5_key] = formatted_speaker_id
    
    return key_to_speaker


def main():
    parser = argparse.ArgumentParser(
        description="Extract VCTK speaker IDs from audio paths and map to HDF5 keys"
    )
    parser.add_argument(
        "--audio_paths",
        type=str,
        required=True,
        help="Path to file containing audio paths (one per line)"
    )
    parser.add_argument(
        "--hdf5",
        type=str,
        required=True,
        help="Path to HDF5 file (used for filename reference)"
    )
    parser.add_argument(
        "--working_dir",
        type=str,
        default=None,
        help="Working directory used when creating HDF5 (optional)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON file path"
    )
    
    args = parser.parse_args()
    
    # Extract speaker IDs
    key_to_speaker = extract_speaker_ids(
        args.audio_paths,
        args.hdf5,
        args.working_dir
    )
    
    # Get HDF5 filename for output structure
    hdf5_filename = os.path.basename(args.hdf5)
    
    # Create output structure
    output_data = {
        hdf5_filename: key_to_speaker
    }
    
    # Write output
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Extracted {len(key_to_speaker)} speaker ID mappings")
    print(f"Output written to: {args.output}")
    
    # Print some statistics
    speaker_counts = {}
    for speaker_id in key_to_speaker.values():
        speaker_counts[speaker_id] = speaker_counts.get(speaker_id, 0) + 1
    
    print(f"Found {len(speaker_counts)} unique speakers")
    print(f"Speaker distribution: {dict(sorted(speaker_counts.items()))}")


if __name__ == "__main__":
    main()
