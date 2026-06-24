#!/usr/bin/env python3
"""
End‑to‑end preparation pipeline for using the PTDB MIC subset with
personalized DeepFilterNet training.

The PTDB data under `dataset/PTDB` is organized as:

    dataset/PTDB/SPEECH DATA/FEMALE/MIC/F01/...
    dataset/PTDB/SPEECH DATA/FEMALE/LAR/F01/...
    dataset/PTDB/SPEECH DATA/MALE/MIC/M01/...
    dataset/PTDB/SPEECH DATA/MALE/LAR/M01/...

We only use the **MIC** folders (as requested) and ignore LAR / REF.

This script:
  1. Collects all MIC PTDB utterances and writes them into a single
     HDF5 database using `prepare_data.write_to_h5` (group: "speech").
  2. Builds a speaker‑ID sidecar JSON for that HDF5 using
     `extract_ptdb_speaker_ids`, with IDs of the form `ptdb_F01`,
     `ptdb_M10`, etc.
  3. Creates a speaker index JSON (speaker_to_indices / index_to_speaker)
     via `create_speaker_index.create_speaker_index`.
  4. Optionally precomputes WeSpeaker embeddings into a separate HDF5
     via `precompute_embeddings.precompute_embeddings`.
  5. Optionally verifies consistency using `verify_embeddings`.

The resulting trio of files is directly compatible with the
personalization pipeline described in
`docs/personalization_data_pipeline.md`:

  - <out_hdf5>                      : audio HDF5 (group "speech")
  - <out_hdf5>.speaker_index.json   : sidecar speaker index
  - <out_hdf5>.embeddings.hdf5      : WeSpeaker embeddings (optional)
"""

import argparse
import os
from typing import List

from loguru import logger

from df.scripts.prepare_data import write_to_h5
from df.scripts import create_speaker_index
from df.scripts import precompute_embeddings
from df.scripts import verify_embeddings
from df.scripts import extract_ptdb_speaker_ids


def collect_ptdb_mic_audio(ptdb_root: str) -> List[str]:
    """
    Recursively collect all PTDB MIC wav files, ignoring LAR / REF.

    Args:
        ptdb_root: Path to PTDB root directory (containing 'SPEECH DATA')
    """
    ptdb_root = os.path.abspath(ptdb_root)
    speech_root = os.path.join(ptdb_root, "SPEECH DATA")

    audio_paths: List[str] = []
    for root, dirs, files in os.walk(speech_root):
        # Normalize path for substring checks
        norm_root = root.replace("\\", "/")

        # Skip any LAR or REF subtrees entirely
        base = os.path.basename(root)
        if base in {"LAR", "REF"}:
            dirs[:] = []
            continue

        # We only keep files under MIC folders; root path must contain "/MIC/"
        if "/MIC/" not in norm_root and not norm_root.endswith("/MIC"):
            # Still need to visit descendants because we may be at
            # "FEMALE" / "MALE", so do not prune here.
            pass

        for fname in files:
            if not fname.lower().endswith(".wav"):
                continue
            # Only accept files whose full path goes through a MIC folder
            full_path = os.path.join(root, fname)
            norm_full = full_path.replace("\\", "/")
            if "/MIC/" not in norm_full:
                continue
            audio_paths.append(full_path)

    audio_paths.sort()
    return audio_paths


def prepare_ptdb_hdf5(
    ptdb_root: str,
    out_hdf5: str,
    sr: int = 48_000,
    dtype: str = "int16",
    codec: str = "pcm",
    mono: bool = False,
    compression: str | None = None,
    num_workers: int = 4,
) -> List[str]:
    """
    Create an HDF5 database from the PTDB MIC speech data.

    The structure matches what `prepare_data.py` produces for other
    datasets so that downstream scripts remain unchanged.

    Args:
        ptdb_root: Path to PTDB root (containing 'SPEECH DATA')
        out_hdf5: Output HDF5 path

    Returns:
        List of absolute audio paths used (for speaker‑ID construction).
    """
    ptdb_root = os.path.abspath(ptdb_root)
    audio_paths = collect_ptdb_mic_audio(ptdb_root)

    if not audio_paths:
        raise RuntimeError(f"No MIC .wav files found under PTDB root: {ptdb_root}")

    logger.info(f"Found {len(audio_paths)} PTDB MIC utterances under {ptdb_root}")

    speech_root = os.path.join(ptdb_root, "SPEECH DATA")
    data = {
        "speech": {
            "working_dir": speech_root,
            "files": audio_paths,
        }
    }

    os.makedirs(os.path.dirname(out_hdf5) or ".", exist_ok=True)

    logger.info(f"Writing PTDB MIC HDF5 to {out_hdf5}")
    write_to_h5(
        file_name=out_hdf5,
        data=data,
        sr=sr,
        max_freq=-1,
        dtype=dtype,
        codec=codec.lower(),
        mono=mono,
        compression=compression,
        num_workers=num_workers,
    )

    return audio_paths


def build_speaker_index(
    audio_paths: List[str],
    ptdb_root: str,
    hdf5_path: str,
    speaker_ids_json: str,
    sidecar_json: str,
) -> None:
    """
    Build both the speaker‑ID mapping JSON and the sidecar index JSON.
    """
    ptdb_root = os.path.abspath(ptdb_root)
    speech_root = os.path.join(ptdb_root, "SPEECH DATA")

    # 1) Speaker IDs JSON (HDF5 key -> ptdb_F01 / ptdb_M10)
    logger.info(f"Building PTDB speaker‑ID mapping JSON at {speaker_ids_json}")
    speaker_ids_nested = extract_ptdb_speaker_ids.extract_speaker_ids_from_paths(
        audio_paths,
        hdf5_file=hdf5_path,
        working_dir=speech_root,
    )

    os.makedirs(os.path.dirname(speaker_ids_json) or ".", exist_ok=True)
    with open(speaker_ids_json, "w") as f:
        json = __import__("json")
        json.dump(speaker_ids_nested, f, indent=2)

    hdf5_filename = os.path.basename(hdf5_path)
    speaker_ids = speaker_ids_nested[hdf5_filename]
    logger.info(
        f"Speaker‑ID mapping contains {len(speaker_ids)} entries "
        f"for {len({v for v in speaker_ids.values()})} speakers"
    )

    # 2) Sidecar index JSON via create_speaker_index
    logger.info(f"Creating PTDB speaker index sidecar JSON at {sidecar_json}")
    index_data = create_speaker_index.create_speaker_index(
        hdf5_file=hdf5_path,
        speaker_ids=speaker_ids,
    )

    os.makedirs(os.path.dirname(sidecar_json) or ".", exist_ok=True)
    with open(sidecar_json, "w") as f:
        json = __import__("json")
        json.dump(index_data, f, indent=2)

    logger.info(
        "Speaker index created: "
        f"{index_data['total_samples']} samples, "
        f"{len(index_data['speaker_to_indices'])} unique speakers"
    )


def maybe_precompute_embeddings(
    hdf5_path: str,
    model_names: List[str],
    embeddings_hdf5: str,
    batch_size: int = 1,
    target_sr: int = 16_000,
) -> None:
    """
    Optionally run WeSpeaker embedding precomputation for one or more models.
    All embeddings are written into the same HDF5 file under
    `/embeddings/{model_identifier}/...`.
    """
    if not model_names:
        logger.info("No --wespeaker_model specified; skipping embedding precomputation")
        return

    for model_name in model_names:
        logger.info(
            f"Precomputing embeddings with WeSpeaker model '{model_name}' "
            f"into {embeddings_hdf5}"
        )
        precompute_embeddings.precompute_embeddings(
            hdf5_file=hdf5_path,
            model_name=model_name,
            output_file=embeddings_hdf5,
            batch_size=batch_size,
            target_sr=target_sr,
        )


def maybe_verify_pipeline(
    hdf5_path: str,
    model_names: List[str],
    sidecar_json: str,
    embeddings_hdf5: str,
    test_enrollment: bool = False,
) -> None:
    """
    Optionally run the verification script on the produced artifacts for
    each specified model.
    """
    if not model_names:
        logger.info("No --wespeaker_model specified; skipping verification")
        return

    if not os.path.exists(sidecar_json):
        raise FileNotFoundError(f"Sidecar JSON not found: {sidecar_json}")
    if not os.path.exists(embeddings_hdf5):
        raise FileNotFoundError(f"Embedding HDF5 not found: {embeddings_hdf5}")

    for model_name in model_names:
        logger.info(f"Verifying PTDB personalization data for model '{model_name}'")

        # Derive the HDF5 group identifier used for this model's embeddings.
        # This mirrors the logic in `precompute_embeddings.precompute_embeddings`,
        # where a path or directory name is turned into a basename identifier.
        if os.path.isdir(model_name) or "/" in model_name or "\\" in model_name:
            model_identifier = os.path.basename(os.path.normpath(model_name))
        else:
            model_identifier = model_name

        index_data = verify_embeddings.load_speaker_index(sidecar_json)
        ok_index, index_errors = verify_embeddings.verify_speaker_index(index_data)
        if not ok_index:
            logger.error("Sidecar JSON verification failed:")
            for err in index_errors:
                logger.error(f"  - {err}")
            raise RuntimeError("Sidecar JSON verification failed")

        ok_emb, emb_errors = verify_embeddings.verify_embedding_hdf5(
            embedding_file=embeddings_hdf5,
            model_name=model_identifier,
            expected_samples=index_data["total_samples"],
        )
        if not ok_emb:
            logger.error("Embedding HDF5 verification failed:")
            for err in emb_errors:
                logger.error(f"  - {err}")
            raise RuntimeError("Embedding HDF5 verification failed")

        if test_enrollment:
            ok_enroll, enroll_errors = verify_embeddings.test_enrollment_selection(
                index_data=index_data
            )
            if not ok_enroll:
                logger.error("Enrollment selection test failed:")
                for err in enroll_errors[:10]:
                    logger.error(f"  - {err}")
                raise RuntimeError("Enrollment selection test failed")

    logger.info("Verification checks passed successfully")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare the PTDB MIC dataset for personalized DeepFilterNet training"
    )
    parser.add_argument(
        "--ptdb_root",
        type=str,
        default="../dataset/PTDB",
        help="Path to the PTDB root directory (containing 'SPEECH DATA')",
    )
    parser.add_argument(
        "--out_hdf5",
        type=str,
        default=None,
        help=(
            "Path to output HDF5 file. "
            "Defaults to <ptdb_root>/ptdb_mic_speech.hdf5 if not given."
        ),
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=48_000,
        help="Sample rate to use for the PTDB HDF5 (default: 48000)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="int16",
        help="Storage dtype for audio in HDF5 (float32 or int16, default: int16)",
    )
    parser.add_argument(
        "--codec",
        type=str,
        default="pcm",
        help="Codec to store in the database (pcm, vorbis, flac; default: pcm)",
    )
    parser.add_argument(
        "--mono",
        action="store_true",
        help="Convert audio to mono before storing",
    )
    parser.add_argument(
        "--compression",
        type=str,
        default=None,
        help="HDF5 dataset compression (e.g., 'gzip')",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of worker processes for audio loading",
    )
    parser.add_argument(
        "--speaker_ids_json",
        type=str,
        default=None,
        help=(
            "Output path for speaker‑IDs JSON. "
            "Defaults to <out_hdf5>.speaker_ids.json"
        ),
    )
    parser.add_argument(
        "--sidecar_json",
        type=str,
        default=None,
        help=(
            "Output path for speaker index sidecar JSON. "
            "Defaults to <out_hdf5>.speaker_index.json"
        ),
    )
    parser.add_argument(
        "--wespeaker_model",
        type=str,
        action="append",
        default=[],
        help=(
            "Optional WeSpeaker model name/path for embedding precomputation. "
            "Can be specified multiple times to compute multiple embedding types."
        ),
    )
    parser.add_argument(
        "--embeddings_hdf5",
        type=str,
        default=None,
        help=(
            "Output path for embeddings HDF5. "
            "Defaults to <out_hdf5>.embeddings.hdf5"
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run structural verification on sidecar and embeddings",
    )
    parser.add_argument(
        "--test_enrollment",
        action="store_true",
        help="When --verify is set, also test enrollment selection logic",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    ptdb_root = os.path.abspath(args.ptdb_root)
    if args.out_hdf5 is None:
        args.out_hdf5 = os.path.join(ptdb_root, "ptdb_mic_speech.hdf5")
    out_hdf5 = os.path.abspath(args.out_hdf5)

    if args.speaker_ids_json is None:
        args.speaker_ids_json = out_hdf5 + ".speaker_ids.json"
    if args.sidecar_json is None:
        args.sidecar_json = out_hdf5 + ".speaker_index.json"
    if args.embeddings_hdf5 is None and args.wespeaker_model:
        args.embeddings_hdf5 = out_hdf5 + ".embeddings.hdf5"

    logger.info(f"PTDB root      : {ptdb_root}")
    logger.info(f"Output HDF5    : {out_hdf5}")
    logger.info(f"Speaker‑IDs    : {args.speaker_ids_json}")
    logger.info(f"Sidecar index  : {args.sidecar_json}")
    if args.wespeaker_model:
        logger.info(f"WeSpeaker models: {args.wespeaker_model}")
        logger.info(f"Embeddings HDF5: {args.embeddings_hdf5}")

    # 1) Build PTDB MIC HDF5
    audio_paths = prepare_ptdb_hdf5(
        ptdb_root=ptdb_root,
        out_hdf5=out_hdf5,
        sr=args.sr,
        dtype=args.dtype,
        codec=args.codec,
        mono=args.mono,
        compression=args.compression,
        num_workers=args.num_workers,
    )

    # 2) Speaker IDs + sidecar index
    build_speaker_index(
        audio_paths=audio_paths,
        ptdb_root=ptdb_root,
        hdf5_path=out_hdf5,
        speaker_ids_json=args.speaker_ids_json,
        sidecar_json=args.sidecar_json,
    )

    # 3) Optional embeddings
    if args.wespeaker_model:
        maybe_precompute_embeddings(
            hdf5_path=out_hdf5,
            model_names=args.wespeaker_model,
            embeddings_hdf5=args.embeddings_hdf5,
        )

    # 4) Optional verification
    if args.verify and args.wespeaker_model:
        maybe_verify_pipeline(
            hdf5_path=out_hdf5,
            model_names=args.wespeaker_model,
            sidecar_json=args.sidecar_json,
            embeddings_hdf5=args.embeddings_hdf5,
            test_enrollment=args.test_enrollment,
        )

    logger.info("PTDB MIC personalization preparation completed successfully")


if __name__ == "__main__":
    main()

