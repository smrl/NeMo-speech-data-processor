# HiFiTTS-2 Personalization Sidecar Provenance

This document explains how speaker identity flows from HiFiTTS-2 stock metadata
through this repository's pipeline into the DeepFilterNet personalization
sidecar, and why embedding-based analysis can detect multiple voices within a
single sidecar "speaker" group.

## 1. Upstream: HiFiTTS-2 stock metadata

Source: [nvidia/hifitts-2](https://huggingface.co/datasets/nvidia/hifitts-2) on HuggingFace.

Each utterance row in `manifest_44khz.json` includes:

| Field | Meaning |
|-------|---------|
| `audio_filepath` | Relative path `{reader}/{book}/{file}.flac` |
| `speaker` | **LibriVox reader id** (numeric string, e.g. `"2827"`) |
| `speaker_count` | Number of speakers detected **in this utterance clip** (Softformer diarization) |
| `bandwidth` | Estimated chapter bandwidth (Hz) |
| `wer` / `cer` | ASR quality metrics |
| `set` | HiFiTTS-2 partition (`train`, `test_seen`, etc.) |
| `duration` | Utterance length (seconds) |

The chapter manifest `chapters_44khz.json` groups utterances by downloaded chapter:

| Field | Meaning |
|-------|---------|
| `url` | Archive.org download URL for the full chapter MP3 |
| `chapter_filepath` | `{reader}/{book}/{chapter_file}.flac` |
| `utterances` | List of `{audio_filepath, offset, duration}` segments |

### How `speaker_count` is computed

Per the HiFiTTS-2 paper (Langman et al., Interspeech 2025), `speaker_count` comes
from **Softformer**, an end-to-end neural diarization model run on each ~20s
utterance clip. Across the full corpus only ~104 hours were tagged as
multi-speaker at the clip level.

**Critical limitation:** `speaker_count == 1` means "no overlapping/turn-taking
voices *inside this clip*." It does **not** guarantee that all clips under the
same reader or book share one voice. Dialogue works, collaborative LibriVox
projects, and intro/outro boilerplate read by a different voice can all pass
`speaker_count == 1` clip-by-clip while still contaminating a reader-level
embedding set.

## 2. This repo: download and filtering

Configs under `dataset_configs/english/hifitts2/` orchestrate:

1. **`FilterHiFiTTS2Manifest`** — pre-download filter using stock metrics.
   Default: `speaker_count: 1`, `min_bandwidth: 20000`, `max_wer: 0.15`.
   See `sdp/processors/datasets/hifitts2/filter_manifest.py`.

2. **`FilterHiFiTTS2Chapters`** — keeps only chapters containing filtered utterances.

3. **`DownloadHiFiTTS2`** — downloads chapter MP3 from LibriVox/archive.org,
   segments into utterance FLACs using precomputed offsets.
   See `sdp/processors/datasets/hifitts2/download_dataset.py`.

4. **`RemovedFailedChapters`** — drops utterances whose chapter download failed.

Our GCS bucket (`gs://hifitts-2-dataset`) holds the processed artifacts including
`manifest_split_personalization.json` (dated 2026-02-13), which is the manifest
used for the personalization export.

## 3. Personalization export: sidecar construction

Two processors in `sdp/processors/modify_manifest/data_to_data.py`:

### `FilterAndSpeakerSplitManifest`

- Filters `duration >= min_duration` (default 3.0s).
- Assigns train/test/val split **at the speaker (reader) level** so the same
  reader never appears in multiple splits.
- The `speaker_key` defaults to `"speaker"` — the LibriVox reader id.

### `ExportPersonalizationArtifacts`

For each split, writes:

- `hifitts2_speech_{split}.hdf5` — PCM audio under `/speech`
- `hifitts2_speech_{split}.hdf5.speaker_ids.json` — HDF5 key → speaker id
- `hifitts2_speech_{split}.hdf5.speaker_index.json` — speaker ↔ index mapping

**Speaker assignment** (`_entry_to_key_and_speaker`):

```python
speaker = str(entry["speaker"])  # LibriVox reader id, unchanged
```

All utterances sharing a reader id are grouped under one key in
`speaker_to_indices`. There is **no book-level or chapter-level subdivision**.

### Sidecar JSON structure

```json
{
  "speaker_to_indices": {
    "2827": [0, 1, 2, ...],
    "8445": [100, 101, ...]
  },
  "index_to_speaker": ["2827", "2827", "8445", ...],
  "total_samples": N
}
```

At training time, enrollment picks a *different* clip index from
`speaker_to_indices[speaker_id]`. If that group contains multiple actual voices,
enrollment embeddings will be inconsistent.

Sidecars can be rebuilt from manifest + HDF5 without re-exporting audio via
`scripts/rebuild_personalization_sidecars.py`.

## 4. Embeddings (external to this repo)

Embeddings are **not** produced by NeMo-SDP. They come from DeepFilterNet's
`df.scripts.precompute_embeddings` using WeSpeaker models (ECAPA-TDNN, CAMPlus).
See `REFERENCE/personalization_data_pipeline.md`.

Each HDF5 sample index maps 1:1 to an embedding vector under
`/embeddings/{model_identifier}/{index}`.

## 5. The identity mismatch (root cause)

| Layer | Unit of "speaker" | Scope |
|-------|-------------------|-------|
| HiFiTTS-2 `speaker` field | LibriVox reader id | All books by that reader |
| Sidecar `speaker_to_indices` | Same reader id | All utterances in split |
| Embedding enrollment assumption | One voice per sidecar speaker | Per-reader |
| Embedding analysis (`flag_sheet.csv`) | `{reader}_{book}` directory | Per reader+book |
| LibriVox ground truth | Per-section credited reader | Per chapter/section |

The sidecar is **coarser** than the embedding analysis unit and **much coarser**
than LibriVox's per-section reader attribution. A collaborative LibriVox project
where reader A reads chapters 1–10 and reader B reads chapters 11–20 will have
every clip tagged `speaker=A` (the HiFiTTS-2 reader id for the directory) while
containing two distinct voices.

## 6. Path conventions

HiFiTTS-2 audio paths:

```
{reader_id}/{book_id}/{reader_id}_{book_id}_{archive_identifier}-{section_stem}_{utt_idx}.flac
```

Example:

```
7026/8651/7026_8651_ch35_imaginaryconve_voiceA0_sep1.04.flac   # renamed for research
92/3550/92_3550_blackbeauty_0910_librivox-blackbeauty_01_sewell_0.flac
```

- `reader_id` = HiFiTTS-2 `speaker` = sidecar speaker key
- `book_id` = second path component (HiFiTTS-internal book grouping, **not** the LibriVox catalog id)
- Chapter `url` → archive.org identifier (e.g. `blackbeauty_0910_librivox`) → LibriVox project

## 7. Research artifacts in this directory

| File | Description |
|------|-------------|
| `flag_sheet.csv` | Embedding cluster flags per `{reader}_{book}` with `sep` score |
| `flagged_chapters.jsonl` | Chapter manifest rows for all flagged units |
| `problem_examples/` | Audio samples from top flagged books |
| `librivox_cache/` | Cached LibriVox/archive.org API responses |
| `flag_sheet_enriched.csv` | Cross-reference of flags + LibriVox ground truth |

## 8. Open questions for the user

1. Confirm `manifest_split_personalization.json` in `gs://hifitts-2-dataset` is
   the manifest that produced the live sidecar.
2. Which WeSpeaker model was used to generate the embeddings behind `flag_sheet.csv`?
