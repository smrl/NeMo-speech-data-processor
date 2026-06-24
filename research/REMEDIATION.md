# HiFiTTS-2 Sidecar Remediation Design (metadata-first hybrid)

This supersedes the pre-census draft. It is grounded in the **full LibriVox census of
all 6,975 dataset books** plus the per-utterance section-reader map, not just Will's
250 embedding flags.

## What the data actually says

Source of truth for the dataset's universe of clips: the three
`*.hdf5.speaker_ids.json` sidecars (train+test+val), `gs://hifitts-2-hdf5/`.

| Quantity | Value |
|----------|-------|
| Total clips (train+test+val) | 10,849,407 |
| Distinct books (== LibriVox project ids) | 6,975 |
| Distinct `{reader}_{book}` units | 26,741 |
| Solo LibriVox projects | 3,552 |
| Collaborative LibriVox projects | 3,417 |
| Unresolved (API) | 6 |

**Key structural fact:** the HiFiTTS `speaker` field already equals the LibriVox
**section** reader id. Within collaborative books, **98.96% of clips sit in
single-reader sections whose credited reader matches the HiFiTTS directory** — i.e.
HiFiTTS attribution is already correct for them. See
[research/librivox_census.csv](research/librivox_census.csv),
[research/recall_gap_report.json](research/recall_gap_report.json),
[research/reader_map_coverage.json](research/reader_map_coverage.json).

### Two genuinely separate contamination sources

1. **Cast / multi-reader sections (metadata-visible).** A LibriVox section read by
   several volunteers (dramatic readings). HiFiTTS files it under one reader, so the
   directory contains the whole scene's cast.
   - 47,764 clips across 323 `{reader}_{book}` units.
   - 29,529 clips (189 units) also flagged by Will's embeddings — mutual confirmation.
   - **18,235 clips (134 units) are recall gain** — embeddings missed them.
   - Metadata gives the *set* of credited readers but not which clip is which voice.

2. **Within-single-reader-section voice changes (embedding-only).** Metadata says one
   reader, yet embeddings hear more than one voice. Of Will's 250 flags, 54 are
   >90% single-reader and 13 are in solo books — metadata calls these clean.
   - Only embeddings can separate these; they are lower-confidence and need listening.

3. **Plain misattribution (metadata-only catch).** Single-reader section whose
   credited LibriVox reader differs from the HiFiTTS directory id: **198 clips**, none
   of which Will flagged. High-confidence, trivially fixable.

> The earlier "39% of clips are in collaborative books" figure is real but misleading:
> at the *section* level only ~0.44% of clips are genuinely cast-contaminated.

## Strategy: metadata-first, embeddings-refine

```mermaid
flowchart TD
    A["All clips (speaker_ids.json)"] --> B{In collaborative book?}
    B -->|no| S["solo book: keep id; embeddings may split (solo-tag mislabel)"]
    B -->|yes| C{Section reader count}
    C -->|"single reader"| D{"lvr id == HiFiTTS id?"}
    D -->|yes| E["confirm: keep id (no-op)"]
    D -->|no| F["fix: relabel to LibriVox reader id (198 clips)"]
    C -->|"multi reader (cast)"| G{Embeddings available?}
    G -->|yes| H["split by voice cluster -> mix_book_cN; assign to credited reader"]
    G -->|no| I["quarantine per section -> cast_book_section (exclude from training)"]
```

- **Primary (metadata):** LibriVox section reader is authoritative and globally
  consistent. It confirms 99% of collab clips, fixes the 198 misattributions, and
  *delimits* the 47,764 cast clips with full recall.
- **Refinement (embeddings):** required only inside cast sections (per-clip voice
  assignment) and to probe the embedding-only suspects in solo/single-reader material.

### Speaker-key scheme in the override

| Case | Action | Rationale |
|------|--------|-----------|
| single-reader, matches | unchanged | already correct |
| single-reader, mismatch | `<librivox_reader_id>` in override | fix; merges with that reader's other clips |
| cast + embeddings (future) | `mix_<book>_c<cluster>` in override | one key per resolved voice |
| cast, no embeddings | **exclude** from sidecar | not in `speaker_ids` / `speaker_to_indices`; listed in `excluded_clips.*.jsonl` for evaluation |
| solo + embedding split | unchanged (held) | listening verification first |

**Terminology (user decision):**

- **Quarantine (old default):** assign a synthetic speaker id like `cast_<book>_<section>` — clip stays in the sidecar under a throwaway speaker. Still "in the dataset" structurally.
- **Exclude (current default):** remove the key from `speaker_ids.json` and omit from `speaker_to_indices`; `index_to_speaker[i]` is `null` so embedding row `i` stays aligned but is not used for training. Full metadata preserved in `excluded_clips.{split}.jsonl` for listening/evaluation.
- **Drop:** same practical effect as exclude for training; we keep the evaluation manifest so you can audit or re-include later.

## Where each phase runs

| Phase | Script | Runs on | Needs |
|-------|--------|---------|-------|
| 0 distinct books | [research/extract_dataset_books.py](research/extract_dataset_books.py) | local | `*.speaker_ids.json` |
| 1 LibriVox census | [research/librivox_census.py](research/librivox_census.py) | local | internet (LibriVox API) |
| 2a collab chapters | [research/extract_collab_chapters.py](research/extract_collab_chapters.py) | local | `gcloud` stream of `chapters_44khz.json` |
| 2b reader map | [research/build_librivox_reader_map.py](research/build_librivox_reader_map.py) | local | census cache + collab chapters |
| 3 embedding clusters | [research/cluster_embeddings.py](research/cluster_embeddings.py) | **VM** | `*.embeddings.hdf5` + `speaker_index.json` |
| 4 reconcile override | [research/reconcile_and_build_override.py](research/reconcile_and_build_override.py) | local (re-run on VM w/ clusters) | reader map (+ clusters) |
| 5 apply + reindex | [research/apply_override_and_reindex.py](research/apply_override_and_reindex.py) | **VM** | speech HDF5 (for key order) |

The embedding matrix (~5.9 GB, train `7,641,878 x 192`) is not on the analysis box, so
phases 3 and 5 are authored to run where the HDF5 lives.

### Embedding alignment (must hold)

`h5py` iterates group keys alphabetically, so embedding rows are in **sorted-key order**
and `speaker_index.json` indices index into that order. Phase 3 pairs rows to keys via
`zip(sorted(speaker_to_indices[S]), sorted(keys_of_S))` and `--self-check` proves the
pairing (expects match ~1.000). Phase 5 reindexes from `list(f['speech'].keys())` to
keep the new sidecar aligned to the existing embeddings.

## Run commands

```bash
# Phase 0 (local) — distinct books from the three sidecars
python3 research/extract_dataset_books.py

# Phase 1 (local) — full census + recall-gap report (resumable, cached)
python3 research/librivox_census.py --workers 12

# Phase 2 (local) — collab chapter stream then per-utterance reader map
python3 research/extract_collab_chapters.py
python3 research/build_librivox_reader_map.py

# Phase 4 (local) — per split: override + exclusion lists
python3 research/run_remediation_all_splits.py
# or individually:
python3 research/reconcile_and_build_override.py --split train \
  --speaker-ids research/data/hifitts2_speech_train.hdf5.speaker_ids.json
python3 research/apply_override_and_reindex.py \
  --speaker-ids research/data/hifitts2_speech_train.hdf5.speaker_ids.json \
  --override research/speaker_id_override.train.json \
  --excluded-keys research/excluded_keys.train.json \
  --out-speaker-ids research/data/hifitts2_speech_train.hdf5.speaker_ids.cleaned.json \
  --out-speaker-index research/data/hifitts2_speech_train.hdf5.speaker_index.cleaned.json

# Phase 3 (VM) — prove alignment, then cluster cast/suspect units
python3 research/cluster_embeddings.py \
  --embeddings  /data/hifitts2_speech_train.hdf5.embeddings.hdf5 \
  --speaker-index /data/hifitts2_speech_train.hdf5.speaker_index.json \
  --speaker-ids  /data/hifitts2_speech_train.hdf5.speaker_ids.json --self-check
python3 research/cluster_embeddings.py \
  --embeddings  /data/hifitts2_speech_train.hdf5.embeddings.hdf5 \
  --speaker-index /data/hifitts2_speech_train.hdf5.speaker_index.json \
  --speaker-ids  /data/hifitts2_speech_train.hdf5.speaker_ids.json \
  --output research/embedding_clusters.json

# Phase 4 (VM, re-run with clusters) — fold embeddings into the override
python3 research/reconcile_and_build_override.py \
  --speaker-ids /data/hifitts2_speech_train.hdf5.speaker_ids.json \
  --clusters research/embedding_clusters.json \
  --override-out research/speaker_id_override.train.json \
  --csv-out research/remap_reconciliation.train.csv

# Phase 5 (VM) — apply override + regenerate aligned sidecar
python3 research/apply_override_and_reindex.py \
  --speaker-ids /data/hifitts2_speech_train.hdf5.speaker_ids.json \
  --override research/speaker_id_override.train.json \
  --hdf5 /data/hifitts2_speech_train.hdf5 \
  --out-speaker-ids  /data/hifitts2_speech_train.hdf5.speaker_ids.relabeled.json \
  --out-speaker-index /data/hifitts2_speech_train.hdf5.speaker_index.relabeled.json
```

## Applied remediation (all splits, Jun 2026)

User decisions: **exclude cast clips** (evaluation manifest kept); **hold** 54 single-reader + 13 solo embedding flags for listening; **apply train+test+val**.

| Split | Total keys | Excluded (cast) | Relabeled (misattrib) | Keys in cleaned sidecar |
|-------|------------|-----------------|----------------------|-------------------------|
| train | 7,641,878 | 33,072 | 192 | 7,608,806 |
| test  | 1,050,921 | 1,231 | 0 | 1,049,690 |
| val   | 2,156,608 | 663 | 0 | 2,155,945 |
| **total** | **10,849,407** | **34,966** | **192** | **10,814,441** |

100% of cast clips present in the sidecars are excluded (`excluded_clips.{split}.jsonl`). An additional 12,798 cast clips exist in the LibriVox reader map but were already absent from the sidecars (pre-pipeline filter).

Outputs per split:
- `research/excluded_clips.{split}.jsonl` — for evaluation / listening (includes credited reader ids, section stem, reader_book)
- `research/excluded_keys.{split}.json` — flat key list
- `research/speaker_id_override.{split}.json` — relabels only (192 train misattributions)
- `research/data/hifitts2_speech_{split}.hdf5.speaker_ids.cleaned.json`
- `research/data/hifitts2_speech_{split}.hdf5.speaker_index.cleaned.json` — `index_to_speaker` length unchanged; excluded rows are `null`

Summary: [research/remediation_summary.json](research/remediation_summary.json)

## Prior metadata-only baseline (train only, superseded)

From [research/remap_reconciliation.train.csv](research/remap_reconciliation.train.csv):

| Decision | Clips |
|----------|-------|
| `librivox_single_confirm` (unchanged, verified) | 3,560,129 |
| `unchanged` (solo book) | 4,048,480 |
| `librivox_multi_quarantine` (cast section) | 33,072 |
| `librivox_single_fix` (misattribution) | 192 |
| `needs_review` | 5 |
| **overridden total** | **33,264 (0.44%)** |

This is the safe, no-embedding layer. Re-running Phase 4 with
`research/embedding_clusters.json` converts the 33,072 quarantined cast clips into
resolved per-voice keys and adds solo-tag splits.

## DeepFilterNet integration (`/home/user/360/deepfilternet`)

### Sidecar format (what we produce)

- `speaker_ids.cleaned.json` — excluded cast keys **removed**; 192 misattributions relabeled.
- `speaker_index.cleaned.json` — same `total_samples` as the HDF5; excluded rows are JSON `null` in `index_to_speaker`; those indices are absent from `speaker_to_indices`.

This keeps embedding row indices aligned with the unchanged embeddings HDF5.

### Training behavior (patched in `libDF/src/dataset.rs`)

| Layer | Excluded cast clip behavior |
|-------|----------------------------|
| `speaker_to_indices` | Not listed — cannot be used as enrollment for another clip |
| `index_to_speaker[i] == null` | `sample_speaker_embedding` returns None |
| **Before patch** | Clip could still be sampled as target/interferer; model used **zero** embedding |
| **After patch** | `generate_keys` skips null sidecar rows — clip is **not sampled** as target or interferer |

Point `dataset.cfg` at the cleaned sidecars:

```json
"speaker_index": "hifitts2_speech_train.hdf5.speaker_index.cleaned.json"
```

Rebuild / reinstall `libDF` after pulling the dataloader patch:

```bash
cd /home/user/360/deepfilternet/libDF && maturin develop --release
```

Validate:

```bash
python -m df.scripts.validate_personalized_dataset_cfg \
  --dataset_cfg /path/to/dataset.cfg --data_dir /path/to/data
```

### Evaluation set

Use `research/excluded_clips.{train,test,val}.jsonl` for listening review — each row has `hdf5_key`, credited `librivox_reader_ids`, `section_stem`, and `reader_book`.

1. **Cast clips:** exclude from sidecar; keep `excluded_clips.*.jsonl` for evaluation.
2. **Solo/single-reader embedding flags (67 units):** hold for listening verification (`--allow-embed-solo-split` off).
3. **Splits:** train + test + val applied (see table above).

## Open (VM only)

1. Re-run Phase 4 with `embedding_clusters.json` to assign voices inside cast sections instead of excluding them (optional future re-include).
2. Confirm training code skips `null` entries in `index_to_speaker` (or filter on `excluded_keys`).
3. Confirm embeddings HDF5 path on VM.
