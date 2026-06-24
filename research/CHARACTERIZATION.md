# HiFiTTS-2 Multi-Speaker Characterization Report

Generated from cross-reference of embedding flags (`flag_sheet.csv`), chapter
manifest extracts (`flagged_chapters.jsonl`), and LibriVox per-section reader
metadata (`librivox_cache/`).

## Executive summary

**The dominant contamination mode is structural, not diarization failure.**

Of 250 flagged `{reader}_{book}` units:

| Category | Count | % |
|----------|------:|--:|
| LibriVox **collaborative** projects | 237 | 94.8% |
| LibriVox **solo** projects | 13 | 5.2% |

HiFiTTS-2 assigns all utterances under `{reader_id}/{book_id}/` the same
`speaker` (= LibriVox reader id of the directory). For collaborative LibriVox
projects (dramatic readings, dialogue collections, multi-reader anthologies),
**many distinct credited readers share one HiFiTTS speaker label**. The sidecar
then groups them into one embedding enrollment set.

The per-clip `speaker_count == 1` filter cannot catch this because each clip
typically contains only one voice at a time.

## Key finding: HiFiTTS book_id == LibriVox project id

Verified empirically:

| HiFiTTS path | LibriVox API | Result |
|--------------|-------------|--------|
| `92/3550/...` | `id=3550` | Black Beauty — solo, reader 92 |
| `8445/8651/...` | `id=8651` | Imaginary Conversations — **31 readers** |
| `3657/4467/...` | `id=4467` | English Costume — **9 readers** |

The second path component is the LibriVox catalog project id, not an internal
HiFiTTS id.

## Hypothesis breakdown

| Hypothesis | Count | Description |
|------------|------:|-------------|
| `collab_multireader` | 237 | Collaborative LibriVox project; HiFiTTS reader directory contains sections credited to other readers |
| `false_positive_candidate` | 10 | LibriVox solo project but embedding split detected (likely recording quality, emotional range, or cluster noise) |
| `intro_outro_boilerplate` | 2 | Solo project with tiny minority cluster (≤5% clips) — likely LibriVox disclaimer/intro voice |
| `voice_variation_or_quality` | 1 | Solo project, moderate minority — needs listening |

## Collaborative project hubs

These LibriVox projects appear most often in the flag set (multiple reader
directories per project):

| Project id | Flagged units | Title |
|-----------:|--------------:|-------|
| 8651 | 14 | Imaginary Conversations (Dramatic Reading) |
| 6137 | 14 | Faust II |
| 11721 | 10 | Dialogues of the Dead |
| 6695 | 10 | Seats of The Mighty |
| 13946 | 8 | Lucian's Dialogues Volume 1 |
| 6759 | 8 | Agnes Grey (Dramatic Reading) |

These are inherently multi-reader works. Filtering `speaker_count == 1` at the
utterance level does not exclude them.

## SEP score distribution

| SEP range | Flagged units |
|-----------|-------------:|
| ≥ 0.95 | 2 |
| 0.90 – 0.95 | 7 |
| 0.85 – 0.90 | 25 |
| 0.80 – 0.85 | 29 |
| < 0.80 | 187 |

High SEP (≥ 0.90) strongly correlates with confirmed multi-voice cases, but
4 of the top 9 high-SEP units are LibriVox **solo** projects (likely false
positives or within-speaker variation — see calibration subset).

For collaborative projects, median estimated minority clip fraction is **27%**
(p90: 47%), consistent with genuine multi-reader turn-taking rather than
tiny contamination.

## Solo-project anomalies (need calibration listening)

| Unit | SEP | Minority clips | Title |
|------|----:|---------------:|-------|
| 92_3550 | 0.934 | 42 / 2005 | Black Beauty (solo, reader 92) |
| 4731_5718 | 0.905 | 25 / 386 | Spell of the Yukon (solo) |
| 3118_3349 | 0.841 | 545 / 4837 | Treatise of Human Nature vol 2 (solo) |
| 2827_3586 | 0.988 | 5 / 176 | Spirit of Christmas (solo, tiny minority) |

## Sidecar identity model (recap)

```
HiFiTTS speaker field  →  sidecar speaker_to_indices key  →  embedding enrollment pool
     (reader id)              (all books by reader)            (assumes 1 voice)
```

Embedding analysis unit:
```
{reader}_{book}  →  assumes 1 voice per book directory
```

LibriVox ground truth:
```
per-section credited reader  →  may differ within same book
```

## Recommended next steps

See `REMEDIATION.md` for proposed cleaning rules per hypothesis class.

**User actions:**
1. Listen to samples in `calibration_subset.csv` and fill `user_verdict` column.
2. Confirm `manifest_split_personalization.json` in `gs://hifitts-2-dataset` produced the live sidecar.
3. Confirm which WeSpeaker model generated the embeddings.

## Artifacts

| File | Description |
|------|-------------|
| `flag_sheet_enriched.csv` | Full cross-reference (250 rows) |
| `calibration_subset.csv` | 64 problem_example clips with suggested verdicts |
| `characterization_summary.json` | Aggregated stats for visualization |
| `librivox_cache/` | Cached LibriVox API responses (134 projects) |
