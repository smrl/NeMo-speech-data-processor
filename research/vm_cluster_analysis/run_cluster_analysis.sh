#!/usr/bin/env bash
# Run on deepfilternet-dataloader-n1. Analysis only — does not touch production sidecars.
set -euo pipefail

PYTHON="${PYTHON:-/opt/Hear360-DeepFilterNet/venv/bin/python}"
SPLIT="${1:-train}"
ROOT="${HOME}/hifitts_remediation"
DATA="/mnt/dataset/hifitts2/${SPLIT}"
OUT="${ROOT}/analysis/${SPLIT}"
SCRIPT="${ROOT}/cluster_embeddings.py"

mkdir -p "$OUT"

HDF5="${DATA}/hifitts2_speech_${SPLIT}.hdf5"
EMB="${DATA}/hifitts2_speech_${SPLIT}.hdf5.embeddings.hdf5"
SID="${DATA}/hifitts2_speech_${SPLIT}.hdf5.speaker_ids.json"
SIDX="${DATA}/hifitts2_speech_${SPLIT}.hdf5.speaker_index.json"

for f in "$HDF5" "$EMB" "$SID" "$SIDX" "$SCRIPT"; do
  [[ -f "$f" ]] || { echo "MISSING: $f"; exit 1; }
done

echo "=== alignment self-check ($SPLIT) ==="
"$PYTHON" "$SCRIPT" \
  --embeddings "$EMB" \
  --speaker-index "$SIDX" \
  --speaker-ids "$SID" \
  --self-check | tee "${OUT}/alignment_selfcheck.json"

echo "=== full clustering ($SPLIT) — may take a while ==="
"$PYTHON" "$SCRIPT" \
  --embeddings "$EMB" \
  --speaker-index "$SIDX" \
  --speaker-ids "$SID" \
  --output "${OUT}/embedding_clusters.json" \
  | tee "${OUT}/cluster_summary.json"

echo "=== compare clusters vs metadata exclusion (train split only for now) ==="
"$PYTHON" "${ROOT}/compare_clusters_to_exclusion.py" \
  --split "$SPLIT" \
  --clusters "${OUT}/embedding_clusters.json" \
  --excluded-clips "${ROOT}/staging/excluded_clips.${SPLIT}.jsonl" \
  --embedding-only "${ROOT}/staging/embedding_only_suspects.json" \
  --output "${OUT}/cluster_vs_metadata.json"

echo "Done. Results: ${OUT}/"
