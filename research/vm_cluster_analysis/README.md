# VM clustering analysis (no training config changes)

Staging-only workflow. Does **not** replace `/mnt/dataset/hifitts2/*/.speaker_index.json`
or modify `/mnt/dataset/dataset.cfg`.

## What this does

1. Prove embedding ↔ sidecar alignment (`--self-check`)
2. Cluster voice groups for:
   - cast-section units (compare to metadata exclusion list)
   - embedding-only suspects (61 units held for listening)
3. Write analysis artifacts under `~/hifitts_remediation/analysis/`

## Prerequisites on VM

- Live data already at `/mnt/dataset/hifitts2/{train,test,val}/`
- Python 3 with `h5py`, `numpy`, `sklearn`

## Run (on VM, after SCP)

```bash
cd ~/hifitts_remediation
bash run_cluster_analysis.sh train   # start with train (~7.6M rows)
# optional:
# bash run_cluster_analysis.sh test
# bash run_cluster_analysis.sh val
```

Outputs land in `~/hifitts_remediation/analysis/{split}/`.

## Comparing to staged cleaned sidecars

Staged cleaned sidecars (from local remediation) are in
`~/hifitts_remediation/staging/` — use these for offline diff/review only.
Production training continues using the live sidecars until you explicitly swap.
