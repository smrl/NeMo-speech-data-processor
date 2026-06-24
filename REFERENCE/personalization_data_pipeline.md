## Personalized speaker embedding data pipeline

This document describes the on-disk artifacts and scripts used to build
the personalization data needed for pDeepFilterNet / DeepFilterNet‑based
personalized speech enhancement:

- Dataset‑specific handling for **VCTK** and **EARS**
- Common JSON / HDF5 formats
- How to precompute **WeSpeaker** embeddings (one or more models)
- How these artifacts are consumed by the personalization code

It is intended as a reproducible recipe and as context for future
development of the personalization pipeline.

---

## 1. Common artifacts and formats

Personalized training always relies on the following three artifact
types, regardless of the underlying corpus:

- **Audio HDF5**: clean speech waveforms
- **Speaker index sidecar JSON**: mapping between HDF5 sample indices
  and logical speaker IDs
- **Embedding HDF5**: precomputed speaker embeddings from WeSpeaker

### 1.1 Audio HDF5

Audio is stored in an HDF5 file created via `df.scripts.prepare_data`
(`prepare_data.py`), which wraps `write_to_h5`.

- **Structure**
  - Root-level attributes:
    - `sr` (int): sample rate (e.g., 48000)
    - `codec` (str): `"pcm"`, `"flac"`, or `"vorbis"`
    - `dtype` (str): storage dtype, `"int16"` or `"float32"`
  - Group:
    - `/speech`: group containing one dataset per utterance
  - Datasets:
    - Key: string derived from the original file path
    - Value: audio samples, either
      - raw PCM `int16` / `float32` (codec `"pcm"`), or
      - encoded bytes (codec `"flac"` / `"vorbis"`) as `uint8` buffers
    - Attribute:
      - `n_samples` (int): number of samples in the decoded waveform

- **HDF5 key convention**
  - For each original file under a given `working_dir`, we define
    `rel_path = os.path.relpath(path, working_dir)` and then
    `key = rel_path.replace("/", "_")`.
  - Example:
    - `working_dir = /data/vctk`
    - `path        = /data/vctk/p272/p272_025_mic1.wav`
    - `rel_path    = p272/p272_025_mic1.wav`
    - `key         = p272_p272_025_mic1.wav`

This convention is shared by all datasets so that the speaker mapping
layers can be reused.

### 1.2 `speaker_ids.json`

This JSON file maps HDF5 dataset keys to logical speaker IDs. It is
dataset‑specific (VCTK vs. EARS) but has a unified structure:

```json
{
  "<hdf5_filename>": {
    "<hdf5_key>": "<speaker_id>",
    "...": "..."
  }
}
```

- `<hdf5_filename>`:
  - The basename of the audio HDF5, e.g. `"vctk_speech.hdf5"`,
    `"ears_speech.hdf5"`.
- `<hdf5_key>`:
  - As defined above (relative path with slashes replaced by `_`).
- `<speaker_id>`:
  - A string encoding dataset and speaker, e.g.:
    - VCTK: `vctk_p272`
    - EARS: `ears_p001`

This mapping is produced by dataset‑specific scripts:

- VCTK: `df.scripts.extract_vctk_speaker_ids`
- EARS: `df.scripts.extract_ears_speaker_ids`
- PTDB: `df.scripts.extract_ptdb_speaker_ids`

This file is **not** used directly at training time; it is an
intermediate product consumed by `create_speaker_index.py`.

### 1.3 `speaker_index.json`

The sidecar speaker index is derived from `speaker_ids.json` and is the
canonical input for personalization‑aware training and validation. It is
created via `df.scripts.create_speaker_index` and has the form:

```json
{
  "speaker_to_indices": {
    "<speaker_id>": [0, 5, 7, ...],
    "...": [...]
  },
  "index_to_speaker": [
    "<speaker_id_or_null>",
    "...",
    null
  ],
  "total_samples": <int>
}
```

- `index_to_speaker[i]`:
  - Speaker ID corresponding to the `i`‑th sample in HDF5 iteration
    order (or `null` if no mapping could be found).
- `speaker_to_indices[speaker_id]`:
  - Inverse mapping: list of all sample indices for that speaker.
- `total_samples`:
  - Number of samples in `/speech` (length of `index_to_speaker`).

This index is what the personalization pipeline uses to:

- Sample enrollment utterances from **the same speaker**.
- Quickly find candidate pairs: `(mixture_index, enrollment_index)`.
- Validate that every HDF5 sample has a consistent speaker label.

### 1.4 Embedding HDF5

Embeddings are stored in a separate (or appended) HDF5 file created by
`df.scripts.precompute_embeddings`:

- **Structure**
  - Group: `/embeddings`
  - Nested groups: `/embeddings/{model_identifier}`
    - `model_identifier` is derived from `--model`:
      - If `--model` is a directory or path, we use
        `os.path.basename(os.path.normpath(model))`, e.g.:
        - `../models/wespeaker-voxceleb-ecapa-tdnn512`
          → `wespeaker-voxceleb-ecapa-tdnn512`
      - If `--model` is a simple name (e.g. `"chinese"`), that name is
        used as group id.
  - Datasets per model:
    - Keys: `"0"`, `"1"`, ..., referring to HDF5 sample indices
    - Value: 1D float array with embedding of that sample

- **Model‑level attributes** (under `/embeddings/{model_identifier}`):
  - `embedding_dim` (int): dimension of each vector
  - `model_name` (str): the `model_identifier`
  - `model_path` (optional, str): original `--model` path if different
  - `target_sr` (int): resampling rate used (typically `16000`)
  - `total_samples` (int): number of audio samples processed

Multiple embedding types can coexist in the **same** HDF5 file; each
model gets its own sub‑group.

---

## 2. Dataset‑specific provisions

### 2.1 VCTK

#### 2.1.1 Directory layout

VCTK (in the DNS5 pipeline and typical corpora) is organized roughly as:

- `.../vctk/p272/p272_025_mic1.wav`
- `.../vctk/p272/p272_179_mic1.wav`

The speaker ID is the directory name `p272`.

#### 2.1.2 HDF5 creation

We create a single VCTK speech HDF5 using `prepare_data.py`:

1. Generate a text file listing all paths, **relative** to a chosen
   working directory:

   ```bash
   # Example
   cd /path/to/vctk_root
   find . -type f -name 'p*_mic1.wav' | sed 's|^\./||' > vctk_audio_paths.txt
   ```

2. Run `prepare_data.py`:

   ```bash
   cd DeepFilterNet
   python -m df.scripts.prepare_data \
     speech \
     ../path/to/vctk_root/vctk_audio_paths.txt \
     ../dataset/vctk_speech.hdf5 \
     --sr 48000 \
     --dtype int16 \
     --codec pcm \
     --num_workers 8
   ```

This writes `/speech` datasets whose keys follow the `rel_path` →
`rel_path.replace("/", "_")` rule.

#### 2.1.3 Speaker mapping (`speaker_ids.json`)

The script `df.scripts.extract_vctk_speaker_ids`:

- Reads `--audio_paths` (one audio path per line).
- Extracts the speaker:
  - Regex: `/(p\d+)/` on the full path, e.g. `p272`.
- Computes the corresponding HDF5 key:
  - Uses the same `os.path.relpath(..., working_dir)` and `/`→`_`
    transformation as `prepare_data.py`.
- Formats the speaker ID as:
  - `vctk_{speaker}`, e.g. `vctk_p272`.

Usage example:

```bash
python -m df.scripts.extract_vctk_speaker_ids \
  --audio_paths ../path/to/vctk_root/vctk_audio_paths.txt \
  --hdf5 ../dataset/vctk_speech.hdf5 \
  --working_dir ../path/to/vctk_root \
  --output ../dataset/vctk_speech.hdf5.speaker_ids.json
```

#### 2.1.4 Sidecar index (`speaker_index.json`)

We then call `df.scripts.create_speaker_index`:

```bash
python -m df.scripts.create_speaker_index \
  --hdf5 ../dataset/vctk_speech.hdf5 \
  --speaker_ids ../dataset/vctk_speech.hdf5.speaker_ids.json \
  --output ../dataset/vctk_speech.hdf5.speaker_index.json
```

Internally, this script:

- Enumerates HDF5 keys in `/speech` to define a sample index ordering.
- For each key:
  - Looks up the speaker in `speaker_ids`.
  - If not found, optionally uses suffix‑matching to tolerate directory
    prefix differences.
- Builds the `speaker_to_indices` and `index_to_speaker` structures described
  above.

#### 2.1.5 Embedding precomputation and verification

Embeddings are computed from the VCTK HDF5 via
`df.scripts.precompute_embeddings`:

```bash
python -m df.scripts.precompute_embeddings \
  --hdf5 ../dataset/vctk_speech.hdf5 \
  --model ../models/wespeaker-voxceleb-ecapa-tdnn512 \
  --output ../dataset/vctk_speech.hdf5.embeddings.hdf5
```

You can repeat this command with a different `--model` to add another
embedding type into the same HDF5.

To validate the pipeline:

```bash
python -m df.scripts.verify_embeddings \
  --hdf5 ../dataset/vctk_speech.hdf5 \
  --model wespeaker-voxceleb-ecapa-tdnn512 \
  --sidecar ../dataset/vctk_speech.hdf5.speaker_index.json \
  --embeddings ../dataset/vctk_speech.hdf5.embeddings.hdf5 \
  --test_enrollment
```

This checks:

- Structural consistency of the sidecar JSON.
- Embedding presence and dimension consistency.
- Enrollment selection correctness for random samples.

### 2.2 EARS

#### 2.2.1 Directory layout

The EARS corpus (`dataset/ears`) contains per‑speaker subdirectories:

- `dataset/ears/p001/emo_adoration_sentences.wav`
- `dataset/ears/p001/freeform_speech_01.wav`
- ...
- `dataset/ears/p107/...`

and a `blind_testset/` of noisy mixtures, which we ignore for clean
target‑speech personalization.

The speaker ID is again the directory name `pXXX`, where `XXX` is a
zero‑padded integer.

#### 2.2.2 End‑to‑end preparation script

The script `df.scripts.prepare_ears_personalization` performs the entire
pipeline for EARS:

1. Traverse `--ears_root` (default `dataset/ears`) and collect all
   `.wav` files under `pXXX/` folders, skipping `blind_testset`, `.git`,
   `.venv`, etc.
2. Build an audio HDF5 using `write_to_h5` with:
   - group `"speech"`
   - working directory set to `--ears_root`
   - keys derived by replacing `/` with `_` in the relative paths
3. Create `speaker_ids.json` via `df.scripts.extract_ears_speaker_ids`:
   - Extract speaker IDs using a regex `/(p\d{3})/` on the normalized
     path.
   - Format them as `ears_pXXX`, e.g. `ears_p001`.
4. Create `speaker_index.json` via `create_speaker_index.create_speaker_index`.
5. Optionally compute WeSpeaker embeddings for one or more models.
6. Optionally verify the artifacts using `df.scripts.verify_embeddings`.

A typical all‑in‑one invocation:

```bash
cd DeepFilterNet

python -m df.scripts.prepare_ears_personalization \
  --ears_root ../dataset/ears \
  --out_hdf5 ../dataset/ears/ears_speech.hdf5 \
  --wespeaker_model ../models/wespeaker-voxceleb-ecapa-tdnn512 \
  --wespeaker_model ../models/wespeaker-voxceleb-campplus \
  --verify \
  --test_enrollment
```

This produces:

- `ears_speech.hdf5`
- `ears_speech.hdf5.speaker_ids.json`
- `ears_speech.hdf5.speaker_index.json`
- `ears_speech.hdf5.embeddings.hdf5`
  - `/embeddings/wespeaker-voxceleb-ecapa-tdnn512/...`
  - `/embeddings/wespeaker-voxceleb-campplus/...`

#### 2.2.3 Re‑using intermediate artifacts

Once `ears_speech.hdf5` and `ears_speech.hdf5.speaker_index.json` are
created, you do **not** need to rerun the entire pipeline to change
embeddings. You can call `precompute_embeddings.py` directly:

```bash
python -m df.scripts.precompute_embeddings \
  --hdf5 ../dataset/ears/ears_speech.hdf5 \
  --model ../models/wespeaker-voxceleb-ecapa-tdnn512 \
  --output ../dataset/ears/ears_speech.hdf5.embeddings.hdf5

python -m df.scripts.precompute_embeddings \
  --hdf5 ../dataset/ears/ears_speech.hdf5 \
  --model ../models/wespeaker-voxceleb-campplus \
  --output ../dataset/ears/ears_speech.hdf5.embeddings.hdf5
```

Verification can be run independently per model as shown above for
VCTK.

### 2.3 PTDB (MIC subset only)

#### 2.3.1 Directory layout

The PTDB corpus under `dataset/PTDB` is organized as:

- `dataset/PTDB/SPEECH DATA/FEMALE/MIC/F01/...`
- `dataset/PTDB/SPEECH DATA/FEMALE/LAR/F01/...`
- `dataset/PTDB/SPEECH DATA/FEMALE/REF/F01/...`
- `dataset/PTDB/SPEECH DATA/MALE/MIC/M10/...`
- `dataset/PTDB/SPEECH DATA/MALE/LAR/M10/...`
- `dataset/PTDB/SPEECH DATA/MALE/REF/M10/...`

For personalization we **only use the MIC channels** and ignore LAR/REF.
The speaker ID is the directory name `FXX` or `MXX`, e.g. `F01`, `M10`.

#### 2.3.2 End‑to‑end preparation script

The script `df.scripts.prepare_ptdb_personalization` performs the entire
pipeline for the PTDB MIC subset:

1. Traverse `--ptdb_root` (default `../dataset/PTDB`) and collect all
   `.wav` files whose full path passes through a `MIC` folder, skipping
   any `LAR` or `REF` subtrees.
2. Build an audio HDF5 using `write_to_h5` with:
   - group `"speech"`
   - working directory set to `<ptdb_root>/SPEECH DATA`
   - keys derived by replacing `/` with `_` in the relative paths under
     `SPEECH DATA`, e.g.:
     - `FEMALE/MIC/F01/mic_F01_sx308.wav`
       → `FEMALE_MIC_F01_mic_F01_sx308.wav`
3. Create `speaker_ids.json` via `df.scripts.extract_ptdb_speaker_ids`:
   - Extract speaker IDs using regex `/(F\d{2}|M\d{2})/` on the
     normalized path.
   - Format them as `ptdb_FXX` / `ptdb_MXX`, e.g. `ptdb_F01`.
4. Create `speaker_index.json` via `create_speaker_index.create_speaker_index`.
5. Optionally compute WeSpeaker embeddings for one or more models.
6. Optionally verify the artifacts using `df.scripts.verify_embeddings`.

Example all‑in‑one command:

```bash
cd DeepFilterNet

python -m df.scripts.prepare_ptdb_personalization \
  --ptdb_root ../dataset/PTDB \
  --out_hdf5 ../dataset/PTDB/ptdb_mic_speech.hdf5 \
  --wespeaker_model ../models/wespeaker-voxceleb-ecapa-tdnn512 \
  --wespeaker_model ../models/wespeaker-voxceleb-campplus \
  --verify \
  --test_enrollment
```

This produces:

- `ptdb_mic_speech.hdf5`
- `ptdb_mic_speech.hdf5.speaker_ids.json`
- `ptdb_mic_speech.hdf5.speaker_index.json`
- `ptdb_mic_speech.hdf5.embeddings.hdf5`
  - `/embeddings/wespeaker-voxceleb-ecapa-tdnn512/...`
  - `/embeddings/wespeaker-voxceleb-campplus/...`

#### 2.3.3 Re‑using intermediate artifacts

As with EARS, once `ptdb_mic_speech.hdf5` and
`ptdb_mic_speech.hdf5.speaker_index.json` are created, you can recompute
or add embeddings without regenerating audio or sidecars:

```bash
python -m df.scripts.precompute_embeddings \
  --hdf5 ../dataset/PTDB/ptdb_mic_speech.hdf5 \
  --model ../models/wespeaker-voxceleb-ecapa-tdnn512 \
  --output ../dataset/PTDB/ptdb_mic_speech.hdf5.embeddings.hdf5

python -m df.scripts.precompute_embeddings \
  --hdf5 ../dataset/PTDB/ptdb_mic_speech.hdf5 \
  --model ../models/wespeaker-voxceleb-campplus \
  --output ../dataset/PTDB/ptdb_mic_speech.hdf5.embeddings.hdf5
```

Verification can again be run independently per model using
`df.scripts.verify_embeddings`.

---

## 3. Multiple embedding types

The embedding HDF5 format is explicitly designed to support **multiple
speaker encoders** in parallel:

- Each unique `--model` (path or name) results in a distinct subgroup:
  - `/embeddings/{model_identifier}`
- This allows:
  - Comparing ECAPA‑TDNN vs. ResNet‑based WeSpeaker models.
  - Switching the encoder used for personalization without regenerating
    audio or sidecars.
  - Hybrid setups where different training runs use different encoders
    over the same dataset.

In `prepare_ears_personalization.py`, `--wespeaker_model` can be passed
multiple times to fill a shared `<out_hdf5>.embeddings.hdf5` with
several embedding families in one go.

---

## 4. How personalization uses these artifacts

### 4.1 Conceptual flow

At training time, a personalization‑aware model (pDeepFilterNet2 /
DeepFilterNet3 with personalization) needs, for each training example:

- A **noisy mixture** (typically synthesized on‑the‑fly from clean data
  plus noise and interferers).
- A **target clean utterance index** into the HDF5 (`i`).
- A **speaker embedding** corresponding to that same speaker.

Using the files described above:

1. The sampler picks a target index `i` in `[0, total_samples)`.
2. It looks up `speaker_id = index_to_speaker[i]` from the sidecar.
3. It selects a **different** index `j` from
   `speaker_to_indices[speaker_id]` to act as an enrollment sample.
4. It reads the embedding vector from the embeddings HDF5 at:
   `/embeddings/{model_identifier}/{j}`.
5. It constructs the training triple:
   - Mixture frame(s)
   - Enrollment embedding `e_j`
   - Target speech `y_i`

The model then learns to condition its enhancement on `e_j`, as
described in more detail in `pDeepFilterNet-and-WeSpeaker-integration.md`
and `pDeepFilterNet.md`.

### 4.2 Dataset abstraction

The personalization code does **not** need to know whether the underlying
speech came from VCTK, EARS, DNS, or any other corpus. It only relies
on:

- The presence of an audio HDF5 with a `/speech` group.
- A compatible `speaker_index.json` describing speakers and indices.
- An embeddings HDF5 with matching indices and model identifiers.

The dataset‑specific scripts (`extract_vctk_speaker_ids.py`,
`extract_ears_speaker_ids.py`, `prepare_ears_personalization.py`) exist
to normalize heterogeneous corpora into this common representation.

---

## 5. Reproducibility checklist

To reproduce personalization data for a new corpus:

1. **Create audio HDF5**
   - Decide on a `working_dir` and generate a text file of relative
     paths.
   - Use `df.scripts.prepare_data` to write `/speech` samples.
2. **Implement corpus‑specific speaker extraction**
   - Write a script similar to `extract_vctk_speaker_ids.py` or
     `extract_ears_speaker_ids.py` that:
     - Extracts `speaker_id` from each path.
     - Computes the HDF5 key using the same relpath + `/`→`_` rule.
     - Formats speaker IDs in a dataset‑specific, but consistent way
       (`<corpus_name>_<native_id>`).
3. **Generate `speaker_ids.json`**
   - Map `{<hdf5_filename>: {<key>: <speaker_id>, ...}}`.
4. **Create `speaker_index.json`**
   - Use `df.scripts.create_speaker_index` to derive index‑aligned
     mappings.
5. **Precompute embeddings**
   - Use `df.scripts.precompute_embeddings` with one or more WeSpeaker
     models, writing into a shared `.embeddings.hdf5`.
6. **Verify**
   - Use `df.scripts.verify_embeddings` for each model to validate
     structural consistency and enrollment selection.

Following these steps ensures that the new corpus plugs seamlessly into
the existing personalization training code without further dataset‑
specific logic.

---

## 6. Rebuilding sidecars from manifest

If the `speaker_ids.json` or `speaker_index.json` produced by an export
(e.g. NeMo‑SDP’s `ExportPersonalizationArtifacts`, or any pipeline that
writes these sidecars) is corrupted—for example truncated or invalid
JSON after an interrupted run—you can regenerate **only** the sidecars
from the source manifest and existing HDF5, without re‑exporting audio.

From the NeMo‑speech‑data‑processor repo:

Keys are derived the same way as `ExportPersonalizationArtifacts` in
`data_to_data.py`, so you must pass the same `--base-audio-dir` that was
used when the HDF5 was created (e.g. `audio_source_dir` / `base_audio_dir`
from the export config).

```bash
# Rebuild sidecars for one split using the per-split manifest
python scripts/rebuild_personalization_sidecars.py \
  --manifest /path/to/dfn_personalization/manifest_val.json \
  --hdf5 /path/to/dfn_personalization/hifitts2_speech_val.hdf5 \
  --base-audio-dir /path/to/audio_48khz
```

With the combined split manifest (with a `set` field), use `--split` to
restrict to one split:

```bash
python scripts/rebuild_personalization_sidecars.py \
  --manifest /path/to/manifest_split_personalization.json \
  --hdf5 /path/to/dfn_personalization/hifitts2_speech_val.hdf5 \
  --base-audio-dir /path/to/audio_48khz \
  --split val
```

The script writes `<hdf5_path>.speaker_ids.json` and
`<hdf5_path>.speaker_index.json` next to the HDF5 and uses **HDF5 key
order** for indices so that `index_to_speaker[i]` matches the i‑th key
in the HDF5, as expected by DeepFilterNet’s `create_speaker_index` and
training code.

