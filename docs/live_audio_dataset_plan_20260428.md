# Live Audio Dataset Plan (2026-04-28)

Status: **TRAINING NOT STARTED**.

This plan defines the live-audio dataset preparation workflow for future audio domain adaptation work. It is tooling and evaluation setup only. No training was run, no checkpoint was modified, backend inference was not changed, and dependencies were not upgraded.

Validation run timestamp: 2026-04-29 00:34:54 +05:30.

## Dataset structure

Expected local structure:

```text
data/live_audio/
  example_input.csv
  raw/
  manifests/
    example_manifest.csv
    baseline_audit_*.json
  splits/
    train.csv
    dev.csv
    eval.csv
```

Directory intent:
- `data/live_audio/raw/`: staging area for future live WAV captures when they are moved out of `docs/` or external recorder folders.
- `data/live_audio/example_input.csv`: small human-authored source CSV used to build the normalized manifest.
- `data/live_audio/manifests/`: generated canonical manifests and baseline audit JSON outputs.
- `data/live_audio/splits/`: deterministic train/dev/eval split CSVs.

Source tags should stay explicit. Current examples include `local_mic`; future expected values include `browser_default`, `browser_raw`, and `voice_recorder`.

## Manifest schema

Source CSV input requires these columns:

```text
wav_path,text,source,phrase_id
```

The tool also accepts optional columns if present:

```text
id,speaker_tag,capture_date,notes
```

Generated manifest schema:

```text
id,wav_path,text,normalized_text,source,phrase_id,speaker_tag,capture_date,notes
```

Column meanings:
- `id`: stable row id; defaults to `live_000001`, `live_000002`, etc.
- `wav_path`: resolved absolute WAV path in generated manifests.
- `text`: raw expected transcript.
- `normalized_text`: transcript normalized to the runtime 28-class contract.
- `source`: capture source, such as `local_mic`, `browser_default`, or `voice_recorder`.
- `phrase_id`: stable prompt family id, such as `set_blue_by_k_nine_now`.
- `speaker_tag`: anonymized speaker/session owner tag; defaults to `user_primary`.
- `capture_date`: local date; defaults to current date when omitted.
- `notes`: optional free-form capture notes.

## Normalization rules

The manifest tool uses `normalize_text_28(...)`:
- lowercase text
- replace every non-`a-z` run with a space
- collapse repeated whitespace
- trim leading/trailing whitespace

Validation requires `normalized_text` to be non-empty and match lowercase `a-z` plus spaces only. Digits, punctuation, and bracket markers are not part of the runtime 28-class text vocabulary.

## Split strategy

The current split implementation:
- validates the manifest before writing splits
- shuffles rows deterministically with `--seed`
- normalizes supplied ratios
- writes `train.csv`, `dev.csv`, and `eval.csv`
- ensures `eval` gets at least one row when the manifest has at least one row

For the tiny validation example, ratios were set to `0.5/0.25/0.25` so all three split files had rows:
- train: `2`
- dev: `1`
- eval: `1`

For a real dataset, start with `0.8/0.1/0.1`, then verify source/session coverage manually. Before future fine-tuning, eval rows must remain held out and should not be selected by looking at model output quality.

## Baseline evaluation workflow

The optional baseline audit path in `live_audio_manifest_tool.py` reuses `app/backend/tools/audio_branch_audit.py` logic:
- loads the existing audio model through the same backend inference loader
- decodes/resamples WAVs through the existing media decode path
- applies the same fixed `48080` sample preprocessing contract
- preserves the existing 32-to-28 class fold shim
- greedy-decodes audio-only output
- scores each row against manifest `text`
- writes `data/live_audio/manifests/baseline_audit_*.json`

Output summary includes:
- mean CER
- mean WER
- grouped metrics by `source`
- grouped metrics by `phrase_id`

This is evaluation only. It does not train, fine-tune, save weights, or alter runtime inference.

## Exact commands

Compile and inspect CLI:

```powershell
.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/live_audio_manifest_tool.py
.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --help
```

Create directories:

```powershell
.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --init-live-audio-dirs
```

Generate manifest from the example CSV:

```powershell
.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --make-manifest-from-csv data/live_audio/example_input.csv --manifest-out data/live_audio/manifests/example_manifest.csv
```

Validate manifest:

```powershell
.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --validate-only data/live_audio/manifests/example_manifest.csv
```

Generate tiny-example splits:

```powershell
.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --split-manifest data/live_audio/manifests/example_manifest.csv --train-ratio 0.5 --dev-ratio 0.25 --eval-ratio 0.25 --seed 1337
```

Run baseline audio-only audit:

```powershell
.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --baseline-audit data/live_audio/manifests/example_manifest.csv --limit 4
```

## Validation results

Example source CSV:
- `data/live_audio/example_input.csv`
- rows: `4`
- audio files used:
  - `docs/local_mic_capture_set_blue_20260428.wav`
  - `docs/local_mic_capture_set_blue_device14_20260428.wav`
  - `docs/local_mic_capture_set_blue_device19_20260428.wav`
  - `docs/local_mic_capture_set_blue_device9_20260428.wav`
- text: `set blue by k nine now`
- source: `local_mic`
- phrase_id: `set_blue_by_k_nine_now`

Manifest validation:
- row_count: `4`
- valid: `True`
- error_count: `0`
- warning_count: `0`
- duplicate_id_count: `0`
- duplicate_wav_path_count: `0`

Split validation:
- train rows: `2`
- dev rows: `1`
- eval rows: `1`
- manifest_count: `4`
- split_count: `4`
- diff_count: `0`
- eval not empty: `True`

Baseline audit output:
- JSON: `data/live_audio/manifests/baseline_audit_20260429_003434.json`
- row_count: `4`
- success_count: `4`
- failed_count: `0`
- mean CER: `0.9659090909090909`
- mean WER: `1.0`
- by source `local_mic`: mean CER `0.9659090909090909`, mean WER `1.0`
- by phrase `set_blue_by_k_nine_now`: mean CER `0.9659090909090909`, mean WER `1.0`

Observed transcripts:
- `live_000001`: `carly`
- `live_000002`: empty transcript
- `live_000003`: empty transcript
- `live_000004`: `i`

Interpretation:
- The workflow is functional and lossless on the tiny example.
- Recognition quality remains poor on these local mic clips.
- These results are baseline evidence only and do not justify training by themselves.

## Future fine-tuning connection

This workflow is the pre-training gate for future domain adaptation:
1. Collect a larger live set, preferably `120-200` clips across sessions and sources.
2. Build/validate a manifest with explicit `source`, `phrase_id`, `speaker_tag`, and `capture_date`.
3. Generate deterministic splits and preserve `eval.csv` as a true holdout.
4. Run baseline audit on the full manifest and separately inspect eval metrics.
5. Define objective acceptance criteria before any weight update.
6. If fine-tuning is later approved, write to a new checkpoint path only. Do not overwrite `research/AMAC-Project1/models/audio_model_full.pt`.

Training remains blocked until dataset size, holdout integrity, baseline metrics, and regression gates are explicitly accepted.
