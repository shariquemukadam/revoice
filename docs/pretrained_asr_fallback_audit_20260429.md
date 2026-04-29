# Pretrained ASR Fallback Audit (2026-04-29)

Status: local audit/prototype only. **No training executed. No checkpoints modified. Existing backend inference behavior unchanged.**

Purpose:
- Check whether a local pretrained ASR fallback can be used quickly as a parallel transcript baseline.
- Do not replace the current CTC audio branch.
- Do not alter the video/fusion pipeline.
- Do not upload audio or call external APIs.
- Do not install dependencies or download models.

## Availability Results

Backend venv package check:

| Package | Available | Version / note |
|---|---:|---|
| `whisper` | no | OpenAI Whisper package is not installed |
| `transformers` | yes | `5.6.2` |
| `torch` | yes | `2.10.0+cpu` |
| `torchaudio` | yes | `2.10.0+cpu` |
| `faster_whisper` | no | package is not installed |

Cache roots checked:
- OpenAI Whisper cache: `C:\Users\shari\.cache\whisper`
- Hugging Face hub cache: `C:\Users\shari\.cache\huggingface\hub`
- Torch cache: `C:\Users\shari\.cache\torch`

Cached/local model findings:
- OpenAI Whisper cache: no cached `.pt` Whisper models found.
- Hugging Face `facebook/wav2vec2-base` cache found, but it is not a runnable ASR fallback:
  - architecture: `Wav2Vec2ForPreTraining`
  - missing tokenizer and feature extractor files
  - not a transcript-generating ASR pipeline snapshot as cached.
- Hugging Face Systran faster-whisper snapshots found:
  - `Systran/faster-whisper-base`
  - `Systran/faster-whisper-medium.en`
  - `Systran/faster-whisper-small.en`
  - `Systran/faster-whisper-tiny`
  - `Systran/faster-whisper-tiny.en`
- Those Systran snapshots include `config.json`, `model.bin`, `tokenizer.json`, and `vocabulary.txt`, but cannot run because `faster_whisper` is not installed.

Runnable local pretrained ASR backends now:
- OpenAI Whisper: no
- Transformers ASR pipeline: no
- faster-whisper: no

## Prototype Tool

Created:
- `app/backend/tools/pretrained_asr_fallback_audit.py`

Behavior:
- Accepts one or more WAV paths.
- Accepts optional `--expected-text`.
- Checks local package/model availability.
- Tries backends in safe order:
  1. OpenAI Whisper package, only if installed and model cached unless `--allow-download` is set.
  2. Transformers ASR pipeline, only if a local runnable ASR snapshot exists unless `--allow-download` is set.
  3. faster-whisper, only if installed and local Systran snapshot exists unless `--allow-download` is set.
- Default is offline/local-only. It does not download models by default.
- Saves JSON when `--json-out` is provided.
- Reports transcript, normalized transcript, CER/WER, runtime, backend/model, cache/local status, and errors when a backend is unavailable.

Important implementation boundary:
- The tool is standalone. It does not import or modify `app/backend/inference.py` behavior.
- It does not produce CTC logits and is not compatible with the existing calibrated fusion equation as a direct audio-logit replacement.
- It is a transcript-level fallback/baseline candidate only.

## Commands Run

Package availability probe:

```powershell
.\app\backend\venv\Scripts\python.exe - <inline importlib availability check>
```

Target WAV existence check:

```powershell
Test-Path C:\Users\shari\Downloads\voice_recorder_take1.wav
Test-Path C:\Users\shari\Downloads\voice_recorder_say_ah_peee.wav
Test-Path C:\Users\shari\Downloads\voice_say1.wav
Test-Path C:\Users\shari\Downloads\voice_say2.wav
Test-Path C:\Users\shari\Downloads\voice_say3.wav
Test-Path C:\Users\shari\Downloads\sync_capture_latest.wav
```

Tool checks:

```powershell
.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/pretrained_asr_fallback_audit.py
.\app\backend\venv\Scripts\python.exe app/backend/tools/pretrained_asr_fallback_audit.py --help
.\app\backend\venv\Scripts\python.exe app/backend/tools/pretrained_asr_fallback_audit.py --availability-only --json-out docs/pretrained_asr_fallback_availability_20260429.json
```

Generated availability artifact:
- `docs/pretrained_asr_fallback_availability_20260429.json`

## WAV Test Status

The requested test WAVs are present:
- `C:\Users\shari\Downloads\voice_recorder_take1.wav`
- `C:\Users\shari\Downloads\voice_recorder_say_ah_peee.wav`
- `C:\Users\shari\Downloads\voice_say1.wav`
- `C:\Users\shari\Downloads\voice_say2.wav`
- `C:\Users\shari\Downloads\voice_say3.wav`
- `C:\Users\shari\Downloads\sync_capture_latest.wav`

No pretrained ASR transcription test was run because no local pretrained ASR backend/model combination is runnable right now. This follows the constraint to run WAV tests only if a backend/model is locally available.

## Integration Assessment

Pretrained ASR does not work locally in the current environment yet.

Safe integration is not recommended now because there is no runnable local backend. If `faster_whisper` is installed later, existing cached Systran models make it the quickest candidate to test without downloading model weights.

Potential future integration shape:
- Keep current CTC audio branch and video/fusion pipeline unchanged.
- Add an optional feature-flagged transcript fallback path.
- Display pretrained-ASR transcript separately from fused CTC output.
- Do not feed Whisper/faster-whisper text into the current CTC logit fusion path.
- Benchmark latency and quality before any UI/backend integration.

## Risks

- Pretrained ASR transcript output is not CTC-logit compatible with current `[1,150,28]` audio logits.
- It may be slower than the current audio branch, especially on CPU.
- It may require installing a package (`faster_whisper` or `whisper`) and/or downloading a model if no local model is available.
- General ASR may still perform poorly on dysarthric or atypical speech.
- Transcript fallback could mask fusion/model issues if presented without clear labeling.

## Training Status

Training is still not started.

Pretrained ASR fallback can be useful as a near-term transcript baseline, but it does not remove the need for possible future domain adaptation of the current CTC branch if the project needs CTC-compatible audio logits for fusion.

## Next Recommended Step

Install nothing by default. The next practical step is to ask whether to install `faster_whisper` into the backend venv, then run:

```powershell
.\app\backend\venv\Scripts\python.exe app/backend/tools/pretrained_asr_fallback_audit.py --backend faster_whisper --expected-text "say ah p eee repeatedly" C:\Users\shari\Downloads\voice_recorder_say_ah_peee.wav --json-out docs/pretrained_asr_fallback_voice_recorder_say_ah_20260429.json
```

That would use the already cached Systran faster-whisper model snapshots if the package can load them locally.

## Follow-up Result (2026-04-29 01:00 +05:30)

`faster-whisper` was installed into the backend venv with:

```powershell
.\app\backend\venv\Scripts\python.exe -m pip install faster-whisper --upgrade-strategy only-if-needed
```

Installed package:
- `faster-whisper==1.2.1`

Required dependencies installed by pip:
- `av==17.0.1`
- `ctranslate2==4.7.1`
- `onnxruntime==1.25.1`
- `protobuf==7.34.1`

Validation:
- `pip check` reported no broken requirements.
- cached model loaded from:
  - `C:\Users\shari\.cache\huggingface\hub\models--Systran--faster-whisper-base\snapshots\ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`
- no `--allow-download` flag was used.

Result JSON:
- `docs/pretrained_asr_fallback_test_20260429.json`

Test results:

| File | Expected | Transcript | CER | WER | Runtime |
|---|---|---|---:|---:|---:|
| `voice_recorder_take1.wav` | `set blue by k nine now` | `at blue by k9 now` | `0.3181818181818182` | `0.5` | `0.9539s` |
| `voice_recorder_say_ah_peee.wav` | `say ah p eee repeatedly` | `The app is p.le` | `0.6956521739130435` | `1.0` | `1.6378s` |
| `voice_say1.wav` | `say ah p eee repeatedly` | `Say Happy Repeatedly.` | `0.2608695652173913` | `0.6` | `0.8538s` |

Updated conclusion:
- cached faster-whisper works locally now.
- feature-flagged transcript-level fallback integration is reasonable to prototype next.
- this still must not replace current CTC logits or calibrated fusion.
- no training was executed.
