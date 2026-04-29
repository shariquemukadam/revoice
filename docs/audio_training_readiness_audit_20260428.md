# Audio Training Readiness Audit (2026-04-28)

Scope:
- Local engineering audit only.
- No training run.
- No checkpoint modification.
- No backend runtime behavior change.

## 1) Current evidence summary

- TORGO subset audit (20 files) remains healthy enough for checkpoint sanity:
  - mean CER `0.14647`
  - median CER `0.00000`
  - mean WER `0.28714`
  - 32->28 fold behavior normal
- Browser captures remain low-energy and poor recognition:
  - RMS often `0.008-0.032`
  - low-energy often `69-80%`
  - transcripts often very short/incorrect
- Local mic isolation attempts:
  - `sounddevice` capture path on this machine produced near-silence in tested devices
  - Windows Voice Recorder yields healthier signal than browser, but recognition still out-of-domain
- Windows Voice Recorder TORGO-like phrase (`say ah p eee repeatedly`) showed partial phonetic recovery but high errors:
  - CERs `0.5217`, `0.3913`, `0.4348` (mean `0.4493`)
  - WER remained `1.0`

Interpretation:
- Audio checkpoint is not fundamentally broken.
- Browser pipeline is one issue, but even healthier live mic audio is still domain-mismatched vs TORGO.
- Domain adaptation is plausible, but should not begin before controlled dataset/eval preparation.

## 2) Training assets found

Primary audio training path (most likely source of current checkpoint):
- `research/AMAC-Project1/train_audio.py`
  - uses `utils.audio_model.DysarthricWav2Vec2`
  - writes `models/audio_model_full.pt`
  - uses CTC + AdamW + warmup scheduler + grad accumulation

Older/alternate audio path (likely legacy):
- `research/AMAC-Project1/training/train_audio.py`
  - uses `models.audio_model.AudioEncoder` (CNN/LSTM path)
  - writes `models/audio_model.pt`
  - uses different label mapping/data assumptions

Existing "finetune" script found:
- `research/AMAC-Project1/training/finetune_personal.py`
  - this is video (`LipNet`) personalization, not audio fine-tuning

Audio tools relevant to readiness:
- `app/backend/tools/audio_branch_audit.py`
- `app/backend/tools/audio_preprocess_ablation.py`
- `app/backend/tools/local_mic_audio_audit.py`

## 3) Data/manifests found

- `research/AMAC-Project1/data/torgo_manifest.csv`
  - columns: `audio_path, transcript, encoded_transcript`
  - rows: `17254`
- `research/AMAC-Project1/data/torgo_train_manifest.csv`
  - columns: `path, text, speaker_id, session`
  - rows: `9181`
- `research/AMAC-Project1/data/torgo_train_manifest_multimodal.csv`
  - columns: `path, text, speaker_id, session, ema_path`
  - rows: `9181`
- `research/AMAC-Project1/data/splits/train.csv`
  - columns: `path, text, speaker_id, session, ema_path`
  - rows: `7344`
- `research/AMAC-Project1/data/splits/test.csv`
  - columns: `path, text, speaker_id, session, ema_path`
  - rows: `1837`
- `research/AMAC-Project1/data/s1/grid_manifest.csv`
  - columns: `id, video_path, audio_path, text`
  - rows: `1000`

Note:
- Multiple manifest schemas coexist; they are not interchangeable without adapter code.

## 4) Architecture and checkpoint findings

Runtime checkpoint path resolution:
- `app/backend/inference.py` resolves audio checkpoint to:
  - `research/AMAC-Project1/models/audio_model_full.pt` (present)
  - fallback `models/audio_model_full.pt`

Checkpoint shape inspection:
- `audio_model_full.pt` contains Wav2Vec2-style keys (`model.wav2vec2...`)
- LM head shapes:
  - `model.lm_head.weight`: `[32, 768]`
  - `model.lm_head.bias`: `[32]`

Runtime contract:
- audio class contract is fixed to 28 classes in `app/backend/inference.py`:
  - `blank=0`, `a-z=1..26`, `space=27`
- when checkpoint outputs >28 classes, runtime folds `[28..end]` into blank with log-sum-exp:
  - `_adapt_audio_logits_to_28_contract(...)`

Why 32 vs 28 exists:
- current runtime/token contract is 28-class
- current checkpoint head is 32-class (historical/legacy label-head mismatch)
- compatibility is currently handled by fold shim, and this behavior is validated in audits

## 5) Answers to required questions

1. What script originally trained the audio model, if identifiable?
- Most likely `research/AMAC-Project1/train_audio.py` because it writes `models/audio_model_full.pt` and uses the Wav2Vec2 path matching checkpoint keys.

2. What architecture does `audio_model_full.pt` use?
- Wav2Vec2 CTC architecture (`Wav2Vec2ForCTC` wrapped by `DysarthricWav2Vec2`-compatible state keys).

3. Why does checkpoint output 32 classes while runtime contract is 28?
- Checkpoint head was trained/saved with a 32-label output layer; runtime uses 28-label decode contract and remaps extra classes into blank for compatibility.

4. Is there an existing fine-tuning script or only full training?
- No dedicated audio fine-tune script found. Existing fine-tune script is for video (`finetune_personal.py`). Audio scripts found are full-train oriented.

5. What data format does training expect?
- Primary Wav2Vec2 audio path (`utils/audio_dataset.py`) expects waveform files plus encoded transcript token lists from `torgo_manifest.csv`.
- Legacy path (`training/audio_dataset.py`) expects precomputed `.npy` features and `.txt` transcripts in specific folder layout.

6. What manifest columns are required?
- For primary audio path: `audio_path`, `encoded_transcript` (with normalized text/tokenization aligned to runtime contract).
- Additional manifests in repo use alternative schemas (`path,text,speaker_id,session,...`) and require adapters to use in the primary path.

7. Is validation CER/WER computed during training?
- Not in the current primary audio training script. It logs training loss and checkpoints per epoch; no built-in dev CER/WER loop is present.

8. Can we safely fine-tune from `audio_model_full.pt` without overwriting it?
- Yes, if and only if fine-tune writes to a new checkpoint path and leaves `audio_model_full.pt` unchanged.

9. What new checkpoint path should be used if fine-tuning later?
- Recommended new path:
  - `research/AMAC-Project1/models/audio_model_domain_ft_v1_20260428.pt`
- Keep base checkpoint immutable.

10. What minimum live-user dataset is needed for a meaningful first experiment?
- Minimum controlled pilot:
  - `120-200` clips total
  - at least `3-5` sessions/days
  - at least `2-3` phrase families
  - explicit held-out eval split (`>=30` clips) not used in training
- Below this, overfitting risk and false-positive gains are high.

11. Should live data use Windows Voice Recorder WAVs, browser WAVs, or both?
- Both.
- Windows Voice Recorder: gives less browser-pipeline distortion baseline.
- Browser WAV: required for deployment-realistic domain.
- Keep source tagged in manifest to measure source-specific gains/regressions.

12. What phrases should be collected first?
- Start with two buckets:
  - fixed evaluation phrase(s) already used in current testing:
    - `set blue by k nine now`
    - `say ah p eee repeatedly`
  - small phonetic coverage set (short phrases with varied consonant/vowel transitions).
- Keep exact transcript normalization consistent with runtime 28-class mapping.

13. What key risks exist?
- Overfitting to one speaker/session/environment.
- Catastrophic forgetting on TORGO-like distribution.
- Regression in fusion behavior if audio branch shifts without re-calibrating `alpha/tau/beta`.
- 32-class head mismatch remains a contract hazard if retraining/fine-tuning changes label handling.
- Label normalization drift across mixed manifests.
- Fixed 3.005s window constraints may clip/under-fill live utterances.

14. Is training justified now, or should we first build a live-data collection/evaluation set?
- Recommendation: **Do not train yet.**
- First build a controlled live-data dataset + held-out evaluation set and define acceptance gates.

## 6) Feasibility and safe fine-tuning plan (when gate is met)

Feasibility:
- Technically feasible after data pipeline unification and eval protocol setup.

Safe plan (future, not executed now):
1. Freeze an immutable baseline:
   - keep `audio_model_full.pt` read-only for comparison.
2. Build a unified audio fine-tune manifest schema:
   - one schema mapped to runtime 28-class token contract.
3. Create speaker/session-disjoint splits:
   - train/dev/eval with fixed seed and saved split files.
4. Add explicit eval loop to training script:
   - CER/WER on dev each epoch.
5. Use conservative adaptation settings:
   - low LR, early stopping, checkpoint best-on-dev.
6. Evaluate three checkpoints side-by-side:
   - baseline checkpoint
   - domain-ft checkpoint
   - domain-ft + TORGO mix checkpoint (anti-forgetting)
7. Audit with existing tools on:
   - TORGO subset
   - browser WAV set
   - Windows Voice Recorder set
8. Only consider runtime swap if:
   - browser/live CER improves materially
   - TORGO baseline does not regress beyond agreed tolerance
   - fusion behavior remains stable or is re-calibrated.

## 7) Recommended dataset collection plan (next step)

Phase A (collection):
- Collect `120-200` live clips total.
- Record both browser capture and Voice Recorder for matched prompts where possible.
- Include metadata columns:
  - `audio_path`
  - `transcript_raw`
  - `transcript_norm_28`
  - `source` (`browser_default`, `browser_raw`, `voice_recorder`)
  - `session_id`
  - `speaker_id` (anonymous local id)
  - `duration_s`

Phase B (gated evaluation before training):
- Run `audio_branch_audit.py` on full collected set.
- Compute source-wise CER/WER and audio quality stats.
- Verify non-trivial signal exists in held-out live eval slice.

Gate to permit controlled fine-tune:
- dataset and split integrity verified
- eval protocol reproducible
- baseline metrics logged for TORGO + live sets

## 8) Final recommendation

Status on 2026-04-28:
- **Do not train yet.**
- Domain adaptation is plausible, but immediate action should be dataset/eval pipeline hardening, not weight updates.

Exact next Codex task recommendation:
- Build a manifest unification + split-generation utility for live audio adaptation (no training), including:
  - strict 28-class normalization
  - source/session tagging
  - deterministic train/dev/eval split files
  - validation checks for transcript/token integrity.
