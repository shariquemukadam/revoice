# Revoice / AMAC Current Handoff

Last updated: 2026-04-30 00:00:00 +05:30
Scope: Persistent continuity handoff for future ChatGPT/Codex sessions.

## 1) Project overview

Revoice / AMAC is a research multimodal speech prototype with a browser capture path and a FastAPI backend.
Current focus is synchronized browser capture and calibrated late-fusion evaluation controls, not production ASR quality.

What is currently being optimized:
- Reliable synchronized capture and upload behavior.
- Repeatable same-blob fusion reruns.
- Safe frontend evaluation tooling (alpha sweep + export) for controlled experiments.
- Optional prompted speech-practice scoring using cached local faster-whisper as a transcript-level fallback candidate.
- Demo-ready recorded-video workflow with free-ASR recognition, lip movement / visual effort score, assisted target-aware check, and research outputs.

What is not yet solved:
- Recognition quality is still poor.
- This is still a fixed-window inference setup.
- Segmented long-form execution is not implemented.

## 2) Current architecture

End-to-end runtime path:
1. Browser records synchronized microphone + webcam capture, or the user uploads a pre-recorded attempt video.
2. For synchronized live capture, frontend creates:
- WAV blob for audio.
- WebM blob for video.
3. For recorded-video upload, frontend sends one `video_file` via `POST /api/inference/multimodal/upload`.
4. Backend decodes WAV and resamples to 16 kHz mono, or extracts the audio track from the uploaded video with PyAV and converts it to 16 kHz mono.
5. Backend decodes video and preprocesses mouth ROI with OpenCV + MediaPipe.
6. Video is normalized to 75 frames for model contract.
7. Audio model forward pass runs on fixed audio window.
8. Video model forward pass runs on fixed video tensor.
9. Calibrated late fusion is applied with user controls (`alpha`, `tau_a`, `tau_v`, `beta_a`, `beta_v`).
10. Greedy CTC decode produces branch and fused transcripts.
11. If `enable_pretrained_asr=true`, the backend then runs cached local faster-whisper on the uploaded WAV and returns separate free-decode and target-aware assisted transcript fields.
12. Frontend displays diagnostics, CTC/fusion metrics, prompted-ASR metrics, and evaluation rows.

## 2.1) Recorded media workflow

Added on 2026-04-29 as the recommended demo path when browser live microphone capture is weak.

Rationale:
- Repeated browser live mic attempts produced unstable low-RMS / high-low-energy audio.
- Moving closer or speaking louder can improve audio but may degrade face/lip framing.
- Pre-recorded short video gives a more realistic speech-practice workflow: show phrase, record one short attempt, then process the saved media.

Backend behavior:
- Existing `POST /api/inference/multimodal/upload` now supports either:
  - `audio_file` WAV plus `video_file`, preserving the live synchronized capture path.
  - one `video_file` only, for recorded attempt video upload.
- Single-video upload extracts the audio track locally with installed PyAV, resamples to 16 kHz mono, and encodes temporary WAV bytes only for the local faster-whisper helper.
- The same uploaded video bytes are passed to the existing OpenCV + MediaPipe lip preprocessing path.
- The same `run_inference` call and response fields are used; model/fusion logic is not changed.
- Successful single-video runs return `mode="upload_recorded_video_inference"`.
- Audio diagnostics now include:
  - `decode_backend`
  - `extraction_source`
  - `duration_seconds`
  - `num_samples`
  - `audio_quality.rms`
  - `audio_quality.low_energy_percent`
  - `audio_quality.peak_abs`
- Video diagnostics remain the existing frame/lip fields, including decoded frame count, processed frame count, and detection success count.

Frontend behavior:
- `SynchronizedCaptureTest.jsx` now includes a section named `Upload recorded attempt video`.
- The file input accepts WebM/MP4/MOV/MKV where local decode dependencies support them.
- It uses the same expected phrase field, fusion controls, prompted pretrained ASR checkbox, scoring panel, evaluation log, and CSV/JSON export path.
- The live browser capture workflow remains available and unchanged.
- The active UI safety/cache marker is now `recorded-video-upload-20260429-01`.

Validation completed:
- `py_compile` passed for `app/backend/services/media_decode.py` and `app/backend/routes/inference_routes.py`.
- `import app.backend.main` passed.
- Existing WebM fixture tested:
  - `legacy_archive/revoice_legacy_20260424_184708/amac_web/temp_stream.webm`
  - single-video upload returned `status=200`
  - `mode=upload_recorded_video_inference`
  - audio was extracted from `video_file_audio_track`
  - extracted duration `1.98s`
  - RMS `0.0012717511`
  - low-energy percent `0.6407828283`
  - processed video frames `40`
  - lip detections `40`
  - normal `audio_transcript`, `video_transcript`, and `fused_transcript` fields were present
  - prompted ASR dual-decode fields appeared when `enable_pretrained_asr=true`
- Existing WAV + WebM upload path was re-tested and returned `mode=upload_multimodal_inference`.
- The expected 32-to-28 audio-logit remap warning remained present.
- Vite remains unavailable on PATH (`VITE_UNAVAILABLE`), so frontend validation was static plus backend-served source inspection, not a Vite build.

Manual recorded-video validation completed:
- File: `C:\Users\shari\Downloads\WIN_20260429_03_08_07_Pro.mp4`
- Expected phrase: `set blue by k nine now`
- status `ok`
- mode `upload_recorded_video_inference`
- audio extraction source `video_file_audio_track`
- audio decode backend `pyav`
- audio duration `3.9467s`
- audio RMS `0.021444`
- decoded frame count `84`
- processed frame count `84`
- detection success count `84`
- usable lip frame ratio `1.0000`
- detection success ratio `1.0000`
- free ASR transcript `set blue by k9 now`
- free ASR CER/WER `0.0000` after prompted scoring normalization
- target-aware transcript `set blue by k nine now`
- target-aware overmatch risk `false`
- best unbiased source `pretrained_asr_basic`

Current demo decision:
- Recorded-video upload is the preferred demo workflow.
- Live browser capture remains available but is secondary because browser microphone quality is unstable.

## 2.2) Visual effort score

Added on 2026-04-29 as a demo-facing heuristic, not a model output and not a clinical assessment.

Backend fields returned on successful upload inference:
- `lip_tracking_quality_score`
- `lip_motion_score`
- `lip_active_frame_ratio`
- `visual_effort_score`
- `visual_effort_label`
- `visual_effort_warning`

Formula:
- `usable_lip_frame_ratio = processed_frame_count / decoded_frame_count`
- `detection_success_ratio = detection_success_count / decoded_frame_count`
- `lip_tracking_quality_score = 0.5 * usable_lip_frame_ratio + 0.5 * detection_success_ratio`
- Mouth ROI temporal motion is computed from normalized 64x64 grayscale mouth frames:
  - frame-to-frame absolute difference
  - mean per-transition absolute difference
  - `lip_active_frame_ratio = fraction of transitions with mean difference >= 0.012`
  - `lip_motion_score = clamp(mean_lip_motion / 0.035, 0, 1)`
- `visual_effort_score = clamp(0.45 * lip_tracking_quality_score + 0.35 * lip_motion_score + 0.20 * lip_active_frame_ratio, 0, 1)`
- Labels:
  - `strong` for score `>= 0.75`
  - `adequate` for score `>= 0.50`
  - `low` for score `>= 0.25`
  - `insufficient` otherwise

Interpretation:
- The score estimates whether usable lip movement was captured.
- It is not articulation quality, not a therapy score, and not a clinical assessment.
- It is useful for demo feedback because it separates "audio recognition worked" from "face/lip capture contained usable visible movement."

Validation on `WIN_20260429_03_08_07_Pro.mp4`:
- `lip_tracking_quality_score = 1.0`
- `lip_motion_score = 0.5468552666`
- `lip_active_frame_ratio = 0.6746987952`
- `visual_effort_score = 0.7763391023`
- `visual_effort_label = strong`
- `visual_effort_warning = None`

Frontend organization:
- Top demo card now emphasizes:
  - audio recognition, free ASR transcript and similarity
  - lip movement / visual effort label and score
  - assisted target-aware match
  - audio quality and lip tracking status
- Dense raw decode fields are moved into `Advanced Diagnostics`.
- Research table rows remain visible:
  - CTC audio
  - Video CTC
  - Fused CTC
  - Pretrained ASR, free decode
  - Pretrained ASR, target-aware assisted
- CSV/JSON row exports include all visual effort fields.

## 2.3) Demo UI polish

Added on 2026-04-29 to present a patient/demo-friendly default view while preserving full diagnostics.

Default visible workflow:
- Header: `Revoice AMAC — Prompted Multimodal Speech Practice`
- Subtitle: upload short recorded attempt and analyze audio + lip movement
- Main workflow card:
  - target phrase input
  - recorded video file picker
  - `Run Analysis` button
  - prompted ASR toggle
- Main Practice Feedback card:
  - Practice Feedback Score
  - Audio Recognition
  - Lip Movement
  - Assisted Target-aware Match
  - badges for audio quality, lip tracking, overmatch risk
- Transcript comparison and research rows remain visible:
  - `CTC audio`
  - `Video CTC`
  - `Fused CTC`
  - `Pretrained ASR, free decode`
  - `Pretrained ASR, target-aware assisted`

Practice Feedback Score (frontend only):
- Primary formula:
  - `practice_feedback_score = 0.70 * best_unbiased_similarity + 0.30 * visual_effort_score`
- Fallback:
  - If visual effort is missing or lip tracking quality is low (`lip_tracking_quality_score < 0.5`), fallback to:
  - `practice_feedback_score = best_unbiased_similarity`
  - Warning is shown that score is audio-only fallback.

Moved to collapsed `Advanced` sections:
- Secondary live capture controls and browser capture diagnostics
- Fusion controls and alpha sweep tools
- Backend upload raw response (logits shapes, timings, decode options, warnings)
- Local evaluation raw metrics
- Session log, import/export tools, aggregate alpha summary

Current cache-bust marker:
- `app/index.html` now loads `SynchronizedCaptureTest.jsx?v=demo-polish-20260429-01`
- Visible UI marker: `Prompted ASR UI safety version: demo-polish-20260429-01`

## 2.4) Frontend-only capstone light UI redesign

Added on 2026-04-30 as a frontend-only presentation pass for the backend-served demo.

Scope:
- Modified only active frontend assets:
  - `app/index.html`
  - `app/frontend/App.jsx`
  - `app/frontend/SynchronizedCaptureTest.jsx`
  - `app/frontend/revoice_light_ui.css`
- No backend files were changed.
- No checkpoints were changed.
- No route, upload URL, or `FormData` field names were changed.
- No retraining or dependency installation was performed.

New visible layout:
- Light-mode Revoice header/hero with status chips:
  - `Prompted Practice`
  - `Audio + Video`
  - `Local ASR`
  - `Not clinical diagnosis`
- Main Practice card:
  - expected phrase input
  - recorded attempt video upload
  - live synchronized audio/video capture
  - `Start Capture`, `Stop Capture`, and `Run Practice Analysis`
  - auto-stop toggle
  - audio capture mode selector
  - prompted pretrained ASR scoring checkbox, visually marked as recommended
- Capture Status card:
  - camera/mic readiness
  - WAV/WebM sizes
  - audio quality badge and human-readable guidance
  - `Download latest WAV` and `Download latest WebM`
- Practice Score card:
  - expected phrase
  - best prompted transcript
  - best source
  - similarity, CER, WER
  - score progress bar
  - non-clinical engineering-metric disclaimer
- Candidate Transcripts card:
  - CTC audio
  - lip/video CTC
  - fused CTC
  - prompted ASR branches
  - best candidate highlighting
- Lip / Video Signal card:
  - explains that lip movement is part of multimodal analysis
  - usable lip frame ratio
  - detection success ratio
  - visual effort score/label

Preserved behind collapsible sections:
- `Advanced Research Tools`
  - fusion controls
  - presets
  - coarse/fine/custom alpha sweeps
  - aggregate alpha summary
  - import/export log tools
  - existing advanced dev tools
- `Technical Diagnostics`
  - local capture diagnostics
  - audio quality diagnostics
  - audio activity timeline
  - backend upload response
  - video preprocessing diagnostics
  - warnings/errors
- `Evaluation Log & Exports`
  - local evaluation session table
  - CSV/JSON export
  - JSON import
  - aggregate export

Current frontend cache-bust marker:
- `app/index.html` loads `frontend/SynchronizedCaptureTest.jsx?v=capstone-light-ui-20260430-01`
- `app/index.html` loads `frontend/revoice_light_ui.css?v=capstone-light-ui-20260430-01`

Validation status:
- Static source checks confirmed key labels/functions/fields remain present:
  - `Start Synchronized Capture`
  - `Stop Synchronized Capture`
  - `Run Synchronized Multimodal Upload`
  - `enable_pretrained_asr`
  - `Export CSV`
  - `Export JSON`
  - `Import Evaluation JSON`
  - `Run Alpha Sweep on Same Blobs`
  - `Run Fine Low-Alpha Sweep`
  - `Download latest WAV`
  - `Download latest WebM`
- `npm run build` in `app/frontend` returned `VITE_UNAVAILABLE` because `vite` is not recognized by the local script environment.
- Manual browser validation is still required on the backend-served path.

Follow-up contrast fix on 2026-04-30:
- Frontend-only update to `app/frontend/PhraseChallenge.jsx` and `app/frontend/revoice_light_ui.css`.
- The displayed Phrase Challenge target phrase now uses a dedicated `rv-target-phrase` class with dark text (`#0f172a`), larger size, and heavier weight.
- Phrase Challenge subtitle/label contrast was raised for the light gradient card.
- No backend, route, model, checkpoint, upload, or `FormData` behavior changed.

Follow-up practice/exercise/progress UI update on 2026-04-30:
- Frontend-only update to `app/frontend/App.jsx`, `app/frontend/PhraseChallenge.jsx`, `app/frontend/SynchronizedCaptureTest.jsx`, and `app/frontend/revoice_light_ui.css`.
- Added exercise categories in the Phrase Challenge card:
  - `Basic sounds`
  - `Short words`
  - `Functional phrases`
  - `Number/letter phrases`
  - `Custom phrase`
- Added difficulty labels for exercise categories.
- Preserved `Next Phrase` behavior and connected it to the selected category.
- Added a visible `Progress / Statistics` card sourced from the existing in-browser evaluation log:
  - attempts completed
  - best score
  - average similarity
  - average CER/WER
  - latest score
  - phrase history table
  - best-performing source summary (`video`, `fused`, `pretrained ASR`, etc.)
- No backend, route, model, checkpoint, upload, or `FormData` behavior changed.

## 3) Active frontend/backend paths

Active backend-served prototype paths:
- `app/index.html`
- `app/frontend/App.jsx`
- `app/frontend/SynchronizedCaptureTest.jsx`
- `app/backend/routes/inference_routes.py`
- `app/backend/inference.py`
- `app/backend/services/pretrained_asr_fallback.py`

Confirmed serving behavior:
- Root (`/`) serves `app/index.html` through FastAPI static mount.
- `/frontend/*` serves files from `app/frontend/*`.
- `app/index.html` explicitly loads `frontend/SynchronizedCaptureTest.jsx` and `frontend/App.jsx`.

Resolved active-path audit findings (2026-04-28):
- Active backend-served entry for `http://localhost:8000/` is `app/index.html`, not `app/frontend/index.html`.
- `app/index.html` loads:
  - `frontend/SynchronizedCaptureTest.jsx`
  - `frontend/App.jsx`
- `app/frontend/App.jsx` renders `<SynchronizedCaptureTest />`.
- No duplicate competing `SynchronizedCaptureTest` component file was found in `app/`.
- Vite scaffold files (`app/frontend/index.html`, `app/frontend/src/*`) exist but are not the active backend-served path.
- `VITE_UNAVAILABLE` remains an environment/build caveat, but it does not invalidate the backend-served runtime path.

## 3.1) Prompted pretrained ASR scoring branch

Added on 2026-04-29 as an optional speech-practice scoring branch. This supports urgent live-demo feedback for target-phrase practice while preserving the research CTC audio/video/fusion path.

Backend behavior:
- Upload route accepts optional multipart field `enable_pretrained_asr`.
- Missing or false `enable_pretrained_asr` preserves the existing upload response behavior.
- True `enable_pretrained_asr` runs normal CTC audio, video, and fusion inference first.
- After current inference completes, backend runs cached local `Systran/faster-whisper-base` through `faster-whisper`.
- If the frontend sends `expected_phrase`, the pretrained-ASR service runs dual decode:
  - free/basic decode with no target prompt or hotwords
  - target-aware assisted decode with `initial_prompt` and `hotwords`
- The service is lazy: `faster_whisper` and the model are not imported/loaded until requested.
- The service scans local Hugging Face cache roots only and uses `local_files_only=True`.
- No model download is attempted automatically.
- If the cached model or package is unavailable, current inference still returns normally with a pretrained-ASR warning/status.

Installed `faster_whisper==1.2.1` API inspection found `WhisperModel.transcribe` supports:
- `language`
- `beam_size`
- `temperature`
- `condition_on_previous_text`
- `initial_prompt`
- `prefix`
- `hotwords`

Free/basic decode options currently used:
- `language="en"`
- `beam_size=5`
- `temperature=0.0`
- `condition_on_previous_text=False`
- `vad_filter=False`

Target-aware assisted options currently used when an expected phrase is available:
- `language="en"`
- `beam_size=5`
- `temperature=0.0`
- `condition_on_previous_text=False`
- `initial_prompt="This is prompted speech practice. The displayed target phrase is: <expected phrase>"`
- `hotwords=<expected phrase>`
- `vad_filter=False`

`prefix` is supported by the installed API but is intentionally not used because it can look more like an output constraint than a soft recognition hint.

Negative-control finding:
- Browser test displayed phrase: `set blue by k nine now`
- Actual spoken phrase: `red green yellow today`
- Target-aware ASR returned `set blue by k nine now`
- Target-aware CER `0.0000`, WER `0.0000`, similarity `1.0000`
- Conclusion: target-aware ASR is useful as an assisted target hypothesis but unsafe as the sole best recognized attempt.
- Follow-up browser validation still showed the old single `Pretrained ASR` row and `best_prompted_source=pretrained_asr` despite backend `pretrained_asr_decode_mode=dual_basic_and_target_aware`.
- This indicated the browser was not using the corrected free/target split UI. `app/index.html` cache-busts the active synchronized capture script; the current marker is `?v=recorded-video-upload-20260429-01`.

Current scoring safety rule:
- Target-aware assisted ASR is not eligible for automatic best recognized attempt.
- `best_unbiased_source` and `best_unbiased_similarity` use only:
  - CTC audio
  - video/lip
  - fused
  - pretrained ASR free/basic decode
- Target-aware assisted output is shown separately as `assisted_target_match_similarity`.
- Overmatch risk is flagged when target-aware similarity is at least `0.9` and free/basic ASR similarity is at most `0.6`.

Additional response fields when enabled:
- `pretrained_asr_enabled`
- `pretrained_asr_status`
- `pretrained_asr_backend`
- `pretrained_asr_model`
- `pretrained_asr_decode_mode`
- `pretrained_asr_decode_options_used`
- `pretrained_asr_target_prompt_used`
- `pretrained_asr_raw_transcript`
- `pretrained_asr_transcript`
- `pretrained_asr_basic_transcript`
- `pretrained_asr_basic_raw_transcript`
- `pretrained_asr_basic_decode_options_used`
- `pretrained_asr_basic_timing_s`
- `pretrained_asr_target_transcript`
- `pretrained_asr_target_raw_transcript`
- `pretrained_asr_target_decode_options_used`
- `pretrained_asr_target_timing_s`
- `pretrained_asr_target_prompt_used`
- `target_aware_overmatch_risk`
- `target_aware_overmatch_warning`
- `pretrained_asr_timing_s`
- `pretrained_asr_warning`
- `pretrained_asr_error`

Frontend behavior:
- `SynchronizedCaptureTest.jsx` has a checkbox: `Run prompted pretrained ASR scoring`.
- The checkbox sends `enable_pretrained_asr=true` and the current `expected_phrase` only for the main upload attempt.
- Alpha sweeps remain fusion-only to avoid repeated faster-whisper calls and to keep aggregate summaries comparable.
- Prompted scoring panel compares:
  - CTC audio transcript
  - video transcript
  - fused transcript
  - pretrained ASR free/basic transcript
  - pretrained ASR target-aware assisted transcript
- Scoring normalization is frontend-only and does not alter backend model decoding or stored raw transcripts:
  - lowercase
  - remove punctuation
  - collapse whitespace
  - map `k9` and `k 9` to `k nine`
- Similarity is `max(0, 1 - CER)`.
- Best unbiased candidate is selected by lowest CER among CTC audio, video, fused, and pretrained ASR free/basic transcripts.
- Target-aware assisted output is shown in a separate assisted check area and cannot be the sole automatic best recognized attempt.
- The prompted scoring panel shows decode mode, decode options, target prompt, raw ASR transcripts, and overmatch risk warnings.
- The active UI visibly displays `Prompted ASR UI safety version: recorded-video-upload-20260429-01`; if this marker is missing, the browser is still running stale JSX.
- Row-level CSV/JSON exports now include pretrained-ASR decode metadata, raw transcripts, scored transcripts, assisted target similarity, overmatch risk, and best-unbiased fields.
- Aggregate alpha summary remains fusion-only; prompted ASR scores are row-level only.

Safety and scope:
- This is engineering speech-practice feedback, not medical diagnosis and not a clinical assessment.
- faster-whisper transcript output is not CTC-logit compatible with the `[1,150,28]` fusion contract.
- The current CTC audio branch, video branch, fused transcript logic, sweep/import/export tools, and diagnostics are preserved.

Manual browser test steps:
1. Start backend normally.
2. Open the backend-served UI at `http://localhost:8000/`.
3. Enter a target phrase such as `set blue by k nine now`.
4. Enable `Run prompted pretrained ASR scoring`.
5. Record synchronized WAV/WebM capture and upload once.
6. Confirm the existing backend response still shows CTC audio/video/fused fields.
7. Confirm the page shows `Prompted ASR UI safety version: recorded-video-upload-20260429-01`.
8. Confirm the prompted scoring panel shows separate `Pretrained ASR, free decode` and `Pretrained ASR, target-aware assisted` rows.
9. Export row-level CSV/JSON and confirm the new `pretrained_asr_*`, `best_unbiased_*`, and overmatch-risk fields are present.
10. Run a manual negative control by displaying one phrase while speaking a different phrase.
11. Confirm `best_unbiased_source` does not become target-aware ASR and that any high target-aware / low free-ASR mismatch shows the overmatch warning.

Validation completed:
- `py_compile` passed for `app/backend/services/pretrained_asr_fallback.py`, `app/backend/routes/inference_routes.py`, and `app/backend/tools/pretrained_asr_fallback_audit.py`.
- `import app.backend.main` succeeded; it loaded existing checkpoints but did not train or modify them.
- Direct helper smoke test on `C:\Users\shari\Downloads\voice_recorder_take1.wav` returned `at blue by k9 now`.
- Prompted scoring normalization converted `k9` to `k nine`, yielding CER `0.0909` and WER `0.1667` against `set blue by k nine now`.
- Target-aware helper smoke test on the same file with expected phrase `set blue by k nine now` returned `set blue by k nine now`, yielding CER `0.0000` and WER `0.0000`.
- Earlier basic vs target-aware comparison on the same file before dual-decode safety separation:
  - basic decode options: `beam_size=1`, `vad_filter=False`
  - basic transcript: `at blue by k9 now`
  - target-aware options: `language=en`, `beam_size=5`, `temperature=0.0`, `condition_on_previous_text=False`, `initial_prompt`, `hotwords`, `vad_filter=False`
  - target-aware transcript: `set blue by k nine now`
- After the negative-control safety fix, basic/free decode uses `language=en`, `beam_size=5`, `temperature=0.0`, `condition_on_previous_text=False`, `vad_filter=False`.
- Positive file smoke test on `voice_recorder_take1.wav` with expected `set blue by k nine now`:
  - free/basic transcript: `Add blue by K9 now.`
  - free/basic similarity: `0.8636`
  - target-aware assisted transcript: `set blue by k nine now`
  - target-aware assisted similarity: `1.0000`
  - overmatch risk: `false`
- Available-file negative control using `voice_say1.wav` with displayed expected phrase `set blue by k nine now`:
  - free/basic transcript: `Say Happy Repeatedly.`
  - free/basic similarity: `0.1818`
  - target-aware assisted transcript: `set blue by k nine now`
  - target-aware assisted similarity: `1.0000`
  - overmatch risk: `true`
- Re-run after UI cache-bust change:
  - `py_compile` passed for `app/backend/services/pretrained_asr_fallback.py` and `app/backend/routes/inference_routes.py`.
  - `import app.backend.main` passed.
  - Direct helper confirmed all required dual-decode backend fields are present.
  - Static frontend grep confirmed the active source contains `Pretrained ASR, free decode`, `Pretrained ASR, target-aware assisted`, `Best Unbiased Recognized Attempt`, the debug note for legacy compatibility fields, and the active UI cache marker.
- Vite is unavailable on PATH (`VITE_UNAVAILABLE`), so no Vite build was run.
- TRAINING NOT STARTED.

## 4) Vite scaffold caveat

A Vite scaffold is present but is not the active backend-served UI path:
- `app/frontend/index.html`
- `app/frontend/src/*`

Do not confuse Vite scaffold files with the current runtime entrypoint used at `http://localhost:8000/`.
Current backend-served prototype entrypoint is `app/index.html`.

## 5) Model contracts

Audio contract:
- Fixed window: `48,080` samples at `16 kHz` (~3.005s).

Video contract:
- Target frames: `75`.
- Grayscale mouth ROI.
- Spatial size: `64x64`.

Label space contract:
- blank = `0`
- a-z = `1..26`
- space = `27`
- total classes = `28`

## 6) 32-class audio-head issue (important)

Known behavior:
- Audio checkpoint can produce `32` classes instead of `28`.

Current shim behavior (in backend inference):
- Extra classes `[28..31]` are folded into blank index `0` via `logsumexp`.
- This preserves probability mass instead of dropping extra logits.

Operational note:
- Warning about audio class remap is expected.
- Do not remove this shim unless checkpoint/head contract is fully reconciled.

## 7) Fusion controls and formula

Controls:
- `alpha`
- `tau_a`
- `tau_v`
- `beta_a`
- `beta_v`

Fusion equation currently validated:

`z_fused = alpha * z_a_prime + (1 - alpha) * z_v_masked`

Interpretation:
- Higher `alpha` => more audio influence.
- Lower `alpha` => more video influence.

Current presets:
- Balanced/default: `alpha=0.5, tau_a=1.0, tau_v=1.0, beta_a=0.0, beta_v=0.0`
- Recommended / Video-heavy: `alpha=0.2, tau_a=1.0, tau_v=1.0, beta_a=0.0, beta_v=0.0`
- Audio-heavy: `alpha=0.8, tau_a=1.0, tau_v=1.0, beta_a=0.0, beta_v=0.0`

## 8) Manual sweep results (same-blob validated)

Same-blob rerun validation:
- WAV and WebM blob sizes remained identical across reruns in manual checks.
- This confirmed same input blobs were reused while only fusion params changed.

Clean fixed-window manual result:
- expected phrase: `set blue by k nine now`
- duration_ms: `2988`
- audio_duration_ms: `2901`
- wav_size_bytes: `278572`
- webm_size_bytes: `587455`
- audio_transcript: `b`
- video_transcript: `lay brlee a t ereg gain`

Earlier fixed-window manual result:
- alpha=0.5: transcript=`l b gon`, CER=`0.7727`, WER=`1.0000`
- alpha=0.2: transcript=`lay brle ere gaon`, CER=`0.7273`, WER=`1.0000`
- alpha=0.8: transcript=`bn`, CER=`0.9091`, WER=`1.0000`

Latest manual sweep result (2.8s-3.0s target window):
- expected phrase: `set blue by k nine now`
- duration_ms: `3002`
- audio_duration_ms: `2901`
- wav_size_bytes: `278572`
- webm_size_bytes: `623612`
- audio_sample_rate_hz: `48000`
- audio_num_samples: `139264`
- decoded_frame_count: `62`
- fps: `19.833333333333332`
- processed_frame_count: `62`
- detection_success_count: `62`
- fallback_count: `0`
- failed_detection_count: `0`
- timestamp_count: `62`
- usable_lip_frame_ratio: `1.0`
- detection_success_ratio: `1.0`
- audio_transcript: `thaio`
- video_transcript: `setc breiu eeit now`

Latest alpha sweep outputs:
- alpha=0.0: fused=`setc breiu eeit now`, CER=`0.5000`, WER=`0.8333`
- alpha=0.1: fused=`set breiu it now`, CER=`0.4545`, WER=`0.6667`
- alpha=0.2: fused=`set brei i now`, CER=`0.4545`, WER=`0.6667`
- alpha=0.3: fused=`set bei i now`, CER=`0.4545`, WER=`0.6667`
- alpha=0.4: fused=`e be now`, CER=`0.6364`, WER=`0.8333`
- alpha=0.5: fused=`now`, CER=`0.8636`, WER=`0.8333`

Recent three fresh-take coarse sweep outputs (cross-capture context):
- Take 1:
  - alpha=0.0: CER=`0.5909`, WER=`0.8333`
  - alpha=0.1: CER=`0.5909`, WER=`0.8333`
  - alpha=0.2: CER=`0.5909`, WER=`0.8333`
  - alpha=0.3: CER=`0.5909`, WER=`0.8333`
  - alpha=0.4: CER=`0.5455`, WER=`0.8333`
  - alpha=0.5: CER=`0.6818`, WER=`0.8333`
- Take 2:
  - alpha=0.0: CER=`0.5909`, WER=`0.8333`
  - alpha=0.1: CER=`0.5455`, WER=`0.8333`
  - alpha=0.2: CER=`0.5000`, WER=`0.8333`
  - alpha=0.3: CER=`0.5000`, WER=`0.8333`
  - alpha=0.4: CER=`0.5000`, WER=`0.8333`
  - alpha=0.5: CER=`0.7273`, WER=`0.8333`
- Take 3:
  - alpha=0.0: CER=`0.5000`, WER=`0.8333`
  - alpha=0.1: CER=`0.4545`, WER=`0.8333`
  - alpha=0.2: CER=`0.4091`, WER=`0.8333`
  - alpha=0.3: CER=`0.4091`, WER=`0.8333`
  - alpha=0.4: CER=`0.5000`, WER=`0.8333`
  - alpha=0.5: CER=`0.5909`, WER=`0.8333`

Latest aggregate browser validation (2-take aggregate export):
- aggregate export worked with `count=2` across all coarse-sweep alphas.
- example aggregate values:
  - alpha=0.0: count=`2`, mean_fused_CER=`0.4091`, mean_fused_WER=`0.7500`
  - alpha=0.1: count=`2`, mean_fused_CER=`0.4318`, mean_fused_WER=`0.7500`
  - alpha=0.2: count=`2`, mean_fused_CER=`0.4545`, mean_fused_WER=`0.8333`
  - alpha=0.3: count=`2`, mean_fused_CER=`0.4773`, mean_fused_WER=`0.9167`
  - alpha=0.4: count=`2`, mean_fused_CER=`0.4545`, mean_fused_WER=`0.8333`
  - alpha=0.5: count=`2`, mean_fused_CER=`0.6136`, mean_fused_WER=`0.8333`

Latest aggregate browser validation (5-take merged row-level logs):
- successful rows grouped: `30` across `6` alpha values.
- each coarse-sweep alpha has `count=5`.
- aggregate metrics:
  - alpha=0.0:
    - count=`5`
    - mean_fused_CER=`0.5000`
    - mean_fused_WER=`0.8000`
    - mean_audio_CER=`0.9091`
    - mean_video_CER=`0.5000`
  - alpha=0.1:
    - count=`5`
    - mean_fused_CER=`0.4909`
    - mean_fused_WER=`0.8000`
    - mean_audio_CER=`0.9091`
    - mean_video_CER=`0.5000`
  - alpha=0.2:
    - count=`5`
    - mean_fused_CER=`0.4818`
    - mean_fused_WER=`0.8333`
    - mean_audio_CER=`0.9091`
    - mean_video_CER=`0.5000`
  - alpha=0.3:
    - count=`5`
    - mean_fused_CER=`0.4909`
    - mean_fused_WER=`0.8667`
    - mean_audio_CER=`0.9091`
    - mean_video_CER=`0.5000`
  - alpha=0.4:
    - count=`5`
    - mean_fused_CER=`0.4909`
    - mean_fused_WER=`0.8333`
    - mean_audio_CER=`0.9091`
    - mean_video_CER=`0.5000`
  - alpha=0.5:
    - count=`5`
    - mean_fused_CER=`0.6455`
    - mean_fused_WER=`0.8333`
    - mean_audio_CER=`0.9091`
    - mean_video_CER=`0.5000`

## 9) Current interpretation

- Audio branch is very weak right now.
- Video branch is also poor, but currently stronger than audio branch.
- Audio-heavy settings are harmful in observed runs.
- Small audio contribution can help over pure video.
- 5-take merged aggregate currently shows best mean fused CER at `alpha=0.2`.
- 5-take merged aggregate shows best mean fused WER tie at `alpha=0.0` and `alpha=0.1`.
- WER remains coarse and tie-prone in this regime, so CER is currently the primary calibration signal.
- Provisional recommended evaluation preset is:
  - `alpha=0.2, tau_a=1.0, tau_v=1.0, beta_a=0.0, beta_v=0.0`
- `alpha=0.4` can be close but appears less stable across takes.
- `alpha=0.5` is consistently worse in recent fresh-take coarse sweeps and should not be demo default.
- `alpha=0.0-0.3` is currently the useful region for continued calibration sweeps.
- Exact best alpha can vary by capture/session; aggregate comparisons should be used across more runs.
- Current conclusion:
  - video carries most signal
  - small audio influence can help slightly
  - too much audio hurts
- This is not yet final calibration evidence, only current directional signal.
- Do not jump to retraining yet.

## 10) Recent frontend evaluation feature status

Recent implementation in active component `app/frontend/SynchronizedCaptureTest.jsx`:
- Automated same-blob alpha sweep.
- Default sweep alpha list: `0.0, 0.1, 0.2, 0.3, 0.4, 0.5`.
- Fine low-alpha sweep list: `0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35`.
- Optional custom comma-separated alpha list with validation (`0..1`, numeric, duplicate cleanup warning).
- Fixed sweep calibration values:
  - `tau_a=1.0`
  - `tau_v=1.0`
  - `beta_a=0.0`
  - `beta_v=0.0`
- Fusion preset labeling now explicitly marks alpha=0.2 as recommended:
  - `Recommended / Video-heavy (alpha=0.2)`
- Fusion controls now show a calibration note:
  - `Current 5-take aggregate suggests alpha=0.2 has the best mean CER. This is provisional and should be re-evaluated with more phrases/speakers.`
- Evaluation export:
  - CSV export.
  - JSON export.
- Cross-capture aggregate summary from in-memory session log:
  - groups successful rows by alpha
  - computes count, mean/min/max fused CER, mean fused WER
  - computes mean audio CER, mean video CER, and mean timing total_s
  - marks best alpha tie groups by mean fused CER/WER
- Row-level JSON import/merge for cross-session aggregate analysis:
  - `Import Evaluation JSON` accepts one or more row-level evaluation JSON files.
  - imported rows are merged into in-memory session log and marked (`source: "imported"`, `imported: true`).
  - duplicate suppression key:
    - `timestamp + alpha + expected_phrase + fused_transcript`
  - imported rows participate in:
    - row-level session table
    - row-level CSV/JSON export
    - aggregate table
    - aggregate CSV/JSON export
  - aggregate JSON import is explicitly rejected with message:
    - `This looks like an aggregate export, please import row-level evaluation JSON.`
  - import status panel reports:
    - files imported
    - rows added
    - rows skipped (duplicates/invalid)
    - file-level errors
- Aggregate export:
  - `Export Aggregate CSV`
  - `Export Aggregate JSON`
- Export rows now include capture/video diagnostics fields when available:
  - capture duration/audio duration/blob sizes/sample rate/sample count
  - decoded frame/fps/duration estimate/processed-detection-fallback-failed/timestamp counts
- Optional capture checkbox:
  - `Auto-stop at 3.0 seconds`.
- Alpha sweep summary is tie-aware:
  - reports best alpha(s) by CER and WER
  - shows transcript candidates for tied winners
  - does not imply the first tied alpha is uniquely best
- Aggregate panel explicitly states session scope:
  - aggregate numbers apply to current browser session only unless exported.

Active-entry concern status:
- Historical concern existed because a prior report looked at `app/frontend/index.html`.
- Active-path audit is resolved: active backend entrypoint is `app/index.html`, and the alpha sweep UI is in the active loaded component.
- Confirmed present in active backend-served `SynchronizedCaptureTest.jsx`:
  - `Run Alpha Sweep on Same Blobs`
  - `Export CSV`
  - `Export JSON`
  - `Auto-stop at 3.0 seconds`
  - fixed-window note: target `2.8-3.0` seconds
- Behavior checks from audit:
  - Same-blob sweep uses current `wavBlob`/`webmBlob`.
  - Backend `accepted_fusion_params` is used when present.
  - Capture start is guarded against overlapping upload/sweep execution.
  - Auto-stop timer cleanup appears safe on new start, manual stop, unmount, and effect cleanup.

## 11) Current risks and fragility

1. Entry-point confusion risk:
- Two frontend structures exist (backend-served + Vite scaffold).
- Wrong path assumptions can invalidate audit conclusions.

2. Untracked/no baseline risk:
- Current workspace shows top-level paths as untracked (`?? app/`, `?? research/`, etc.).
- This complicates diff-based change tracking and rollback confidence.

3. Fixed-window limit:
- Audio and video are normalized to short fixed windows.
- Longer speech behavior is not solved yet.

4. Recognition quality risk:
- Both branches are poor; fused quality remains poor.
- Current logs should be interpreted as calibration diagnostics, not product quality.

5. Frame-count sensitivity:
- Low decoded/usable frame counts can weaken video branch behavior.

6. Dependency/runtime tooling caveat:
- Vite build currently unavailable in this environment (`vite` command not found).
- Vite failure is not proof of backend-served runtime breakage.

7. Session-bound aggregate scope:
- Cross-capture aggregate summary is in-memory and browser-session scoped unless exported.

8. Import/merge data-quality risk:
- Imported row-level JSON must match expected row schema.
- Dedupe is intentionally simple and may not collapse all semantic duplicates when timestamps/transcripts differ.

## 12) Next recommended step (safest path)

Immediate next action:
1. Reconfirm active backend-served frontend path in live browser (`http://localhost:8000/`) if environment changed.
2. Run one clean synchronized capture in the 2.8s-3.0s range.
3. Run coarse sweep, then fine low-alpha sweep (and optional custom sweep around `0.1-0.3`) on same blobs.
4. Import at least one previously exported row-level evaluation JSON file and confirm merge behavior.
5. Confirm aggregate table updates after import and that best-alpha tie labels refresh.
6. Verify aggregate JSON import is rejected with the expected row-level-only error message.
7. Export row-level CSV/JSON and aggregate CSV/JSON for offline comparison.
8. Collect more phrase-level data across additional captures/speakers, or start focused investigation of model-quality bottlenecks in audio/video branches before changing model/training path.

Only after that:
- Decide whether to extend alpha grid.
- Decide whether to tune tau/beta.
- Decide whether to refine evaluation workflow.
- Decide whether to investigate deeper model-quality issues in audio/video branches.

## 13) Latest technical review status (2026-04-28)

Audit scope:
- Verified claimed alpha-sweep/frontend updates directly in:
  - `app/frontend/SynchronizedCaptureTest.jsx`
  - `app/index.html`
  - `app/frontend/App.jsx`
  - `docs/revoice_amac_current_handoff.md`
  - `docs/revoice_amac_change_log.md`

Audit classification:
- **Acceptable with caveats**.
- Claimed features are present in active frontend code:
  - tie-aware alpha sweep summary (CER/WER tie lists + transcript candidates)
  - coarse + fine low-alpha sweep actions
  - custom alpha list parsing/validation with duplicate warnings and invalid-input blocking
  - expanded evaluation export diagnostics columns
- Browser/mic/camera execution evidence is still missing.

Residual risks found in code review:
1. Tie detection currently uses strict epsilon (`EPS=1e-9`); near-ties outside epsilon are not grouped.
2. Custom-alpha duplicate cleanup keys on `toFixed(6)`; very close values may collapse as duplicates.
3. Export diagnostics fields are populated for newly appended rows; earlier rows may remain sparse.

Current gate:
- Do not start a new feature branch until manual browser validation completes on active backend-served UI (`http://localhost:8000/`).

## 14) Guardrails for future Codex/ChatGPT sessions

Before changing anything important:
1. Read this handoff file.
2. Verify active entrypoint (`app/index.html` vs Vite scaffold).
3. Verify current route contract (`/api/inference/multimodal/upload` and accepted fusion params).
4. Preserve:
- same-blob rerun behavior,
- diagnostics visibility,
- manual fusion controls,
- audio 32->28 remap shim.

After important changes:
- Update this file and `docs/revoice_amac_change_log.md` in the same task.

## 15) Audio Branch Model I/O Audit (2026-04-28)

Scope and constraints followed:
- Frontend behavior unchanged.
- Existing backend inference behavior unchanged.
- No checkpoint changes.
- No training or dependency upgrade.
- 32->28 fold shim preserved.

New local audit tool:
- `app/backend/tools/audio_branch_audit.py`

What the tool checks:
- Loads the same audio checkpoint path and model loader used by backend inference.
- Decodes WAV with backend decode utility:
  - `app/backend/services/media_decode.py` via `decode_wav_bytes_to_float32_mono(...)`.
- Applies the same audio preprocessing contract used in inference:
  - fixed output length `48080` samples.
- Runs audio-only forward pass.
- Applies the same class-compatibility shim:
  - folds logits classes `[28..]` into blank class `0`.
- Greedy CTC decodes transcripts with project vocabulary mapping.
- Emits per-file engineering diagnostics JSON.
- Provides lightweight discovery mode for local WAV and manifest candidates.

Commands run in this audit:
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/audio_branch_audit.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py --discover --discover-limit 8 --discover-max-depth 8 --discover-max-dirs 600`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py research/AMAC-Project1/data/raw_torgo/F/F01/Session1/wav_arrayMic/0001.wav --device cpu --json-out docs/audio_branch_audit_0001_no_expected.json`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py research/AMAC-Project1/data/raw_torgo/F/F01/Session1/wav_arrayMic/0001.wav --device cpu --expected-from-prompts --json-out docs/audio_branch_audit_0001_with_expected.json`

Environment caveat observed:
- `python app/backend/tools/audio_branch_audit.py research/AMAC-Project1/data/raw_torgo/F/F01/Session1/wav_arrayMic/0001.wav --device cpu`
- Result:
  - `ModuleNotFoundError: No module named 'transformers'`
- Interpretation:
  - full audit inference should be run with backend venv interpreter in this workspace.

Local discovery findings:
- WAV candidates found under:
  - `research/AMAC-Project1/data/raw_torgo/F/F01/Session1/wav_arrayMic/*.wav`
- Prompt/label text found for discovered WAV stems under:
  - `research/AMAC-Project1/data/raw_torgo/F/F01/Session1/prompts/*.txt`
- Manifest-like files found:
  - `research/AMAC-Project1/data/torgo_manifest.csv`
  - `research/AMAC-Project1/data/torgo_train_manifest.csv`
  - `research/AMAC-Project1/data/torgo_train_manifest_multimodal.csv`

Single-file audit snapshot (`0001.wav`):
- input WAV header:
  - 16 kHz, mono, 148800 frames (`9.3s`)
- decoded audio:
  - output sample rate `16000`
  - resampled `false`
  - no clipping at decode scale (`abs(sample) < 1.0`)
- preprocessing:
  - input samples `148800`
  - final sample count `48080`
  - operation `truncated`
- model logits:
  - before fold shape: `[1, 150, 32]`
  - after fold shape: `[1, 150, 28]`
  - undefined-class probability mass before fold is very low (mean `4.63e-06`)
- decoded transcript:
  - `say ahpeee repeatedly`
- expected text (from prompt file):
  - `[say Ah-P-Eee repeatedly]`
- single-sample metrics:
  - CER `0.08696`
  - WER `0.6000`
- expected warning present:
  - audio checkpoint class remap `32 -> 28` by fold-to-blank.

Audit interpretation against guiding questions:
1. Checkpoint output shapes:
   - valid for runtime after fold (`[1,150,28]`).
2. WAV decode/resample:
   - path appears consistent; decoded waveform stats are sane on tested file.
3. Pad/truncate contract:
   - enforced; output is exactly `48080` samples.
4. 32->28 fold behavior:
   - behaves as expected; warning is expected and should remain.
5. Audio-only transcript quality on local test WAV:
   - not obviously broken on tested TORGO sample.
6. Obvious preprocessing mismatch:
   - no direct contract bug found yet; however, preprocessing scale expansion is notable and should be compared across browser WAVs vs local dataset WAVs.

Training decision status:
- Not justified yet from this audit alone.
- Current evidence supports additional targeted diagnostics first (especially browser WAV vs TORGO WAV preprocessing/score comparison), not immediate retraining.

Next recommended step:
1. Run this script on a small, labeled TORGO subset (e.g., 10-30 files) to establish audio-only baseline CER/WER and stability.
2. Run the same script on exported browser WAV captures (with expected phrase text) to compare waveform stats and error profile against TORGO subset.
3. If browser-only degradation remains severe while TORGO subset is acceptable, prioritize preprocessing/runtime mismatch investigation before any training change.

## 16) Small TORGO subset audit + browser WAV export button (2026-04-28)

Scope and constraints followed:
- Used existing `app/backend/tools/audio_branch_audit.py` (no backend inference behavior change).
- No checkpoint changes.
- No training.
- No dependency upgrades.
- 32->28 audio fold shim remains unchanged.

Files inspected for this step:
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`
- `app/backend/tools/audio_branch_audit.py`
- `app/backend/inference.py`
- `app/backend/routes/inference_routes.py`
- `app/backend/services/media_decode.py`
- `research/AMAC-Project1/utils/multimodal_contracts.py`
- `app/frontend/SynchronizedCaptureTest.jsx`
- `app/index.html`
- `app/frontend/App.jsx`

Files modified:
- `app/frontend/SynchronizedCaptureTest.jsx`
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`
- `docs/audio_branch_audit_torgo_subset_20260428.json` (generated audit output)

Commands run:
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/audio_branch_audit.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py --device cpu --expected-from-prompts --json-out docs/audio_branch_audit_torgo_subset_20260428.json <20 prompt-labeled F01 Session1 wav paths>`
- `vite --version` -> `VITE_UNAVAILABLE` (no dependency install attempted)

Subset selection used:
- 20 prompt-labeled TORGO WAV files:
  - `research/AMAC-Project1/data/raw_torgo/F/F01/Session1/wav_arrayMic/0001.wav` through `0020.wav` where matching label files exist in:
  - `research/AMAC-Project1/data/raw_torgo/F/F01/Session1/prompts/*.txt`

TORGO subset audit result (`docs/audio_branch_audit_torgo_subset_20260428.json`):
- Files tested: `20`
- Success: `20`
- Failures: `0`
- Mean CER: `0.14647`
- Median CER: `0.00000`
- Mean WER: `0.28714`
- Median WER: `0.00000`
- 32->28 fold behavior:
  - before fold shape consistently `1x150x32`
  - after fold shape consistently `1x150x28`
  - fold warning is present and expected

Best transcript examples (CER/WER = 0):
- `0010.wav`: expected `up`, predicted `up`
- `0018.wav`: expected `no`, predicted `no`
- `0017.wav`: expected `double`, predicted `double`
- `0016.wav`: expected `swarm`, predicted `swarm`
- `0015.wav`: expected `air`, predicted `air`

Worst transcript examples:
- `0005.wav`: expected `relax your mouth in its normal position`, predicted `in`, CER `0.9487`, WER `0.8571`
- `0014.wav`: expected `he slowly takes a short walk in the open air each day`, predicted `he slowly takes a iacay`, CER `0.5660`, WER `0.6667`
- `0008.wav`: expected `except in the winter when the ooze or snow or ice prevents`, predicted `except ewein the o ro evnts`, CER `0.5517`, WER `0.8333`
- `0020.wav`: expected `usually minus several buttons`, predicted `usually minus erbutons`, CER `0.2414`, WER `0.5000`
- `0007.wav`: expected `tear as in tear up that paper`, predicted `tear as in tear up taer`, CER `0.2069`, WER `0.2857`

Failure interpretation:
- Formatting-related mismatches (spacing/hyphen tokenization effects): `3` rows (`0001.wav`, `0002.wav`, `0004.wav`).
- Remaining high-error cases are actual recognition failures on these samples (not just formatting).

Frontend addition for browser-audio comparison:
- Added diagnostics-panel download actions in active component:
  - `Download latest WAV` -> saves `sync_capture_latest.wav`
  - `Download latest WebM` -> saves `sync_capture_latest.webm`
- Capture/upload/sweep logic unchanged.

Exact command to audit a downloaded browser WAV:
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_branch_audit.py "C:\Users\shari\Downloads\sync_capture_latest.wav" --device cpu --expected-text "set blue by k nine now" --json-out docs/audio_branch_audit_browser_sync_capture_latest_20260428.json`

Training decision status after this subset run:
- Still **not justified** yet.
- Current evidence: checkpoint/audio branch is not fundamentally broken on known local TORGO samples; browser-vs-local mismatch still needs direct measurement.

What was not validated in this step:
- No live browser execution validation of the new download buttons.
- No claim that browser WAV performance is validated yet.

Next recommended step:
1. Capture several browser samples with known expected phrases.
2. Use `Download latest WAV` and run the exact audit command above for each sample.
3. Compare browser WAV metrics/diagnostics against this TORGO subset baseline before considering any training change.

## 17) Browser WAV vs TORGO subset comparison + preprocessing mismatch analysis (2026-04-28)

Scope and constraints followed:
- Analysis/tooling/docs only.
- No retraining.
- No checkpoint changes.
- No dependency upgrades.
- No backend inference behavior changes.
- 32->28 fold shim unchanged.

Files inspected:
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`
- `docs/audio_branch_audit_torgo_subset_20260428.json`
- `docs/audio_branch_audit_browser_sync_capture_latest_20260428.json`
- `app/backend/tools/audio_branch_audit.py`
- `app/backend/inference.py`
- `research/AMAC-Project1/utils/multimodal_contracts.py`
- `app/backend/services/media_decode.py`

Files modified/generated:
- `docs/audio_branch_browser_vs_torgo_analysis_20260428.json` (derived comparison artifact)
- `docs/audio_branch_browser_vs_torgo_analysis_20260428.md` (human-readable analysis)
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`

Comparison highlights:
- TORGO subset (`n=20`) reference:
  - mean CER `0.14647`
  - median CER `0.00000`
  - mean WER `0.28714`
- Browser WAV (`n=1`) audit:
  - transcript `wi` vs expected `set blue by k nine now`
  - CER `0.95455`, WER `1.0`
- Decoded waveform distribution:
  - browser RMS/std are low (about 5th percentile vs TORGO; RMS ~`0.178x` TORGO median)
  - browser decoded low-energy percent `0.78216` is above TORGO max `0.28999` (strong outlier)
- Preprocessed waveform distribution:
  - browser preprocessed RMS/std are not outliers
  - browser preprocessed min/max are extreme outliers (`-10.885/+10.841`) beyond TORGO extrema (`-7.389/+7.247`)
  - browser near-clipped percent after preprocessing is not high (`0.02117`)
- Contract checks:
  - browser logits before fold `[1,150,32]`, after fold `[1,150,28]`
  - fold behavior remains normal

Preprocessing-path finding:
- Both TORGO and browser paths use the same standardizer:
  - `standardize_audio_robust_valid_only(...)` from `research/AMAC-Project1/utils/multimodal_contracts.py`
  - used in audit tool and runtime inference.
- Standardizer behavior:
  - truncate first if too long
  - estimate stats from voiced-mask samples when sufficient
  - normalize
  - pad zeros after normalization if short
- Interpretation:
  - browser decoded audio appears sparse/quiet (high low-energy ratio), and robust normalization under that regime likely amplifies sample extremes.
  - padding occurs after normalization, so it does not drive normalization stats directly.

Current root-cause ranking (evidence-based):
1. Capture volume/speech timing/silence issue (most likely).
2. Preprocessing sensitivity under sparse/low-energy browser input (contributing).
3. Phrase/domain mismatch (less likely primary).
4. Checkpoint weakness alone (less likely primary, given TORGO subset behavior).

Training decision status:
- Still **not justified**.

Next safest experiment:
1. Collect 5-10 browser WAV captures with fixed phrase and tighter capture protocol (consistent mic distance, prompt speech onset).
2. Audit each file with `audio_branch_audit.py`.
3. Re-run the same TORGO-vs-browser distribution comparison to confirm whether low-energy outlier behavior is persistent before proposing any runtime preprocessing change.

## 18) Offline browser-audio preprocessing ablation (2026-04-28)

Scope and constraints followed:
- Offline tooling only.
- No retraining.
- No checkpoint changes.
- No dependency upgrades.
- No backend runtime inference behavior changes.
- 32->28 fold shim preserved.

New tool added:
- `app/backend/tools/audio_preprocess_ablation.py`

Purpose:
- Run controlled offline preprocessing variants against browser WAV captures while keeping runtime code unchanged.
- Compare variant-level audio-only transcript quality (CER/WER) and preprocessing stats.

Commands run:
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/audio_preprocess_ablation.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_preprocess_ablation.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/audio_preprocess_ablation.py --device cpu --json-out docs/audio_preprocess_ablation_browser_20260428.json --md-out docs/audio_preprocess_ablation_browser_20260428.md`

Browser files requested/found:
- requested:
  - `C:\Users\shari\Downloads\take1.wav`
  - `C:\Users\shari\Downloads\take2.wav`
  - `C:\Users\shari\Downloads\take3.wav`
  - `C:\Users\shari\Downloads\take4.wav`
  - `C:\Users\shari\Downloads\take5.wav`
- found:
  - `take1.wav`, `take3.wav`, `take4.wav`, `take5.wav`
- missing:
  - `take2.wav`

Expected transcript used:
- `set blue by k nine now`

Variants tested:
1. `current_runtime`
2. `no_standardization`
3. `simple_global_zscore`
4. `rms_gain_0.03_then_runtime`
5. `rms_gain_0.05_then_runtime`
6. `rms_gain_0.07_then_runtime`
7. `peak_normalize_then_runtime`
8. `trim_leading_silence_0.001_then_runtime`
9. `trim_leading_silence_0.003_then_runtime`
10. `trim_leading_silence_0.005_then_runtime`
11. `voiced_segment_centering_then_runtime`

Result summary:
- rows total: `44` (`4` files x `11` variants), failed rows: `0`
- baseline `current_runtime`:
  - mean CER: `0.9318`
  - mean WER: `1.0000`
- best by mean CER:
  - `trim_leading_silence_0.005_then_runtime`
  - mean CER: `0.8523`
  - mean WER: `1.0000`
- best by mean WER:
  - tie across all variants at `1.0000`
- material improvement gate in tool:
  - threshold: absolute delta `>= 0.1`
  - result: `False` (no variant met material-improvement threshold)

Per-file best CER winners:
- `take1.wav` -> `trim_leading_silence_0.005_then_runtime` (CER `0.8182`, transcript `bubec`)
- `take3.wav` -> `trim_leading_silence_0.001_then_runtime` (CER `0.8636`, transcript `gueo`)
- `take4.wav` -> `no_standardization` (CER `0.8636`, transcript `sini`)
- `take5.wav` -> `trim_leading_silence_0.005_then_runtime` (CER `0.8182`, transcript `ubinig`)

Interpretation:
- Some variants reduce CER slightly versus `current_runtime`, but WER remains `1.0` for every variant and file.
- Transcript outputs remain short/non-matching fragments.
- Offline preprocessing tweaks did not produce a meaningful recognition recovery on this browser set.

Runtime-change gate:
- A runtime preprocessing change is **not yet justified** from this ablation alone.
- If testing proceeds, use a controlled runtime A/B experiment only after collecting a larger browser set.

Training decision:
- Training is still **not justified**.

Artifacts produced:
- `docs/audio_preprocess_ablation_browser_20260428.json`
- `docs/audio_preprocess_ablation_browser_20260428.md`

Next recommended action:
1. Gather at least 10-20 browser WAV captures with strict prompt timing and reduced leading silence variance.
2. Re-run this ablation on that larger set.
3. If one variant repeatedly improves both CER and at least some WER, propose a small controlled runtime A/B patch (separate task).

## 19) Frontend browser-audio quality diagnostics and warnings (2026-04-28)

Scope and constraints followed:
- Frontend-only update in active component.
- No backend inference behavior changes.
- No checkpoint changes.
- No retraining.
- No dependency upgrades.
- 32->28 shim unchanged.

Files inspected:
- `app/index.html`
- `app/frontend/App.jsx`
- `app/frontend/SynchronizedCaptureTest.jsx`
- `docs/audio_branch_browser_vs_torgo_analysis_20260428.md`
- `docs/audio_preprocess_ablation_browser_20260428.md`

File modified:
- `app/frontend/SynchronizedCaptureTest.jsx`

Why this was added:
- Current evidence shows browser WAVs are much quieter/sparser than TORGO reference:
  - browser decoded RMS commonly around `0.015-0.018` (and one sample at `0.01068`)
  - browser decoded low-energy commonly around `0.76-0.80`
  - TORGO median decoded RMS around `0.07209`
  - TORGO max low-energy about `0.28999`
- Offline preprocessing ablation gave only limited CER movement and no WER recovery, so capture-quality visibility is the safer next step.

New browser-side audio quality stats (computed after WAV blob build):
- `duration_seconds`
- `sample_rate_hz`
- `num_samples`
- `min`
- `max`
- `mean`
- `RMS`
- `peak_abs`
- `low_energy_percent` using threshold `abs(sample) <= 0.001`
- `near_clipping_percent` using threshold `abs(sample) >= 0.98`

Status badge added:
- Near WAV/WebM size text:
  - `Good`
  - `Quiet`
  - `Too much silence`
  - `Clipping risk`
  - `No audio` (fallback)

Warnings added (exact thresholds/messages):
- If `RMS < 0.03`:
  - `Audio is very quiet compared with the TORGO baseline; move closer or increase mic gain.`
- If `low_energy_percent > 0.50`:
  - `Audio contains too much silence/low-energy content; start speaking immediately and keep speech active through the 3s window.`
- If `peak_abs < 0.1`:
  - `Audio peak is low; microphone input may be too quiet.`
- If `near_clipping_percent > 0.01`:
  - `Audio may be clipping; reduce mic gain or speak slightly softer.`

Recommendation note shown in diagnostics:
- `Target browser WAV RMS closer to ~0.05-0.07 and low-energy percentage below ~0.30 based on TORGO comparison.`

Log/export impact:
- New fields are now attached to local evaluation log rows going forward:
  - `audio_pcm_duration_s`
  - `audio_pcm_min`
  - `audio_pcm_max`
  - `audio_pcm_mean`
  - `audio_pcm_rms`
  - `audio_pcm_peak_abs`
  - `audio_pcm_low_energy_threshold`
  - `audio_pcm_low_energy_percent`
  - `audio_pcm_near_clipping_threshold`
  - `audio_pcm_near_clipping_percent`
  - `audio_quality_status`
  - `audio_quality_warnings`
- Row-level CSV export now includes these columns.
- Row-level JSON export includes these fields automatically via row objects.

Preserved behavior:
- Manual upload path unchanged.
- Coarse/fine/custom sweeps unchanged.
- Import/export flow unchanged.
- Aggregate summary unchanged.
- Auto-stop unchanged.
- `Download latest WAV/WebM` unchanged.
- Upload payload and backend upload diagnostics unchanged.

Training decision:
- Still **not justified**.


## 20) Raw mic constraints + audio activity timeline diagnostics (2026-04-28)

Scope and constraints followed:
- Frontend-only update on active path.
- No backend inference behavior changes.
- No checkpoint changes.
- No retraining.
- No dependency upgrades.
- Existing audio quality diagnostics preserved.
- Existing synchronized capture/upload/sweep/import/export/aggregate/download behavior preserved.

Files inspected:
- `app/index.html`
- `app/frontend/App.jsx`
- `app/frontend/SynchronizedCaptureTest.jsx`
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`

File modified:
- `app/frontend/SynchronizedCaptureTest.jsx`

Why this was added:
- Browser captures remain weak despite louder/continuous speaking attempts.
- Evidence still shows sparse/low-energy browser PCM relative to TORGO.
- Needed capture-path diagnostics to isolate browser audio processing/gating effects before any model-side change.

New UI control:
- `Audio capture mode` selector near synchronized capture settings:
  - `Browser default`
  - `Raw mic / no processing`

Raw mode constraint request:
- `echoCancellation: false`
- `noiseSuppression: false`
- `autoGainControl: false`
- `channelCount: 1`

Compatibility behavior:
- If raw-mode request fails, capture falls back to browser-default audio constraints instead of breaking capture.
- Fallback reason is recorded and shown in local diagnostics.

Track settings diagnostics (from `MediaStreamTrack.getSettings()`):
- displayed and logged:
  - `audio_track_echo_cancellation`
  - `audio_track_noise_suppression`
  - `audio_track_auto_gain_control`
  - `audio_track_sample_rate`
  - `audio_track_channel_count`
- `deviceId` is shown only as masked suffix (`audio_track_device_id_masked`), not full identifier.

New activity timeline diagnostics:
- Browser PCM is split into `10` equal bins.
- Per bin metrics:
  - `RMS`
  - `peak_abs`
  - `low_energy_percent`
- Summary fields computed and logged:
  - `active_bin_count` (active if bin RMS `>= 0.01`)
  - `max_bin_rms`
  - `min_bin_rms`
  - `first_active_bin`
  - `last_active_bin`

New activity warnings:
- If `active_bin_count <= 3`:
  - `Speech energy appears concentrated in only a small part of the capture window.`
- If most bins still show high low-energy ratio:
  - `Browser audio processing may be gating or suppressing speech; try Raw mic / no processing mode.`

Logging/export updates (row-level, going forward):
- Added fields:
  - `audio_capture_mode_requested`
  - `audio_capture_mode_effective`
  - `audio_capture_fallback_reason`
  - `audio_track_echo_cancellation`
  - `audio_track_noise_suppression`
  - `audio_track_auto_gain_control`
  - `audio_track_sample_rate`
  - `audio_track_channel_count`
  - `audio_track_device_id_masked`
  - `active_bin_count`
  - `max_bin_rms`
  - `min_bin_rms`
  - `first_active_bin`
  - `last_active_bin`
  - `audio_activity_warnings`
- Included in:
  - in-memory evaluation rows
  - row-level CSV export
  - row-level JSON export

Current interpretation:
- This is a capture-path observability upgrade, not a model/preprocessing fix.
- Training remains **not justified** at this stage.

## 21) Warning refinement + mode comparison guidance (2026-04-28)

Scope and constraints followed:
- Frontend/docs-only.
- No retraining.
- No checkpoint changes.
- No backend inference behavior changes.
- Both Browser default and Raw mic modes preserved.
- Existing diagnostics/timeline/exports/sweeps/import-export preserved.

Manual browser validation context supplied by operator:
- Browser default (`audio_capture_mode_effective=browser_default`):
  - `echoCancellation=true`, `noiseSuppression=true`, `autoGainControl=true`
  - `channelCount=1`
  - duration `2.8160s`
  - RMS `0.014540`
  - peak_abs `0.258079`
  - low_energy_percent `0.728094`
  - active_bin_count `6`, first_active_bin `1`, last_active_bin `10`
- Raw mic / no processing (`audio_capture_mode_effective=raw_mic_no_processing`):
  - `echoCancellation=false`, `noiseSuppression=false`, `autoGainControl=false`
  - requested `channelCount=1`, actual `channelCount=2`
  - duration `2.5600s`
  - RMS `0.006711`
  - peak_abs `0.121248`
  - low_energy_percent `0.758293`
  - active_bin_count `0`, first/last active bin `n/a`

Result interpretation:
- Raw mic mode was worse on this device in the supplied validation.
- Browser default is currently the recommended mode for this machine.
- Raw mode remains useful as a diagnostic option, but is not assumed to be better.

UI/logic refinements added:
1. Activity warning logic:
   - if `active_bin_count === 0`:
     - `No activity bin reached the speech-energy threshold; microphone signal may be too weak, suppressed, or incorrectly captured.`
   - if `active_bin_count > 0` and `<= 3`:
     - `Speech energy appears concentrated in only a small part of the capture window.`
2. Mode-aware suppression/gating suggestion:
   - only suggests trying raw mode when current mode is Browser default.
   - if already in raw mode:
     - `Raw mic mode did not guarantee stronger signal. Compare against Browser default for this device.`
3. Mode guidance note near selector:
   - `On this machine, Browser default currently produced stronger audio than Raw mic mode. Raw mode is diagnostic, not automatically better.`
4. Channel mismatch note:
   - if actual track `channelCount` differs from requested:
   - `Browser returned channelCount={actual}; requested channelCount={requested}.`

Current recommendation:
- Use `Browser default` on this machine unless future repeated tests show raw mode improvement.

Training decision:
- Still **not justified**.

## 22) Local microphone recording + audit tool (2026-04-28)

Scope and constraints followed:
- Local tooling/docs only.
- No retraining.
- No checkpoint changes.
- No backend inference behavior changes.
- No dependency upgrades.
- Existing browser tools preserved.

New tool:
- `app/backend/tools/local_mic_audio_audit.py`

Purpose:
- Capture microphone WAV outside browser and run the same audio-branch audit inference path.
- Isolate browser-capture pipeline issues vs non-browser local mic capture behavior.

Recorder dependency availability in backend venv:
- `sounddevice`: available
- `pyaudio`: not available

Capabilities:
- `--duration` (default `3.005`)
- `--sample-rate` (default `48000`; use `<=0` for device default)
- `--device` (index or name for sounddevice)
- `--list-devices`
- `--expected-text`
- `--json-out`
- `--wav-out` (default `docs/local_mic_capture_latest.wav`)
- `--audit-only <existing_wav_path>`
- `--torch-device` (default `cpu`)

Audit path parity:
- Reuses `audio_branch_audit` runtime path for:
  - WAV decode/resample
  - audio preprocessing to `48080`
  - audio model forward
  - 32->28 fold shim
  - greedy CTC decode
  - CER/WER when expected text provided

Commands run:
- `.\app\backend\venv\Scripts\python.exe -c "import importlib.util; print('sounddevice', bool(importlib.util.find_spec('sounddevice'))); print('pyaudio', bool(importlib.util.find_spec('pyaudio')))"` -> `sounddevice True`, `pyaudio False`
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/local_mic_audio_audit.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/local_mic_audio_audit.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/local_mic_audio_audit.py --list-devices`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/local_mic_audio_audit.py --audit-only "C:\Users\shari\Downloads\sync_capture_latest.wav" --expected-text "set blue by k nine now" --json-out docs/local_mic_audio_audit_sync_capture_latest_20260428.json`

Observed `--audit-only` result for `sync_capture_latest.wav`:
- transcript: `wi`
- CER: `0.9545`
- WER: `1.0`
- decoded RMS: `0.012817`
- decoded low-energy percent: `0.78216`
- 32->28 fold warning present (expected)

How this isolates browser vs non-browser capture:
- If local mic capture outside browser yields substantially stronger decoded RMS/lower low-energy and better transcript metrics than browser WAV for the same phrase, browser capture pipeline is the likely bottleneck.
- If local mic capture is similarly weak, issue is more likely mic/device/room/speech-domain mismatch rather than browser-only processing.

Manual recording validation status:
- Device enumeration succeeded via `--list-devices`.
- Actual scripted recording was not executed in this run; manual local recording test is still required.

Exact recommended manual commands:
- Phrase: `set blue by k nine now`
  - `.\app\backend\venv\Scripts\python.exe app/backend/tools/local_mic_audio_audit.py --duration 3.005 --sample-rate 48000 --expected-text "set blue by k nine now" --wav-out docs/local_mic_capture_set_blue_20260428.wav --json-out docs/local_mic_audio_audit_set_blue_20260428.json --torch-device cpu`
- Phrase: `say ah p eee repeatedly`
  - `.\app\backend\venv\Scripts\python.exe app/backend/tools/local_mic_audio_audit.py --duration 3.005 --sample-rate 48000 --expected-text "say ah p eee repeatedly" --wav-out docs/local_mic_capture_say_ah_peee_20260428.wav --json-out docs/local_mic_audio_audit_say_ah_peee_20260428.json --torch-device cpu`

Training decision:
- Still **not justified**.

Next recommended step:
1. Record 5-10 local non-browser mic takes with this tool for each target phrase.
2. Compare local mic JSON outputs against browser WAV audits on decoded RMS, low-energy percent, transcript, CER/WER.
3. Use this comparison to decide whether to focus next on browser capture pipeline changes or mic/device-level capture conditions.

## 23) Audio training-readiness audit for domain adaptation (2026-04-28)

Scope and constraints followed:
- Audit/planning only.
- No training run.
- No checkpoint edits.
- No backend inference behavior changes.
- No dependency upgrades.

Files inspected:
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`
- `docs/audio_training_readiness_audit_20260428.md` (new report)
- `app/backend/inference.py`
- `app/backend/tools/audio_branch_audit.py`
- `app/backend/tools/audio_preprocess_ablation.py`
- `app/backend/tools/local_mic_audio_audit.py`
- `research/AMAC-Project1/train_audio.py`
- `research/AMAC-Project1/training/train_audio.py`
- `research/AMAC-Project1/training/finetune_personal.py`
- `research/AMAC-Project1/utils/audio_model.py`
- `research/AMAC-Project1/utils/audio_dataset.py`
- `research/AMAC-Project1/models/audio_model.py`
- `research/AMAC-Project1/prep_torgo.py`
- `research/AMAC-Project1/data/text_process.py`
- `research/AMAC-Project1/data/dataset.py`
- `research/AMAC-Project1/data/collate.py`
- `research/AMAC-Project1/PLAN.md`

Additional lightweight inspections run:
- manifest column/row summary for:
  - `data/torgo_manifest.csv` (`17254` rows)
  - `data/torgo_train_manifest.csv` (`9181` rows)
  - `data/torgo_train_manifest_multimodal.csv` (`9181` rows)
  - `data/splits/train.csv` (`7344` rows)
  - `data/splits/test.csv` (`1837` rows)
  - `data/s1/grid_manifest.csv` (`1000` rows)
- checkpoint shape inspection for:
  - `research/AMAC-Project1/models/audio_model_full.pt`
  - LM head confirmed `[32,768]` (+ bias `[32]`)

Readiness findings:
- Most likely source script for current audio checkpoint is `research/AMAC-Project1/train_audio.py` (Wav2Vec2 path, writes `audio_model_full.pt`).
- Runtime contract is 28 classes, but current checkpoint head is 32 classes.
- Runtime compatibility shim remains required and expected:
  - folds classes `[28..31]` into blank index `0` using log-sum-exp.
- No dedicated audio fine-tune script exists yet; available "finetune" script is video-only.
- Multiple manifest schemas coexist (non-unified), and audio training/eval workflow is not yet standardized for live domain adaptation.
- Existing primary audio training script does not include explicit dev CER/WER loop.

Current training decision:
- **Do not train yet.**

Why:
- Audio checkpoint is not broken, but live domain mismatch remains significant.
- Dataset schema/splits/eval gates for safe adaptation are not yet unified.
- Immediate fine-tuning would carry high risk of unstable conclusions and forgetting without controlled holdout evaluation.

Safe gate before any future fine-tune:
1. Build a unified live-data manifest schema aligned to 28-class normalization.
2. Create deterministic train/dev/eval splits with source/session tagging.
3. Establish baseline metrics on TORGO subset + live holdout using existing audit tools.
4. Define objective acceptance criteria (live gain + TORGO regression tolerance) before weight updates.

Recommended next Codex task:
- Implement live-data manifest unification + split-generation utility (no training), with strict transcript/token integrity checks and reproducible split output files.

## 24) Live audio manifest preparation utility (2026-04-29)

Scope and constraints followed:
- Tooling/docs only.
- No training run.
- No checkpoint edits.
- No backend inference behavior changes.
- No dependency upgrades.
- 32->28 fold shim untouched.

New tool:
- `app/backend/tools/live_audio_manifest_tool.py`

Purpose:
- Prepare live-audio dataset manifests before any future domain adaptation work.
- Normalize transcripts to runtime 28-class text vocabulary (`a-z` plus space).
- Validate WAV paths and transcript fields.
- Generate deterministic `train.csv`, `dev.csv`, and `eval.csv` splits.

CLI usage summary:
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --init-live-audio-dirs`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --make-manifest-from-csv <csv> --manifest-out <path>`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --validate-only <manifest.csv>`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --split-manifest <manifest.csv> --train-ratio 0.8 --dev-ratio 0.1 --eval-ratio 0.1 --seed 1337`

Directory structure:
- `data/live_audio/`
- `data/live_audio/raw/`
- `data/live_audio/manifests/`
- `data/live_audio/splits/`

Manifest schema:
- input CSV requires `wav_path,text,source,phrase_id`
- output manifest writes `id,wav_path,text,normalized_text,source,phrase_id,speaker_tag,capture_date,notes`
- default `speaker_tag` is `user_primary`
- missing `capture_date` defaults to current local date

Validation behavior:
- checks required columns
- checks WAV file existence
- checks non-empty raw text
- checks `normalized_text` contains only lowercase `a-z` and spaces
- reports duplicate `id` and duplicate resolved `wav_path`
- `--validate-only` prints summary only and writes no files

Split behavior:
- deterministic shuffle via `--seed`
- writes `data/live_audio/splits/train.csv`, `dev.csv`, and `eval.csv`
- normalizes supplied split ratios
- ensures eval receives at least one row when the manifest has at least one row

Commands run:
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/live_audio_manifest_tool.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --init-live-audio-dirs`

Training decision:
- No training executed.

## 25) Live audio manifest validation + baseline audit (2026-04-29)

Scope and constraints followed:
- Tooling/docs/evaluation only.
- No training run.
- No checkpoint edits.
- No backend inference behavior changes.
- No dependency upgrades.
- 32->28 fold shim untouched.

Files inspected:
- `docs/`
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`
- `docs/audio_training_readiness_audit_20260428.md`
- `app/backend/tools/live_audio_manifest_tool.py`
- `app/backend/tools/audio_branch_audit.py`
- `app/backend/tools/local_mic_audio_audit.py`

Files modified/created:
- `app/backend/tools/live_audio_manifest_tool.py`
- `data/live_audio/example_input.csv`
- `data/live_audio/manifests/example_manifest.csv`
- `data/live_audio/splits/train.csv`
- `data/live_audio/splits/dev.csv`
- `data/live_audio/splits/eval.csv`
- `data/live_audio/manifests/baseline_audit_20260429_003434.json`
- `docs/live_audio_dataset_plan_20260428.md`
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`

Example input used:
- `data/live_audio/example_input.csv`
- four real local mic WAVs from `docs/local_mic_capture_set_blue*.wav`
- text: `set blue by k nine now`
- source: `local_mic`
- phrase_id: `set_blue_by_k_nine_now`

Manifest schema now documented:
- input CSV requires `wav_path,text,source,phrase_id`
- generated manifest writes `id,wav_path,text,normalized_text,source,phrase_id,speaker_tag,capture_date,notes`
- optional input fields can include `id,speaker_tag,capture_date,notes`

Normalization rules:
- lowercase text
- replace non-`a-z` runs with spaces
- collapse repeated whitespace
- trim whitespace
- validate `normalized_text` against runtime 28-class text vocabulary (`a-z` plus space)

CLI validation commands run:
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/live_audio_manifest_tool.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --init-live-audio-dirs`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --make-manifest-from-csv data/live_audio/example_input.csv --manifest-out data/live_audio/manifests/example_manifest.csv`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --validate-only data/live_audio/manifests/example_manifest.csv`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --split-manifest data/live_audio/manifests/example_manifest.csv --train-ratio 0.5 --dev-ratio 0.25 --eval-ratio 0.25 --seed 1337`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/live_audio_manifest_tool.py --baseline-audit data/live_audio/manifests/example_manifest.csv --limit 4`

Validation results:
- manifest row_count: `4`
- valid: `True`
- error_count: `0`
- warning_count: `0`
- duplicate_id_count: `0`
- duplicate_wav_path_count: `0`

Split results:
- ratios used for tiny example: train `0.5`, dev `0.25`, eval `0.25`
- seed: `1337`
- train rows: `2`
- dev rows: `1`
- eval rows: `1`
- manifest_count: `4`
- split_count: `4`
- diff_count: `0`
- eval not empty: `True`

Baseline audit support added:
- new CLI action: `--baseline-audit <manifest.csv>`
- optional row cap: `--limit N`
- reuses existing `audio_branch_audit` logic with manifest `text` as expected transcript
- writes `data/live_audio/manifests/baseline_audit_*.json`
- summary includes mean CER, mean WER, by-source metrics, and by-phrase metrics

Baseline audit result on example manifest:
- JSON: `data/live_audio/manifests/baseline_audit_20260429_003434.json`
- row_count: `4`
- success_count: `4`
- failed_count: `0`
- mean CER: `0.9659090909090909`
- mean WER: `1.0`
- by `source=local_mic`: mean CER `0.9659090909090909`, mean WER `1.0`
- by `phrase_id=set_blue_by_k_nine_now`: mean CER `0.9659090909090909`, mean WER `1.0`
- observed transcripts: `carly`, empty, empty, `i`

Dataset plan created:
- `docs/live_audio_dataset_plan_20260428.md`
- includes dataset structure, manifest schema, split strategy, normalization rules, baseline workflow, exact commands, future fine-tuning connection, and explicit **TRAINING NOT STARTED** status.

Future fine-tuning connection:
- This workflow creates the manifest/split/baseline gate required before domain adaptation.
- Future fine-tuning still requires a larger held-out live set, objective acceptance criteria, TORGO regression checks, and a new checkpoint output path.
- Current checkpoint must remain immutable.

Training decision:
- **TRAINING NOT STARTED**.
- No training executed in this validation pass.

## 26) Pretrained ASR fallback audit/prototype (2026-04-29)

Scope and constraints followed:
- Local engineering audit/prototype only.
- No audio upload.
- No external API calls.
- No dependency installation.
- No model download.
- No training run.
- No checkpoint edits.
- No backend inference behavior changes.
- Current CTC audio branch, video branch, fusion pipeline, sweep/import/export tools, and 32->28 fold shim were not changed.

Files inspected:
- `docs/`
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`
- `docs/audio_training_readiness_audit_20260428.md`
- `docs/live_audio_dataset_plan_20260428.md`
- `app/backend/inference.py`
- `app/backend/tools/audio_branch_audit.py`
- `app/backend/tools/audio_preprocess_ablation.py`
- `app/backend/tools/local_mic_audio_audit.py`
- `app/backend/tools/live_audio_manifest_tool.py`

Files modified/created:
- `app/backend/tools/pretrained_asr_fallback_audit.py`
- `docs/pretrained_asr_fallback_audit_20260429.md`
- `docs/pretrained_asr_fallback_availability_20260429.json`
- `docs/revoice_amac_current_handoff.md`
- `docs/revoice_amac_change_log.md`

Package availability in backend venv:
- `whisper`: unavailable
- `transformers`: available, version `5.6.2`
- `torch`: available, version `2.10.0+cpu`
- `torchaudio`: available, version `2.10.0+cpu`
- `faster_whisper`: unavailable

Local/cache model findings:
- OpenAI Whisper cache checked at `C:\Users\shari\.cache\whisper`; no cached OpenAI Whisper `.pt` models found.
- Hugging Face cache checked at `C:\Users\shari\.cache\huggingface\hub`.
- `facebook/wav2vec2-base` cache exists, but cached snapshot is not runnable as a generic ASR fallback:
  - architecture `Wav2Vec2ForPreTraining`
  - no tokenizer/feature-extractor files in cached snapshot.
- Cached Systran faster-whisper snapshots exist:
  - `Systran/faster-whisper-base`
  - `Systran/faster-whisper-medium.en`
  - `Systran/faster-whisper-small.en`
  - `Systran/faster-whisper-tiny`
  - `Systran/faster-whisper-tiny.en`
- These Systran snapshots include local model files, but cannot run because `faster_whisper` is not installed.

New standalone tool:
- `app/backend/tools/pretrained_asr_fallback_audit.py`

Tool behavior:
- reports package and cache availability via `--availability-only`
- accepts one or more WAV paths
- accepts optional `--expected-text`
- default is no download
- `--allow-download` exists but was not used
- safe backend order:
  1. OpenAI Whisper package if installed and model cached
  2. Transformers ASR pipeline if installed and local runnable ASR snapshot exists
  3. faster-whisper if installed and local Systran snapshot exists
- emits transcript, normalized transcript, CER/WER, runtime, backend/model, cache/local status, or explicit unavailable/error rows
- writes JSON via `--json-out`

Commands run:
- backend venv inline import availability probe for `whisper`, `transformers`, `torch`, `torchaudio`, `faster_whisper`
- local cache scans for OpenAI Whisper, Hugging Face hub, and Torch cache
- target WAV existence check for:
  - `C:\Users\shari\Downloads\voice_recorder_take1.wav`
  - `C:\Users\shari\Downloads\voice_recorder_say_ah_peee.wav`
  - `C:\Users\shari\Downloads\voice_say1.wav`
  - `C:\Users\shari\Downloads\voice_say2.wav`
  - `C:\Users\shari\Downloads\voice_say3.wav`
  - `C:\Users\shari\Downloads\sync_capture_latest.wav`
- `.\app\backend\venv\Scripts\python.exe -m py_compile app/backend/tools/pretrained_asr_fallback_audit.py`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/pretrained_asr_fallback_audit.py --help`
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/pretrained_asr_fallback_audit.py --availability-only --json-out docs/pretrained_asr_fallback_availability_20260429.json`

Test WAV status:
- all requested test WAV paths exist.
- no pretrained-ASR transcription was run because no local pretrained ASR backend/model combination is runnable right now.

Current conclusion:
- Pretrained ASR fallback does **not** work locally yet in the current backend venv.
- Closest path is likely installing `faster_whisper`, because Systran model snapshots are already cached locally.
- No integration is recommended until a local backend runs and is benchmarked.

Important compatibility note:
- Whisper/faster-whisper/transformers ASR transcript output is not a direct replacement for current CTC logits `[1,150,28]`.
- Any future integration should be transcript-level fallback/side output behind a feature flag, not a replacement for calibrated CTC fusion.

Training decision:
- Training is still not started.
- Pretrained ASR fallback may reduce short-term transcript pain if enabled later, but it does not eliminate the possible need for future CTC-compatible domain adaptation.

## 27) faster-whisper install + cached ASR fallback test (2026-04-29)

Scope and constraints followed:
- Installed only the requested `faster-whisper` package into the backend venv.
- No checkpoint edits.
- No retraining.
- No backend inference behavior changes.
- No model downloads requested.
- Existing CTC audio branch, video/fusion pipeline, evaluation sweep/import/export tools, and manifest tooling remain unchanged.

Install command run:
- `.\app\backend\venv\Scripts\python.exe -m pip install faster-whisper --upgrade-strategy only-if-needed`

Package result:
- installed `faster-whisper==1.2.1`
- pip also installed required runtime dependencies:
  - `av==17.0.1`
  - `ctranslate2==4.7.1`
  - `onnxruntime==1.25.1`
  - `protobuf==7.34.1`
- existing dependencies were reused where already present.
- `.\app\backend\venv\Scripts\python.exe -m pip check` returned no broken requirements.

Tool update:
- `app/backend/tools/pretrained_asr_fallback_audit.py`
- added repeatable `--expected-for PATH=TEXT` so one run can score multiple WAVs with different expected transcripts.
- default remains no download unless `--allow-download` is explicitly supplied.

Availability after install:
- `faster_whisper`: available, version `1.2.1`
- cached/local faster-whisper backend is now runnable.
- cached model used:
  - `C:\Users\shari\.cache\huggingface\hub\models--Systran--faster-whisper-base\snapshots\ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`
- `loaded_from_cache`: `true` for all tested rows.

Test command run:
- `.\app\backend\venv\Scripts\python.exe app/backend/tools/pretrained_asr_fallback_audit.py --backend faster_whisper --faster-whisper-model "C:\Users\shari\.cache\huggingface\hub\models--Systran--faster-whisper-base\snapshots\ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66" --expected-for "C:\Users\shari\Downloads\voice_recorder_take1.wav=set blue by k nine now" --expected-for "C:\Users\shari\Downloads\voice_recorder_say_ah_peee.wav=say ah p eee repeatedly" --expected-for "C:\Users\shari\Downloads\voice_say1.wav=say ah p eee repeatedly" --json-out docs/pretrained_asr_fallback_test_20260429.json "C:\Users\shari\Downloads\voice_recorder_take1.wav" "C:\Users\shari\Downloads\voice_recorder_say_ah_peee.wav" "C:\Users\shari\Downloads\voice_say1.wav"`

Test JSON:
- `docs/pretrained_asr_fallback_test_20260429.json`

Test results:
- `voice_recorder_take1.wav`
  - expected: `set blue by k nine now`
  - transcript: `at blue by k9 now`
  - CER: `0.3181818181818182`
  - WER: `0.5`
  - runtime: `0.9539s`
- `voice_recorder_say_ah_peee.wav`
  - expected: `say ah p eee repeatedly`
  - transcript: `The app is p.le`
  - CER: `0.6956521739130435`
  - WER: `1.0`
  - runtime: `1.6378s`
- `voice_say1.wav`
  - expected: `say ah p eee repeatedly`
  - transcript: `Say Happy Repeatedly.`
  - CER: `0.2608695652173913`
  - WER: `0.6`
  - runtime: `0.8538s`

Summary:
- rows tested: `3`
- successful rows: `3`
- unavailable/error rows: `0`
- pretrained ASR works locally now: `true`

Integration recommendation:
- A feature-flagged transcript-level fallback is now worth prototyping because cached faster-whisper runs locally and clearly improves some live/voice-recorder transcripts versus the current CTC audio branch.
- Do not feed faster-whisper output into the existing CTC logit fusion path.
- Keep current CTC audio/video/fusion outputs visible and add faster-whisper as a separate fallback/diagnostic transcript first.

Training decision:
- No training executed.
- Training/domain adaptation may still be needed later for CTC-compatible logits and calibrated fusion improvement.
