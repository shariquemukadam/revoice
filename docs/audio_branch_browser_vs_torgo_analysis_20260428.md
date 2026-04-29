# Audio Branch Browser-vs-TORGO Comparison (2026-04-28)

## Scope
- Local analysis only.
- No retraining.
- No checkpoint change.
- No backend inference behavior change.

Inputs:
- `docs/audio_branch_audit_torgo_subset_20260428.json` (20 labeled TORGO WAV audits)
- `docs/audio_branch_audit_browser_sync_capture_latest_20260428.json` (1 browser WAV audit)
- `docs/audio_branch_browser_vs_torgo_analysis_20260428.json` (derived comparison stats)

## Direct Metric Comparison

| Metric | TORGO subset reference (n=20) | Browser WAV | Relative read |
|---|---:|---:|---|
| decoded RMS | median `0.07209` (p10-p90 `0.04465..0.10476`) | `0.01282` | Low (5th percentile; ~`0.178x` TORGO median) |
| decoded std | median `0.07209` (p10-p90 `0.04465..0.10476`) | `0.01282` | Low (5th percentile) |
| decoded low-energy percent | median `0.19337` (max `0.28999`) | `0.78216` | Extreme high outlier (above TORGO max; ~`4.04x` TORGO median) |
| decoded duration (s) | median `1.95` (range `0.75..10.35`) | `2.816` | Not an outlier (about 60th percentile) |
| preprocess operation | `truncated=8`, `padded=12` | `padded` | Normal operation class |
| preprocessed RMS | median `0.35457` (mean `0.41138`) | `0.40943` | Not an outlier (about 60th percentile) |
| preprocessed std | median `0.35457` (mean `0.41135`) | `0.40943` | Not an outlier (about 60th percentile) |
| preprocessed min | TORGO min range floor `-7.38857` | `-10.88519` | Extreme negative outlier (below TORGO min) |
| preprocessed max | TORGO max ceiling `7.24685` | `10.84060` | Extreme positive outlier (above TORGO max) |
| preprocessed near-clipped percent | median `0.03865` (range `0.01527..0.13286`) | `0.02117` | Low-normal (not high clipping) |
| transcript quality (CER/WER) | mean CER `0.14647`, mean WER `0.28714`, median CER/WER `0` | CER `0.95455`, WER `1.0`, transcript `wi` vs expected `set blue by k nine now` | Severe quality outlier |

Shape/fold checks on browser file:
- logits before fold: `[1,150,32]`
- logits after fold: `[1,150,28]`
- undefined class mass remains tiny
- 32->28 shim behavior is normal

## Outlier Determination
- Browser file is a **clear outlier** on decoded low-energy ratio and transcript error.
- Browser file is also an outlier on preprocessed extremes (`min/max`), even though preprocessed RMS/std are not outliers.
- Browser decoded amplitude is much lower than TORGO central tendency (not below absolute TORGO min because TORGO includes one very quiet sample, but still strongly low vs median/p10).

## Audio Preprocessing Path Inspection

Where standardization is applied:
- Audit tool: `app/backend/tools/audio_branch_audit.py` uses:
  - WAV decode: `decode_wav_bytes_to_float32_mono(...)` (`app/backend/tools/audio_branch_audit.py:384`)
  - audio standardization: `standardize_audio_robust_valid_only(...)` (`app/backend/tools/audio_branch_audit.py:403-406`)
- Runtime inference: `app/backend/inference.py` calls the same contract function in `run_inference(...)` (`app/backend/inference.py:468-486`).
- Standardization implementation: `research/AMAC-Project1/utils/multimodal_contracts.py:90-124`.

Observed standardization behavior from code:
1. If input is longer than target, it is truncated first (`multimodal_contracts.py:102-103`).
2. Voiced-mask energy gating picks `stat_samples` when enough voiced samples exist (`108-113`).
3. Normalization uses `(waveform - mean) / std_eff` with `std_eff = clamp(std, min=1e-4)` (`115-118`).
4. Padding to 48080 occurs **after** normalization (`120-122`).

Implications for browser file:
- Padding is not part of the mean/std estimation; it is appended after scaling.
- Very high decoded low-energy ratio (`0.78216`) indicates sparse/quiet content before standardization.
- Under sparse/quiet conditions, robust valid-only normalization can produce very large sample extremes from a small effective std, consistent with browser preprocessed `min/max ~ -10.89/+10.84`.

## Likely Cause Ranking (Current Evidence)
1. **Capture volume/speech timing/silence issue**: highest likelihood.
   - Browser decoded RMS/std are low vs TORGO central tendency.
   - Browser decoded low-energy fraction is dramatically higher than TORGO distribution.
2. **Preprocessing sensitivity mismatch**: likely contributing factor.
   - Same function is used for TORGO and browser, but sparse low-energy browser input is likely amplified into extreme preprocessed ranges.
3. **Phrase/domain mismatch**: lower likelihood.
   - The phrase is short and command-like; this alone does not explain the energy/stat outliers.
4. **Checkpoint weakness alone**: less likely primary cause.
   - TORGO subset shows materially better behavior and normal shape/fold diagnostics.

## Required Answers
1. Is browser WAV amplitude much lower than TORGO?
   - **Yes**, relative to TORGO central tendency (decoded RMS/std ~5th percentile; RMS ~17.8% of TORGO median).
2. Is browser WAV silence/low-energy much higher than TORGO?
   - **Yes**, strongly (decoded low-energy `0.78216`, above TORGO max `0.28999`).
3. Is post-standardization browser waveform distribution abnormal?
   - **Partly yes**: preprocessed RMS/std are not outliers, but preprocessed min/max are extreme outliers.
4. Most likely issue category?
   - Primary: **capture volume/silence timing**.
   - Secondary: **preprocessing sensitivity under sparse/low-energy input**.
   - Less likely primary: phrase mismatch or checkpoint weakness.
5. Next safest experiment?
   - Run a **small controlled browser repeat set** (5-10 WAV captures) with fixed phrase and explicit capture protocol (start speaking promptly, consistent mouth-mic distance, stronger level), then audit all with `audio_branch_audit.py` and compare against TORGO distributions using this same analysis method.

## Training Decision
- Training is **not justified yet** from current evidence.
- Next gate remains controlled browser capture diagnostics vs TORGO baseline.
