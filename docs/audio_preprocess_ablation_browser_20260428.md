# Audio Preprocessing Ablation (Browser WAVs)

- Timestamp (UTC): `2026-04-28T14:58:30Z`
- Expected text: `set blue by k nine now`
- Device: requested `cpu`, resolved `cpu`
- Requested files: `5`
- Found files: `4`
- Missing files: `1`

## Found Files
- `C:\Users\shari\Downloads\take1.wav`
- `C:\Users\shari\Downloads\take3.wav`
- `C:\Users\shari\Downloads\take4.wav`
- `C:\Users\shari\Downloads\take5.wav`

## Missing Files
- `C:\Users\shari\Downloads\take2.wav`

## Variant Mean Metrics

| Variant | Count | Mean CER | Mean WER | Median CER | Median WER |
|---|---:|---:|---:|---:|---:|
| trim_leading_silence_0.005_then_runtime | 4 | 0.8523 | 1.0000 | 0.8409 | 1.0000 |
| trim_leading_silence_0.001_then_runtime | 4 | 0.8636 | 1.0000 | 0.8636 | 1.0000 |
| no_standardization | 4 | 0.8977 | 1.0000 | 0.9091 | 1.0000 |
| rms_gain_0.07_then_runtime | 4 | 0.9091 | 1.0000 | 0.9091 | 1.0000 |
| trim_leading_silence_0.003_then_runtime | 4 | 0.9205 | 1.0000 | 0.9318 | 1.0000 |
| current_runtime | 4 | 0.9318 | 1.0000 | 0.9318 | 1.0000 |
| peak_normalize_then_runtime | 4 | 0.9318 | 1.0000 | 0.9318 | 1.0000 |
| rms_gain_0.03_then_runtime | 4 | 0.9318 | 1.0000 | 0.9318 | 1.0000 |
| rms_gain_0.05_then_runtime | 4 | 0.9318 | 1.0000 | 0.9318 | 1.0000 |
| simple_global_zscore | 4 | 0.9432 | 1.0000 | 0.9545 | 1.0000 |
| voiced_segment_centering_then_runtime | 4 | 0.9432 | 1.0000 | 0.9545 | 1.0000 |

## Best Variants

- Best by mean CER: `trim_leading_silence_0.005_then_runtime`
- Best by mean WER: `current_runtime, no_standardization, peak_normalize_then_runtime, rms_gain_0.03_then_runtime, rms_gain_0.05_then_runtime, rms_gain_0.07_then_runtime, simple_global_zscore, trim_leading_silence_0.001_then_runtime, trim_leading_silence_0.003_then_runtime, trim_leading_silence_0.005_then_runtime, voiced_segment_centering_then_runtime`
- current_runtime mean CER/WER: `0.9318` / `1.0000`
- Any material improvement vs current_runtime (abs delta >= 0.1): `False`

## Per-file Winner

| Input file | Winner variant | CER | WER | Transcript |
|---|---|---:|---:|---|
| C:\Users\shari\Downloads\take1.wav | trim_leading_silence_0.005_then_runtime | 0.8182 | 1.0000 | bubec |
| C:\Users\shari\Downloads\take3.wav | trim_leading_silence_0.001_then_runtime | 0.8636 | 1.0000 | gueo |
| C:\Users\shari\Downloads\take4.wav | no_standardization | 0.8636 | 1.0000 | sini |
| C:\Users\shari\Downloads\take5.wav | trim_leading_silence_0.005_then_runtime | 0.8182 | 1.0000 | ubinig |
