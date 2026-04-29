from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


THIS_FILE = Path(__file__).resolve()
BACKEND_ROOT = THIS_FILE.parents[1]
REPO_ROOT = THIS_FILE.parents[3]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

try:
    from app.backend import inference as multimodal_inference  # type: ignore
    from app.backend.services.media_decode import (  # type: ignore
        MediaDecodeError,
        decode_wav_bytes_to_float32_mono,
    )
except Exception:  # pragma: no cover - import fallback for direct script execution
    import inference as multimodal_inference  # type: ignore
    from services.media_decode import (  # type: ignore
        MediaDecodeError,
        decode_wav_bytes_to_float32_mono,
    )


DEFAULT_BROWSER_WAVS = [
    Path(r"C:\Users\shari\Downloads\take1.wav"),
    Path(r"C:\Users\shari\Downloads\take2.wav"),
    Path(r"C:\Users\shari\Downloads\take3.wav"),
    Path(r"C:\Users\shari\Downloads\take4.wav"),
    Path(r"C:\Users\shari\Downloads\take5.wav"),
]
DEFAULT_EXPECTED = "set blue by k nine now"

NEAR_CLIP_THRESHOLD = 0.98
LOW_ENERGY_THRESHOLD = 1e-3
EPS = 1e-12
MATERIAL_IMPROVEMENT_ABS = 0.1


def _now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _normalize_text_for_eval(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def _levenshtein_distance(seq_a: list[Any], seq_b: list[Any]) -> int:
    a_len = len(seq_a)
    b_len = len(seq_b)
    dp = [[0] * (b_len + 1) for _ in range(a_len + 1)]
    for i in range(a_len + 1):
        dp[i][0] = i
    for j in range(b_len + 1):
        dp[0][j] = j

    for i in range(1, a_len + 1):
        for j in range(1, b_len + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return int(dp[a_len][b_len])


def _compute_cer_wer(expected_text: str, predicted_text: str) -> dict[str, Any]:
    normalized_expected = _normalize_text_for_eval(expected_text)
    normalized_predicted = _normalize_text_for_eval(predicted_text)

    expected_chars = list(normalized_expected)
    predicted_chars = list(normalized_predicted)
    expected_words = normalized_expected.split(" ") if normalized_expected else []
    predicted_words = normalized_predicted.split(" ") if normalized_predicted else []

    char_distance = _levenshtein_distance(expected_chars, predicted_chars)
    word_distance = _levenshtein_distance(expected_words, predicted_words)

    cer = char_distance / max(1, len(expected_chars))
    wer = word_distance / max(1, len(expected_words))
    return {
        "expected_text_raw": expected_text,
        "predicted_text_raw": predicted_text,
        "expected_text_normalized": normalized_expected,
        "predicted_text_normalized": normalized_predicted,
        "char_distance": char_distance,
        "word_distance": word_distance,
        "expected_char_count": len(expected_chars),
        "expected_word_count": len(expected_words),
        "cer": cer,
        "wer": wer,
    }


def _waveform_stats(samples: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    count = int(arr.shape[0])
    if count == 0:
        return {
            "num_samples": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "rms": None,
            "clipped_count_abs_ge_1_0": 0,
            "near_clipped_count_abs_ge_threshold": 0,
            "near_clipped_percent_abs_ge_threshold": 0.0,
            "low_energy_count_abs_le_threshold": 0,
            "low_energy_percent_abs_le_threshold": 0.0,
            "near_clip_threshold": NEAR_CLIP_THRESHOLD,
            "low_energy_threshold": LOW_ENERGY_THRESHOLD,
        }

    abs_arr = np.abs(arr)
    clipped_count = int(np.count_nonzero(abs_arr >= 1.0))
    near_clipped_count = int(np.count_nonzero(abs_arr >= NEAR_CLIP_THRESHOLD))
    low_energy_count = int(np.count_nonzero(abs_arr <= LOW_ENERGY_THRESHOLD))
    return {
        "num_samples": count,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "rms": float(math.sqrt(float(np.mean(np.square(arr))))),
        "clipped_count_abs_ge_1_0": clipped_count,
        "near_clipped_count_abs_ge_threshold": near_clipped_count,
        "near_clipped_percent_abs_ge_threshold": float(near_clipped_count / count),
        "low_energy_count_abs_le_threshold": low_energy_count,
        "low_energy_percent_abs_le_threshold": float(low_energy_count / count),
        "near_clip_threshold": NEAR_CLIP_THRESHOLD,
        "low_energy_threshold": LOW_ENERGY_THRESHOLD,
    }


def _pad_or_truncate(samples: np.ndarray, target_samples: int) -> tuple[np.ndarray, str, int]:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(arr.shape[0])
    if n > target_samples:
        return arr[:target_samples].astype(np.float32, copy=False), "truncated", int(target_samples - n)
    if n < target_samples:
        pad_amount = target_samples - n
        return np.pad(arr, (0, pad_amount), mode="constant").astype(np.float32, copy=False), "padded", int(target_samples - n)
    return arr.astype(np.float32, copy=False), "unchanged", 0


def _clip_with_note(samples: np.ndarray, warnings: list[str], note_prefix: str) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
    clipped_count = int(np.count_nonzero(np.abs(arr) > 1.0))
    if clipped_count > 0:
        warnings.append(f"{note_prefix}: clipped {clipped_count} samples to [-1, 1] before runtime standardizer.")
    return clipped


def _trim_leading_silence(samples: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    above = np.nonzero(np.abs(arr) > float(threshold))[0]
    if above.size == 0:
        return arr, 0
    start_idx = int(above[0])
    return arr[start_idx:], start_idx


def _extract_active_segment_by_frame_energy(
    samples: np.ndarray,
    *,
    frame_len: int = 400,
    hop_len: int = 160,
    min_rms_threshold: float = 0.003,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(arr.shape[0])
    if n == 0:
        return arr, {
            "frame_len": frame_len,
            "hop_len": hop_len,
            "active_found": False,
            "reason": "empty_input",
        }

    if n < frame_len:
        return arr, {
            "frame_len": frame_len,
            "hop_len": hop_len,
            "active_found": True,
            "reason": "short_input_used_whole",
            "start_sample": 0,
            "end_sample": n,
        }

    frame_rms: list[float] = []
    starts: list[int] = []
    for start in range(0, n - frame_len + 1, hop_len):
        frame = arr[start : start + frame_len]
        starts.append(start)
        frame_rms.append(float(np.sqrt(np.mean(np.square(frame)))))

    rms_np = np.asarray(frame_rms, dtype=np.float32)
    dynamic_threshold = float(np.median(rms_np) + 0.5 * np.std(rms_np))
    threshold = max(float(min_rms_threshold), dynamic_threshold)
    active_mask = rms_np > threshold
    active_idx = np.nonzero(active_mask)[0]
    if active_idx.size == 0:
        return arr, {
            "frame_len": frame_len,
            "hop_len": hop_len,
            "active_found": False,
            "reason": "no_active_frame",
            "threshold": threshold,
        }

    first = int(active_idx[0])
    last = int(active_idx[-1])
    start_sample = int(starts[first])
    end_sample = int(min(n, starts[last] + frame_len))
    segment = arr[start_sample:end_sample].astype(np.float32, copy=False)
    return segment, {
        "frame_len": frame_len,
        "hop_len": hop_len,
        "active_found": True,
        "threshold": threshold,
        "start_sample": start_sample,
        "end_sample": end_sample,
        "segment_num_samples": int(segment.shape[0]),
    }


def _center_segment_to_target(segment: np.ndarray, target_samples: int) -> np.ndarray:
    arr = np.asarray(segment, dtype=np.float32).reshape(-1)
    n = int(arr.shape[0])
    if n >= target_samples:
        start = int((n - target_samples) // 2)
        return arr[start : start + target_samples].astype(np.float32, copy=False)

    out = np.zeros(target_samples, dtype=np.float32)
    insert_start = int((target_samples - n) // 2)
    out[insert_start : insert_start + n] = arr
    return out


def _estimate_undefined_class_probability_mass_before_fold(
    logits_before_fold: torch.Tensor, contract_classes: int
) -> dict[str, Any]:
    class_count = int(logits_before_fold.shape[-1])
    if class_count <= contract_classes:
        return {
            "present": False,
            "contract_classes": contract_classes,
            "logits_class_count": class_count,
            "undefined_class_indices": [],
            "mean_probability_mass_per_timestep": 0.0,
            "max_probability_mass_per_timestep": 0.0,
            "p95_probability_mass_per_timestep": 0.0,
        }

    with torch.no_grad():
        probs = torch.softmax(logits_before_fold.detach().to(dtype=torch.float32), dim=-1)
        undefined_mass = probs[:, :, contract_classes:].sum(dim=-1).reshape(-1).cpu().numpy()
    return {
        "present": True,
        "contract_classes": contract_classes,
        "logits_class_count": class_count,
        "undefined_class_indices": [contract_classes, class_count - 1],
        "mean_probability_mass_per_timestep": float(np.mean(undefined_mass)),
        "max_probability_mass_per_timestep": float(np.max(undefined_mass)),
        "p95_probability_mass_per_timestep": float(np.percentile(undefined_mass, 95.0)),
    }


VariantFn = Callable[[np.ndarray, int, Callable[..., Any]], dict[str, Any]]


def _variant_current_runtime(decoded: np.ndarray, target_samples: int, standardize: Callable[..., Any]) -> dict[str, Any]:
    warnings: list[str] = []
    out = standardize(decoded, target_samples=target_samples)
    if isinstance(out, torch.Tensor):
        out_np = out.detach().to(dtype=torch.float32).cpu().numpy().reshape(-1)
    else:
        out_np = np.asarray(out, dtype=np.float32).reshape(-1)
    if int(out_np.shape[0]) != target_samples:
        raise ValueError(f"current_runtime produced {out_np.shape[0]} samples, expected {target_samples}.")
    operation = "unchanged"
    if decoded.shape[0] > target_samples:
        operation = "truncated"
    elif decoded.shape[0] < target_samples:
        operation = "padded"
    return {
        "waveform": out_np,
        "warnings": warnings,
        "details": {
            "preprocess_source": "runtime_standardize_audio_robust_valid_only",
            "operation_before_standardize": operation,
            "input_samples_before_standardize": int(decoded.shape[0]),
            "target_samples": int(target_samples),
        },
    }


def _variant_no_standardization(decoded: np.ndarray, target_samples: int, _: Callable[..., Any]) -> dict[str, Any]:
    out_np, operation, delta = _pad_or_truncate(decoded, target_samples)
    return {
        "waveform": out_np,
        "warnings": [],
        "details": {
            "preprocess_source": "no_standardization",
            "operation": operation,
            "delta_samples": int(delta),
        },
    }


def _variant_simple_global_zscore(decoded: np.ndarray, target_samples: int, _: Callable[..., Any]) -> dict[str, Any]:
    warnings: list[str] = []
    arr = np.asarray(decoded, dtype=np.float32).reshape(-1)
    mean = float(np.mean(arr)) if arr.size else 0.0
    std = float(np.std(arr)) if arr.size else 0.0
    std_eff = max(std, 1e-4)
    if std < 1e-4:
        warnings.append(f"simple_global_zscore: std={std:.6g} clamped to 1e-4.")
    z = ((arr - mean) / std_eff).astype(np.float32, copy=False)
    out_np, operation, delta = _pad_or_truncate(z, target_samples)
    return {
        "waveform": out_np,
        "warnings": warnings,
        "details": {
            "preprocess_source": "simple_global_zscore_then_pad_or_truncate",
            "global_mean": mean,
            "global_std": std,
            "global_std_effective": std_eff,
            "operation_after_zscore": operation,
            "delta_samples": int(delta),
        },
    }


def _make_variant_rms_gain_then_runtime(target_rms: float) -> tuple[str, VariantFn]:
    name = f"rms_gain_{target_rms:.2f}_then_runtime"

    def _fn(decoded: np.ndarray, target_samples: int, standardize: Callable[..., Any]) -> dict[str, Any]:
        warnings: list[str] = []
        arr = np.asarray(decoded, dtype=np.float32).reshape(-1)
        current_rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
        if current_rms <= EPS:
            warnings.append(f"{name}: decoded RMS too small ({current_rms:.6g}), skipped gain scaling.")
            scaled = arr
            gain = 1.0
        else:
            gain = float(target_rms / current_rms)
            scaled = _clip_with_note(arr * gain, warnings, name)

        out = standardize(scaled, target_samples=target_samples)
        out_np = out.detach().to(dtype=torch.float32).cpu().numpy().reshape(-1) if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32).reshape(-1)
        if int(out_np.shape[0]) != target_samples:
            raise ValueError(f"{name} produced {out_np.shape[0]} samples, expected {target_samples}.")
        return {
            "waveform": out_np,
            "warnings": warnings,
            "details": {
                "preprocess_source": "rms_gain_then_runtime_standardize",
                "target_rms": float(target_rms),
                "decoded_rms_before_gain": current_rms,
                "applied_gain": gain,
            },
        }

    return name, _fn


def _variant_peak_normalize_then_runtime(decoded: np.ndarray, target_samples: int, standardize: Callable[..., Any]) -> dict[str, Any]:
    warnings: list[str] = []
    arr = np.asarray(decoded, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak <= EPS:
        gain = 1.0
        warnings.append("peak_normalize_then_runtime: decoded peak near zero; skipped scaling.")
        scaled = arr
    else:
        gain = float(0.8 / peak)
        scaled = _clip_with_note(arr * gain, warnings, "peak_normalize_then_runtime")
    out = standardize(scaled, target_samples=target_samples)
    out_np = out.detach().to(dtype=torch.float32).cpu().numpy().reshape(-1) if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32).reshape(-1)
    if int(out_np.shape[0]) != target_samples:
        raise ValueError(
            f"peak_normalize_then_runtime produced {out_np.shape[0]} samples, expected {target_samples}."
        )
    return {
        "waveform": out_np,
        "warnings": warnings,
        "details": {
            "preprocess_source": "peak_normalize_then_runtime_standardize",
            "decoded_peak_before_gain": peak,
            "target_peak_abs": 0.8,
            "applied_gain": gain,
        },
    }


def _make_variant_trim_leading_silence_then_runtime(threshold: float) -> tuple[str, VariantFn]:
    name = f"trim_leading_silence_{threshold:.3f}_then_runtime"

    def _fn(decoded: np.ndarray, target_samples: int, standardize: Callable[..., Any]) -> dict[str, Any]:
        warnings: list[str] = []
        arr = np.asarray(decoded, dtype=np.float32).reshape(-1)
        trimmed, start_idx = _trim_leading_silence(arr, threshold=threshold)
        if start_idx == 0:
            warnings.append(f"{name}: no leading trim applied at threshold {threshold:.3f}.")
        out = standardize(trimmed, target_samples=target_samples)
        out_np = out.detach().to(dtype=torch.float32).cpu().numpy().reshape(-1) if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32).reshape(-1)
        if int(out_np.shape[0]) != target_samples:
            raise ValueError(f"{name} produced {out_np.shape[0]} samples, expected {target_samples}.")
        return {
            "waveform": out_np,
            "warnings": warnings,
            "details": {
                "preprocess_source": "trim_leading_silence_then_runtime_standardize",
                "trim_threshold_abs": float(threshold),
                "trim_start_index": int(start_idx),
                "trimmed_input_num_samples": int(trimmed.shape[0]),
            },
        }

    return name, _fn


def _variant_voiced_segment_centering_then_runtime(decoded: np.ndarray, target_samples: int, standardize: Callable[..., Any]) -> dict[str, Any]:
    warnings: list[str] = []
    arr = np.asarray(decoded, dtype=np.float32).reshape(-1)
    segment, segment_diag = _extract_active_segment_by_frame_energy(
        arr,
        frame_len=400,
        hop_len=160,
        min_rms_threshold=0.003,
    )
    if not bool(segment_diag.get("active_found")):
        warnings.append(
            "voiced_segment_centering_then_runtime: active segment not found, using full decoded waveform."
        )
    centered = _center_segment_to_target(segment, target_samples=target_samples)
    out = standardize(centered, target_samples=target_samples)
    out_np = out.detach().to(dtype=torch.float32).cpu().numpy().reshape(-1) if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32).reshape(-1)
    if int(out_np.shape[0]) != target_samples:
        raise ValueError(
            f"voiced_segment_centering_then_runtime produced {out_np.shape[0]} samples, expected {target_samples}."
        )
    return {
        "waveform": out_np,
        "warnings": warnings,
        "details": {
            "preprocess_source": "voiced_segment_centering_then_runtime_standardize",
            "segment_detection": segment_diag,
            "centered_before_runtime_num_samples": int(centered.shape[0]),
        },
    }


def _build_variant_registry(include_voiced_centering: bool) -> list[tuple[str, VariantFn]]:
    variants: list[tuple[str, VariantFn]] = [
        ("current_runtime", _variant_current_runtime),
        ("no_standardization", _variant_no_standardization),
        ("simple_global_zscore", _variant_simple_global_zscore),
    ]
    for target in (0.03, 0.05, 0.07):
        variants.append(_make_variant_rms_gain_then_runtime(target))
    variants.append(("peak_normalize_then_runtime", _variant_peak_normalize_then_runtime))
    for threshold in (0.001, 0.003, 0.005):
        variants.append(_make_variant_trim_leading_silence_then_runtime(threshold))
    if include_voiced_centering:
        variants.append(("voiced_segment_centering_then_runtime", _variant_voiced_segment_centering_then_runtime))
    return variants


def _run_model_on_waveform(
    final_waveform: np.ndarray,
    *,
    audio_model: torch.nn.Module,
    resolved_device: torch.device,
) -> dict[str, Any]:
    warnings: list[str] = []
    audio_1d = np.asarray(final_waveform, dtype=np.float32).reshape(-1)
    if int(audio_1d.shape[0]) != int(multimodal_inference.AUDIO_TARGET_SAMPLES):
        raise ValueError(
            "Variant waveform length mismatch: expected "
            f"{multimodal_inference.AUDIO_TARGET_SAMPLES}, got {audio_1d.shape[0]}"
        )

    audio_tensor = torch.from_numpy(audio_1d).to(dtype=torch.float32)
    audio_batch = audio_tensor.unsqueeze(0).to(
        device=resolved_device, dtype=torch.float32, non_blocking=True
    )
    with torch.inference_mode():
        with multimodal_inference._autocast_context(resolved_device):
            logits_before_fold_gpu = audio_model(audio_batch)

    logits_before_fold = multimodal_inference.maybe_move_to_cpu(logits_before_fold_gpu)
    undefined_mass = _estimate_undefined_class_probability_mass_before_fold(
        logits_before_fold,
        contract_classes=multimodal_inference.NUM_CLASSES,
    )

    fold_warnings: list[str] = []
    logits_after_fold_gpu = multimodal_inference._adapt_audio_logits_to_28_contract(
        logits_before_fold_gpu, fold_warnings
    )
    warnings.extend(fold_warnings)

    multimodal_inference.validate_logits_shape(
        logits_after_fold_gpu,
        name="audio_logits",
        expected_time=multimodal_inference.AUDIO_TIME_STEPS,
    )
    logits_after_fold = multimodal_inference.maybe_move_to_cpu(logits_after_fold_gpu)
    transcript, token_ids = multimodal_inference.greedy_ctc_decode(logits_after_fold)

    return {
        "transcript": transcript,
        "token_ids": [int(x) for x in token_ids],
        "warnings": warnings,
        "model_io": {
            "audio_logits_shape_before_fold": list(logits_before_fold.shape),
            "audio_logits_shape_after_fold": list(logits_after_fold.shape),
            "undefined_class_probability_mass_before_fold": undefined_mass,
        },
    }


def _build_summary(rows: list[dict[str, Any]], expected_text: str) -> dict[str, Any]:
    ok_rows = [r for r in rows if r.get("status") == "ok" and isinstance(r.get("metrics"), dict)]
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ok_rows:
        by_variant[str(row["variant_name"])].append(row)
        by_file[str(row["input_path"])].append(row)

    per_variant: list[dict[str, Any]] = []
    for variant_name, vrows in sorted(by_variant.items(), key=lambda kv: kv[0]):
        cer_vals = [float(r["metrics"]["cer"]) for r in vrows]
        wer_vals = [float(r["metrics"]["wer"]) for r in vrows]
        per_variant.append(
            {
                "variant_name": variant_name,
                "count": len(vrows),
                "mean_cer": float(np.mean(cer_vals)) if cer_vals else None,
                "mean_wer": float(np.mean(wer_vals)) if wer_vals else None,
                "median_cer": float(np.median(cer_vals)) if cer_vals else None,
                "median_wer": float(np.median(wer_vals)) if wer_vals else None,
                "min_cer": float(np.min(cer_vals)) if cer_vals else None,
                "max_cer": float(np.max(cer_vals)) if cer_vals else None,
                "transcript_examples": sorted(
                    set(str(r.get("transcript", "")) for r in vrows if str(r.get("transcript", "")).strip())
                )[:8],
            }
        )

    if per_variant:
        best_mean_cer = min(v["mean_cer"] for v in per_variant if v["mean_cer"] is not None)
        best_mean_wer = min(v["mean_wer"] for v in per_variant if v["mean_wer"] is not None)
        best_variants_by_mean_cer = [
            v["variant_name"] for v in per_variant if v["mean_cer"] is not None and abs(v["mean_cer"] - best_mean_cer) <= EPS
        ]
        best_variants_by_mean_wer = [
            v["variant_name"] for v in per_variant if v["mean_wer"] is not None and abs(v["mean_wer"] - best_mean_wer) <= EPS
        ]
    else:
        best_mean_cer = None
        best_mean_wer = None
        best_variants_by_mean_cer = []
        best_variants_by_mean_wer = []

    current_runtime = next((v for v in per_variant if v["variant_name"] == "current_runtime"), None)
    baseline_mean_cer = current_runtime["mean_cer"] if current_runtime else None
    baseline_mean_wer = current_runtime["mean_wer"] if current_runtime else None

    materially_better_variants: list[dict[str, Any]] = []
    if baseline_mean_cer is not None and baseline_mean_wer is not None:
        for v in per_variant:
            if v["variant_name"] == "current_runtime":
                continue
            if v["mean_cer"] is None or v["mean_wer"] is None:
                continue
            delta_cer = baseline_mean_cer - v["mean_cer"]
            delta_wer = baseline_mean_wer - v["mean_wer"]
            is_material = (delta_cer >= MATERIAL_IMPROVEMENT_ABS) or (delta_wer >= MATERIAL_IMPROVEMENT_ABS)
            if is_material:
                materially_better_variants.append(
                    {
                        "variant_name": v["variant_name"],
                        "delta_mean_cer_vs_current_runtime": delta_cer,
                        "delta_mean_wer_vs_current_runtime": delta_wer,
                    }
                )

    per_file_winners: list[dict[str, Any]] = []
    for input_path, frows in sorted(by_file.items(), key=lambda kv: kv[0]):
        ranked = sorted(
            frows,
            key=lambda r: (
                float(r["metrics"]["cer"]),
                float(r["metrics"]["wer"]),
                str(r["variant_name"]),
            ),
        )
        best = ranked[0]
        per_file_winners.append(
            {
                "input_path": input_path,
                "winner_variant": best["variant_name"],
                "winner_cer": float(best["metrics"]["cer"]),
                "winner_wer": float(best["metrics"]["wer"]),
                "winner_transcript": str(best.get("transcript", "")),
            }
        )

    return {
        "expected_text": expected_text,
        "num_rows_total": len(rows),
        "num_rows_ok": len(ok_rows),
        "num_rows_failed": len(rows) - len(ok_rows),
        "per_variant": per_variant,
        "best_mean_cer": best_mean_cer,
        "best_mean_wer": best_mean_wer,
        "best_variants_by_mean_cer": best_variants_by_mean_cer,
        "best_variants_by_mean_wer": best_variants_by_mean_wer,
        "baseline_current_runtime": {
            "mean_cer": baseline_mean_cer,
            "mean_wer": baseline_mean_wer,
        },
        "material_improvement_threshold_abs": MATERIAL_IMPROVEMENT_ABS,
        "materially_better_variants_vs_current_runtime": materially_better_variants,
        "any_material_improvement_vs_current_runtime": bool(materially_better_variants),
        "per_file_winners": per_file_winners,
    }


def _format_metric(value: Any, decimals: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        val = float(value)
    except Exception:
        return str(value)
    return f"{val:.{decimals}f}"


def _build_markdown_summary(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    summary = payload.get("summary", {}) or {}
    per_variant = summary.get("per_variant", []) or []
    per_file_winners = summary.get("per_file_winners", []) or []

    lines.append("# Audio Preprocessing Ablation (Browser WAVs)")
    lines.append("")
    lines.append(f"- Timestamp (UTC): `{payload.get('timestamp_utc')}`")
    lines.append(f"- Expected text: `{payload.get('expected_text')}`")
    lines.append(f"- Device: requested `{payload.get('device_requested')}`, resolved `{payload.get('device_resolved')}`")
    lines.append(f"- Requested files: `{len(payload.get('requested_inputs', []))}`")
    lines.append(f"- Found files: `{len(payload.get('files_found', []))}`")
    lines.append(f"- Missing files: `{len(payload.get('files_missing', []))}`")
    lines.append("")

    if payload.get("files_found"):
        lines.append("## Found Files")
        for item in payload["files_found"]:
            lines.append(f"- `{item}`")
        lines.append("")
    if payload.get("files_missing"):
        lines.append("## Missing Files")
        for item in payload["files_missing"]:
            lines.append(f"- `{item}`")
        lines.append("")

    lines.append("## Variant Mean Metrics")
    lines.append("")
    lines.append("| Variant | Count | Mean CER | Mean WER | Median CER | Median WER |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in sorted(per_variant, key=lambda r: (float(r["mean_cer"]) if r["mean_cer"] is not None else 1e9, str(r["variant_name"]))):
        lines.append(
            "| {variant} | {count} | {mean_cer} | {mean_wer} | {median_cer} | {median_wer} |".format(
                variant=row.get("variant_name", ""),
                count=row.get("count", 0),
                mean_cer=_format_metric(row.get("mean_cer")),
                mean_wer=_format_metric(row.get("mean_wer")),
                median_cer=_format_metric(row.get("median_cer")),
                median_wer=_format_metric(row.get("median_wer")),
            )
        )
    lines.append("")

    lines.append("## Best Variants")
    lines.append("")
    lines.append(f"- Best by mean CER: `{', '.join(summary.get('best_variants_by_mean_cer', [])) or 'n/a'}`")
    lines.append(f"- Best by mean WER: `{', '.join(summary.get('best_variants_by_mean_wer', [])) or 'n/a'}`")
    baseline = summary.get("baseline_current_runtime", {}) or {}
    lines.append(f"- current_runtime mean CER/WER: `{_format_metric(baseline.get('mean_cer'))}` / `{_format_metric(baseline.get('mean_wer'))}`")
    lines.append(
        "- Any material improvement vs current_runtime (abs delta >= {th}): `{flag}`".format(
            th=summary.get("material_improvement_threshold_abs"),
            flag=summary.get("any_material_improvement_vs_current_runtime"),
        )
    )
    material_rows = summary.get("materially_better_variants_vs_current_runtime", []) or []
    if material_rows:
        lines.append("- Materially better variants:")
        for item in material_rows:
            lines.append(
                "  - `{name}`: delta_mean_CER={dcer:.4f}, delta_mean_WER={dwer:.4f}".format(
                    name=item.get("variant_name", ""),
                    dcer=float(item.get("delta_mean_cer_vs_current_runtime", 0.0)),
                    dwer=float(item.get("delta_mean_wer_vs_current_runtime", 0.0)),
                )
            )
    lines.append("")

    lines.append("## Per-file Winner")
    lines.append("")
    lines.append("| Input file | Winner variant | CER | WER | Transcript |")
    lines.append("|---|---|---:|---:|---|")
    for item in per_file_winners:
        lines.append(
            "| {path} | {variant} | {cer} | {wer} | {transcript} |".format(
                path=item.get("input_path", ""),
                variant=item.get("winner_variant", ""),
                cer=_format_metric(item.get("winner_cer")),
                wer=_format_metric(item.get("winner_wer")),
                transcript=str(item.get("winner_transcript", "")).replace("|", "\\|"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline preprocessing ablation for browser WAV files using existing audio checkpoint. "
            "No runtime inference behavior changes."
        )
    )
    parser.add_argument(
        "wav_paths",
        nargs="*",
        help="Optional WAV paths. If omitted, defaults to take1.wav..take5.wav in C:\\Users\\shari\\Downloads.",
    )
    parser.add_argument(
        "--expected-text",
        default=DEFAULT_EXPECTED,
        help="Expected transcript for CER/WER evaluation (default: set blue by k nine now).",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (default: cpu).")
    parser.add_argument(
        "--json-out",
        default=str(REPO_ROOT / "docs" / "audio_preprocess_ablation_browser_20260428.json"),
        help="Output path for full JSON report.",
    )
    parser.add_argument(
        "--md-out",
        default=str(REPO_ROOT / "docs" / "audio_preprocess_ablation_browser_20260428.md"),
        help="Output path for markdown summary.",
    )
    parser.add_argument(
        "--no-voiced-centering",
        action="store_true",
        help="Disable voiced_segment_centering_then_runtime variant.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    expected_text = str(args.expected_text or "").strip()
    requested_paths = [Path(p) for p in args.wav_paths] if args.wav_paths else DEFAULT_BROWSER_WAVS

    files_found: list[str] = []
    files_missing: list[str] = []
    for path in requested_paths:
        if path.exists() and path.is_file():
            files_found.append(str(path.resolve()))
        else:
            files_missing.append(str(path))

    payload: dict[str, Any] = {
        "mode": "audio_preprocess_ablation",
        "timestamp_utc": _now_utc_iso(),
        "script_path": str(THIS_FILE),
        "repo_root": str(REPO_ROOT),
        "expected_text": expected_text,
        "device_requested": str(args.device),
        "requested_inputs": [str(p) for p in requested_paths],
        "files_found": files_found,
        "files_missing": files_missing,
    }

    if not files_found:
        payload["results_by_file"] = []
        payload["rows"] = []
        payload["summary"] = _build_summary([], expected_text=expected_text)
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.md_out:
            md_path = Path(args.md_out)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(_build_markdown_summary(payload), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    resolved_device = multimodal_inference.resolve_device(args.device)
    t_load = time.perf_counter()
    audio_model = multimodal_inference.load_audio_model(device=resolved_device)
    model_load_s = round(time.perf_counter() - t_load, 4)
    contracts = multimodal_inference._load_contracts()
    runtime_standardize = contracts["standardize_audio_robust_valid_only"]
    target_samples = int(multimodal_inference.AUDIO_TARGET_SAMPLES)
    variants = _build_variant_registry(include_voiced_centering=not bool(args.no_voiced_centering))

    payload["device_resolved"] = str(resolved_device)
    payload["model_load_s"] = model_load_s
    payload["checkpoint_audio_path"] = str(multimodal_inference._AUDIO_CKPT_PATH.resolve())
    payload["variants_tested"] = [name for (name, _) in variants]

    rows: list[dict[str, Any]] = []
    results_by_file: list[dict[str, Any]] = []
    for file_path_str in files_found:
        file_path = Path(file_path_str)
        file_started = time.perf_counter()
        file_entry: dict[str, Any] = {
            "input_path": str(file_path.resolve()),
            "status": "ok",
            "variants": [],
        }
        try:
            audio_bytes = file_path.read_bytes()
            decoded_waveform, decode_diag = decode_wav_bytes_to_float32_mono(
                audio_bytes, target_sample_rate=16_000, allow_resample=True
            )
            decoded_np = np.asarray(decoded_waveform, dtype=np.float32).reshape(-1)
            decoded_stats = _waveform_stats(decoded_np)
            file_entry["decoded_audio"] = {
                **decode_diag,
                "decoded_duration_seconds": (
                    float(decoded_np.shape[0]) / float(decode_diag["output_sample_rate"])
                    if int(decode_diag["output_sample_rate"]) > 0
                    else None
                ),
                "waveform_stats": decoded_stats,
            }
            for variant_name, variant_fn in variants:
                row_started = time.perf_counter()
                row: dict[str, Any] = {
                    "input_path": str(file_path.resolve()),
                    "variant_name": variant_name,
                    "decoded_rms": decoded_stats.get("rms"),
                    "decoded_std": decoded_stats.get("std"),
                    "decoded_low_energy_percent": decoded_stats.get("low_energy_percent_abs_le_threshold"),
                    "status": "ok",
                }
                variant_warnings: list[str] = []
                try:
                    variant_result = variant_fn(decoded_np, target_samples, runtime_standardize)
                    final_waveform = np.asarray(variant_result["waveform"], dtype=np.float32).reshape(-1)
                    if int(final_waveform.shape[0]) != target_samples:
                        raise ValueError(
                            f"Variant {variant_name} produced {final_waveform.shape[0]} samples, expected {target_samples}."
                        )
                    final_stats = _waveform_stats(final_waveform)
                    model_result = _run_model_on_waveform(
                        final_waveform,
                        audio_model=audio_model,
                        resolved_device=resolved_device,
                    )
                    metrics = _compute_cer_wer(expected_text, model_result["transcript"]) if expected_text else None

                    variant_warnings.extend(variant_result.get("warnings", []))
                    variant_warnings.extend(model_result.get("warnings", []))

                    row.update(
                        {
                            "preprocessing": {
                                "target_samples": target_samples,
                                "input_samples_before_variant": int(decoded_np.shape[0]),
                                "final_sample_count": int(final_waveform.shape[0]),
                                "details": variant_result.get("details", {}),
                                "waveform_stats": final_stats,
                            },
                            "transcript": model_result["transcript"],
                            "token_ids": model_result["token_ids"],
                            "metrics": metrics,
                            "warnings": variant_warnings,
                            "model_io": model_result["model_io"],
                            "timing": {
                                "variant_total_s": round(time.perf_counter() - row_started, 4),
                            },
                        }
                    )
                except Exception as exc:
                    row.update(
                        {
                            "status": "error",
                            "error": {
                                "code": "variant_failure",
                                "message": str(exc),
                            },
                            "warnings": variant_warnings,
                            "timing": {
                                "variant_total_s": round(time.perf_counter() - row_started, 4),
                            },
                        }
                    )
                file_entry["variants"].append(row)
                rows.append(row)
        except MediaDecodeError as exc:
            file_entry["status"] = "error"
            file_entry["error"] = {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details or {},
            }
        except Exception as exc:  # pragma: no cover - defensive
            file_entry["status"] = "error"
            file_entry["error"] = {"code": "file_failure", "message": str(exc)}
        file_entry["timing"] = {"file_total_s": round(time.perf_counter() - file_started, 4)}
        results_by_file.append(file_entry)

    payload["results_by_file"] = results_by_file
    payload["rows"] = rows
    payload["summary"] = _build_summary(rows, expected_text=expected_text)

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(_build_markdown_summary(payload), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
