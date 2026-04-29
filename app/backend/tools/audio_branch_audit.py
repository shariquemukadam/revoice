from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any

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


NEAR_CLIP_THRESHOLD = 0.98
LOW_ENERGY_THRESHOLD = 1e-3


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


def _read_wav_header(path: Path) -> dict[str, Any]:
    try:
        with wave.open(str(path), "rb") as wav_file:
            frame_count = int(wav_file.getnframes())
            sample_rate = int(wav_file.getframerate())
            duration_seconds = (
                float(frame_count) / float(sample_rate) if sample_rate > 0 else None
            )
            return {
                "num_channels": int(wav_file.getnchannels()),
                "sample_width_bytes": int(wav_file.getsampwidth()),
                "input_sample_rate_hz": sample_rate,
                "num_frames": frame_count,
                "compression_type": str(wav_file.getcomptype()),
                "compression_name": str(wav_file.getcompname()),
                "original_duration_seconds": duration_seconds,
            }
    except wave.Error as exc:
        return {
            "error": f"Unable to parse WAV header: {exc}",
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


def _build_prompt_candidates_for_wav(wav_path: Path) -> list[Path]:
    stem_txt = f"{wav_path.stem}.txt"
    candidates = [
        wav_path.with_suffix(".txt"),
        wav_path.parent / stem_txt,
        wav_path.parent / "prompts" / stem_txt,
        wav_path.parent / "transcripts" / stem_txt,
    ]
    if wav_path.parent.parent != wav_path.parent:
        candidates.extend(
            [
                wav_path.parent.parent / "prompts" / stem_txt,
                wav_path.parent.parent / "transcripts" / stem_txt,
            ]
        )
    if wav_path.parent.parent.parent != wav_path.parent.parent:
        candidates.extend(
            [
                wav_path.parent.parent.parent / "prompts" / stem_txt,
                wav_path.parent.parent.parent / "transcripts" / stem_txt,
            ]
        )
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(path)
    return deduped


def _try_load_prompt_for_wav(wav_path: Path) -> dict[str, Any]:
    for candidate in _build_prompt_candidates_for_wav(wav_path):
        if not candidate.exists() or not candidate.is_file():
            continue
        try:
            raw = candidate.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            continue
        if raw:
            return {
                "label_available": True,
                "label_source_path": str(candidate.resolve()),
                "label_text": raw,
            }
    return {
        "label_available": False,
        "label_source_path": None,
        "label_text": None,
    }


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


def _discover_local_assets(
    root: Path, *, limit: int, max_depth: int, max_dirs: int
) -> dict[str, Any]:
    skip_dir_names = {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "legacy_archive",
    }
    manifest_keywords = (
        "manifest",
        "transcript",
        "label",
        "metadata",
        "prompt",
    )
    manifest_suffixes = {".json", ".csv", ".tsv", ".txt", ".md"}

    wav_candidates: list[dict[str, Any]] = []
    manifest_candidates: list[dict[str, Any]] = []
    directories_scanned = 0
    scan_stopped_early = False

    if not root.exists():
        return {
            "root": str(root),
            "error": "Discovery root does not exist.",
            "wav_candidates": [],
            "manifest_candidates": [],
            "directories_scanned": 0,
            "scan_stopped_early": False,
        }

    root_resolved = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        directories_scanned += 1
        if directories_scanned > max_dirs:
            scan_stopped_early = True
            break

        current = Path(dirpath)
        try:
            rel_parts = current.relative_to(root_resolved).parts
            depth = len(rel_parts)
        except ValueError:
            depth = 0

        dirnames[:] = [d for d in dirnames if d not in skip_dir_names]
        if depth >= max_depth:
            dirnames[:] = []

        for filename in filenames:
            file_path = current / filename
            suffix = file_path.suffix.lower()
            lower_name = file_path.name.lower()

            if suffix == ".wav":
                label_hint = _try_load_prompt_for_wav(file_path)
                wav_candidates.append(
                    {
                        "path": str(file_path.resolve()),
                        "size_bytes": int(file_path.stat().st_size),
                        "label_available": bool(label_hint["label_available"]),
                        "label_source_path": label_hint["label_source_path"],
                        "label_preview": (
                            str(label_hint["label_text"])[:120]
                            if label_hint["label_text"]
                            else None
                        ),
                    }
                )
                if len(wav_candidates) >= limit:
                    scan_stopped_early = True
                    break

            if (
                suffix in manifest_suffixes
                and any(keyword in lower_name for keyword in manifest_keywords)
                and len(manifest_candidates) < max(30, limit)
            ):
                manifest_candidates.append(
                    {
                        "path": str(file_path.resolve()),
                        "size_bytes": int(file_path.stat().st_size),
                    }
                )

        if scan_stopped_early and len(wav_candidates) >= limit:
            break

    return {
        "root": str(root_resolved),
        "discover_limit": int(limit),
        "discover_max_depth": int(max_depth),
        "discover_max_dirs": int(max_dirs),
        "directories_scanned": int(directories_scanned),
        "scan_stopped_early": bool(scan_stopped_early),
        "wav_candidates": wav_candidates,
        "manifest_candidates": manifest_candidates,
    }


def _audit_single_wav(
    wav_path: Path,
    *,
    audio_model: torch.nn.Module,
    resolved_device: torch.device,
    expected_text: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    warnings: list[str] = []
    timings: dict[str, float] = {}

    result: dict[str, Any] = {
        "input_path": str(wav_path.resolve()),
        "status": "ok",
    }

    if not wav_path.exists() or not wav_path.is_file():
        return {
            "input_path": str(wav_path),
            "status": "error",
            "error": {"code": "missing_file", "message": "WAV path does not exist or is not a file."},
            "warnings": [],
            "timing": {"total_s": round(time.perf_counter() - started, 4)},
        }

    wav_header = _read_wav_header(wav_path)
    result["wav_header"] = wav_header

    try:
        t_decode = time.perf_counter()
        audio_bytes = wav_path.read_bytes()
        waveform_16k, decode_diag = decode_wav_bytes_to_float32_mono(
            audio_bytes, target_sample_rate=16_000, allow_resample=True
        )
        timings["decode_wav_s"] = round(time.perf_counter() - t_decode, 4)

        decoded_waveform = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
        decoded_stats = _waveform_stats(decoded_waveform)
        result["decoded_audio"] = {
            **decode_diag,
            "decoded_duration_seconds": (
                float(decoded_waveform.shape[0]) / float(decode_diag["output_sample_rate"])
                if int(decode_diag["output_sample_rate"]) > 0
                else None
            ),
            "waveform_stats": decoded_stats,
        }

        t_pre = time.perf_counter()
        contracts = multimodal_inference._load_contracts()
        standardize_audio = contracts["standardize_audio_robust_valid_only"]
        audio_48080 = standardize_audio(
            decoded_waveform, target_samples=multimodal_inference.AUDIO_TARGET_SAMPLES
        )
        if not isinstance(audio_48080, torch.Tensor):
            audio_48080 = torch.as_tensor(audio_48080, dtype=torch.float32)
        audio_48080 = audio_48080.to(dtype=torch.float32).reshape(-1)
        if int(audio_48080.numel()) != int(multimodal_inference.AUDIO_TARGET_SAMPLES):
            raise ValueError(
                "Preprocessing returned wrong sample count: "
                f"expected {multimodal_inference.AUDIO_TARGET_SAMPLES}, got {audio_48080.numel()}"
            )
        timings["audio_preprocess_s"] = round(time.perf_counter() - t_pre, 4)

        input_samples = int(decoded_waveform.shape[0])
        target_samples = int(multimodal_inference.AUDIO_TARGET_SAMPLES)
        if input_samples < target_samples:
            operation = "padded"
        elif input_samples > target_samples:
            operation = "truncated"
        else:
            operation = "unchanged"

        preprocessed_stats = _waveform_stats(audio_48080.detach().cpu().numpy())
        result["preprocessing"] = {
            "target_samples": target_samples,
            "input_samples": input_samples,
            "final_sample_count": int(audio_48080.numel()),
            "operation": operation,
            "delta_samples": int(target_samples - input_samples),
            "waveform_stats": preprocessed_stats,
        }

        t_forward = time.perf_counter()
        audio_batch = audio_48080.unsqueeze(0).to(
            device=resolved_device, dtype=torch.float32, non_blocking=True
        )
        with torch.inference_mode():
            with multimodal_inference._autocast_context(resolved_device):
                logits_before_fold_gpu = audio_model(audio_batch)
        timings["audio_forward_s"] = round(time.perf_counter() - t_forward, 4)

        logits_before_fold = multimodal_inference.maybe_move_to_cpu(logits_before_fold_gpu)
        undefined_mass = _estimate_undefined_class_probability_mass_before_fold(
            logits_before_fold, contract_classes=multimodal_inference.NUM_CLASSES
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

        result["model_io"] = {
            "device_used": str(resolved_device),
            "audio_checkpoint_path": str(multimodal_inference._AUDIO_CKPT_PATH.resolve()),
            "audio_target_samples_contract": int(multimodal_inference.AUDIO_TARGET_SAMPLES),
            "num_classes_contract": int(multimodal_inference.NUM_CLASSES),
            "audio_time_steps_contract": int(multimodal_inference.AUDIO_TIME_STEPS),
            "audio_logits_shape_before_fold": list(logits_before_fold.shape),
            "audio_logits_shape_after_fold": list(logits_after_fold.shape),
            "undefined_class_probability_mass_before_fold": undefined_mass,
        }
        result["decoded_output"] = {
            "transcript": transcript,
            "token_ids": [int(x) for x in token_ids],
        }

        if expected_text is not None:
            result["expected_transcript"] = expected_text
            result["metrics"] = _compute_cer_wer(expected_text, transcript)
        else:
            result["expected_transcript"] = None
            result["metrics"] = None

        timings["total_s"] = round(time.perf_counter() - started, 4)
        result["timing"] = timings
        result["warnings"] = warnings
        return result

    except MediaDecodeError as exc:
        timings["total_s"] = round(time.perf_counter() - started, 4)
        return {
            **result,
            "status": "error",
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details or {},
            },
            "warnings": warnings,
            "timing": timings,
        }
    except Exception as exc:  # pragma: no cover - defensive runtime reporting
        timings["total_s"] = round(time.perf_counter() - started, 4)
        return {
            **result,
            "status": "error",
            "error": {
                "code": "audit_failure",
                "message": str(exc),
            },
            "warnings": warnings,
            "timing": timings,
        }


def _build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    success_rows = [row for row in results if row.get("status") == "ok"]
    failed_rows = [row for row in results if row.get("status") != "ok"]

    lengths_ok = [
        (
            row.get("preprocessing", {}).get("final_sample_count")
            == multimodal_inference.AUDIO_TARGET_SAMPLES
        )
        for row in success_rows
        if isinstance(row.get("preprocessing"), dict)
    ]
    post_fold_shapes_ok = [
        (
            row.get("model_io", {}).get("audio_logits_shape_after_fold")
            == [1, multimodal_inference.AUDIO_TIME_STEPS, multimodal_inference.NUM_CLASSES]
        )
        for row in success_rows
        if isinstance(row.get("model_io"), dict)
    ]

    any_extra_classes_before_fold = any(
        (
            isinstance(row.get("model_io"), dict)
            and isinstance(row["model_io"].get("audio_logits_shape_before_fold"), list)
            and len(row["model_io"]["audio_logits_shape_before_fold"]) == 3
            and int(row["model_io"]["audio_logits_shape_before_fold"][2])
            > int(multimodal_inference.NUM_CLASSES)
        )
        for row in success_rows
    )

    cer_values = [
        float(row["metrics"]["cer"])
        for row in success_rows
        if isinstance(row.get("metrics"), dict) and row["metrics"].get("cer") is not None
    ]
    wer_values = [
        float(row["metrics"]["wer"])
        for row in success_rows
        if isinstance(row.get("metrics"), dict) and row["metrics"].get("wer") is not None
    ]

    transcripts = [row.get("decoded_output", {}).get("transcript", "") for row in success_rows]
    unique_transcripts = sorted(set(str(t) for t in transcripts if str(t)))

    return {
        "num_files": len(results),
        "num_success": len(success_rows),
        "num_failed": len(failed_rows),
        "io_consistency_checks": {
            "all_preprocessed_lengths_match_48080": bool(lengths_ok) and all(lengths_ok),
            "all_post_fold_logit_shapes_match_1x150x28": bool(post_fold_shapes_ok)
            and all(post_fold_shapes_ok),
            "any_extra_classes_before_fold_detected": any_extra_classes_before_fold,
        },
        "quality_snapshot": {
            "mean_cer_for_rows_with_expected_text": (
                float(np.mean(cer_values)) if cer_values else None
            ),
            "mean_wer_for_rows_with_expected_text": (
                float(np.mean(wer_values)) if wer_values else None
            ),
            "unique_transcript_count": len(unique_transcripts),
            "unique_transcript_examples": unique_transcripts[:10],
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Local engineering audit for audio branch model I/O. "
            "No training, no checkpoint edits, no network upload."
        )
    )
    parser.add_argument(
        "wav_paths",
        nargs="*",
        help="One or more local WAV paths to audit.",
    )
    parser.add_argument(
        "--expected-text",
        default=None,
        help=(
            "Optional expected transcript text used for CER/WER. "
            "If provided, it is applied to all supplied WAV paths."
        ),
    )
    parser.add_argument(
        "--expected-from-prompts",
        action="store_true",
        help=(
            "If enabled and --expected-text is not set, try loading expected text from "
            "nearby prompt/transcript .txt files matching WAV stem."
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for inference (default: cpu).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for full JSON diagnostics.",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Run lightweight local discovery for WAV candidates/manifests.",
    )
    parser.add_argument(
        "--discover-root",
        default=str(REPO_ROOT / "research" / "AMAC-Project1"),
        help="Root path for discovery mode.",
    )
    parser.add_argument(
        "--discover-limit",
        type=int,
        default=20,
        help="Max WAV candidates to list in discovery mode.",
    )
    parser.add_argument(
        "--discover-max-depth",
        type=int,
        default=8,
        help="Max directory depth to walk in discovery mode.",
    )
    parser.add_argument(
        "--discover-max-dirs",
        type=int,
        default=2000,
        help="Max directory count to scan before stopping discovery.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload: dict[str, Any] = {
        "mode": "audio_branch_audit",
        "timestamp_utc": _now_utc_iso(),
        "script_path": str(THIS_FILE),
        "repo_root": str(REPO_ROOT),
        "device_requested": str(args.device),
    }

    if args.discover:
        payload["discovery"] = _discover_local_assets(
            Path(args.discover_root),
            limit=max(1, int(args.discover_limit)),
            max_depth=max(1, int(args.discover_max_depth)),
            max_dirs=max(50, int(args.discover_max_dirs)),
        )
    else:
        payload["discovery"] = None

    wav_paths = [Path(p) for p in args.wav_paths]
    if not wav_paths and not args.discover:
        print("No WAV paths supplied. Provide WAV paths or use --discover.", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    if wav_paths:
        resolved_device = multimodal_inference.resolve_device(args.device)
        t_load = time.perf_counter()
        audio_model = multimodal_inference.load_audio_model(device=resolved_device)
        model_load_s = round(time.perf_counter() - t_load, 4)

        payload["checkpoint_audio_path"] = str(multimodal_inference._AUDIO_CKPT_PATH.resolve())
        payload["device_resolved"] = str(resolved_device)
        payload["model_load_s"] = model_load_s

        for wav_path in wav_paths:
            expected_text = args.expected_text
            if expected_text is None and args.expected_from_prompts:
                prompt_info = _try_load_prompt_for_wav(wav_path)
                if prompt_info.get("label_available"):
                    expected_text = str(prompt_info.get("label_text") or "")
            result = _audit_single_wav(
                wav_path,
                audio_model=audio_model,
                resolved_device=resolved_device,
                expected_text=expected_text,
            )
            results.append(result)

    payload["results"] = results
    payload["summary"] = _build_summary(results) if results else None

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
