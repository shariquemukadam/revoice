from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np


THIS_FILE = Path(__file__).resolve()
BACKEND_ROOT = THIS_FILE.parents[1]
REPO_ROOT = THIS_FILE.parents[3]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

try:
    from app.backend.tools import audio_branch_audit as branch_audit  # type: ignore
except Exception:  # pragma: no cover - import fallback for direct script execution
    import audio_branch_audit as branch_audit  # type: ignore


LOW_ENERGY_THRESHOLD = 1e-3


def _now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _probe_recording_libraries() -> dict[str, bool]:
    return {
        "sounddevice_available": bool(importlib.util.find_spec("sounddevice")),
        "pyaudio_available": bool(importlib.util.find_spec("pyaudio")),
    }


def _parse_device_arg(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return text


def _to_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except Exception:
        return None
    if math.isfinite(parsed):
        return parsed
    return None


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _safe_device_label(device: Any) -> str:
    if device is None:
        return "default"
    return str(device)


def _waveform_stats(samples: np.ndarray, sample_rate_hz: int) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    count = int(arr.shape[0])
    if count <= 0:
        return {
            "num_samples": 0,
            "sample_rate_hz": int(sample_rate_hz),
            "duration_seconds": 0.0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "rms": None,
            "peak_abs": None,
            "low_energy_threshold": LOW_ENERGY_THRESHOLD,
            "low_energy_percent_abs_le_threshold": None,
        }

    abs_arr = np.abs(arr)
    low_energy_count = int(np.count_nonzero(abs_arr <= LOW_ENERGY_THRESHOLD))
    return {
        "num_samples": count,
        "sample_rate_hz": int(sample_rate_hz),
        "duration_seconds": float(count / float(sample_rate_hz)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "rms": float(math.sqrt(float(np.mean(np.square(arr))))),
        "peak_abs": float(np.max(abs_arr)),
        "low_energy_threshold": LOW_ENERGY_THRESHOLD,
        "low_energy_percent_abs_le_threshold": float(low_energy_count / count),
    }


def _write_wav_pcm16(path: Path, mono_samples: np.ndarray, sample_rate_hz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(mono_samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate_hz))
        wav_file.writeframes(pcm16.tobytes())


def _resolve_sample_rate_for_device(
    sd_module: Any,
    requested_sample_rate: int,
    device: int | str | None,
) -> tuple[int, str]:
    if requested_sample_rate > 0:
        return int(requested_sample_rate), "requested"

    try:
        if device is None:
            default_input_index = _to_int(sd_module.default.device[0])
            if default_input_index is None or default_input_index < 0:
                return 48_000, "fallback_48000_no_default_input_device"
            device_info = sd_module.query_devices(default_input_index, "input")
        else:
            device_info = sd_module.query_devices(device, "input")
        default_sr = _to_float(device_info.get("default_samplerate"))
        if default_sr is None or default_sr <= 0:
            return 48_000, "fallback_48000_no_valid_default_samplerate"
        return int(round(default_sr)), "device_default"
    except Exception:
        return 48_000, "fallback_48000_device_query_failed"


def _record_with_sounddevice(
    *,
    duration_seconds: float,
    sample_rate_hz: int,
    device: int | str | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    import sounddevice as sd

    frames = max(1, int(round(duration_seconds * float(sample_rate_hz))))
    last_error: Exception | None = None
    used_channels: int | None = None
    recorded: np.ndarray | None = None
    downmixed_to_mono = False
    warnings: list[str] = []

    for channels in (1, 2):
        try:
            buffer = sd.rec(
                frames,
                samplerate=int(sample_rate_hz),
                channels=channels,
                dtype="float32",
                device=device,
            )
            sd.wait()
            recorded = np.asarray(buffer, dtype=np.float32)
            used_channels = int(channels)
            break
        except Exception as exc:
            last_error = exc
            continue

    if recorded is None or used_channels is None:
        raise RuntimeError(
            "Unable to record with sounddevice using mono or stereo channel requests."
            + (f" Last error: {last_error}" if last_error else "")
        )

    if recorded.ndim == 2 and recorded.shape[1] > 1:
        mono = np.mean(recorded, axis=1, dtype=np.float32)
        downmixed_to_mono = True
        warnings.append("Recorded stereo input and downmixed to mono.")
    elif recorded.ndim == 2:
        mono = recorded[:, 0].astype(np.float32)
    else:
        mono = recorded.reshape(-1).astype(np.float32)

    metadata = {
        "backend": "sounddevice",
        "requested_duration_seconds": float(duration_seconds),
        "requested_sample_rate_hz": int(sample_rate_hz),
        "requested_device": _safe_device_label(device),
        "captured_frame_count": int(frames),
        "captured_channels": int(used_channels),
        "downmixed_to_mono": bool(downmixed_to_mono),
        "warnings": warnings,
    }
    return mono, metadata


def _list_input_devices_sounddevice() -> dict[str, Any]:
    import sounddevice as sd

    devices = sd.query_devices()
    default_input_index = _to_int(sd.default.device[0]) if sd.default.device is not None else None

    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(devices):
        max_input = _to_int(raw.get("max_input_channels")) or 0
        if max_input <= 0:
            continue
        rows.append(
            {
                "index": int(idx),
                "name": str(raw.get("name", "")),
                "max_input_channels": int(max_input),
                "default_samplerate": _to_float(raw.get("default_samplerate")),
                "is_default_input": bool(default_input_index == idx),
            }
        )
    return {
        "backend": "sounddevice",
        "default_input_device_index": default_input_index,
        "input_devices": rows,
    }


def _run_audio_branch_audit(
    wav_path: Path,
    *,
    expected_text: str | None,
    torch_device: str,
) -> dict[str, Any]:
    resolved_device = branch_audit.multimodal_inference.resolve_device(torch_device)
    model = branch_audit.multimodal_inference.load_audio_model(device=resolved_device)
    return branch_audit._audit_single_wav(
        wav_path,
        audio_model=model,
        resolved_device=resolved_device,
        expected_text=expected_text,
    )


def _print_concise_summary(payload: dict[str, Any]) -> None:
    source = payload.get("audio_source", {})
    audit = payload.get("audit_result", {})
    decoded_stats = (
        audit.get("decoded_audio", {}).get("waveform_stats", {})
        if isinstance(audit, dict)
        else {}
    )
    metrics = audit.get("metrics") if isinstance(audit, dict) else None
    decoded_output = audit.get("decoded_output", {}) if isinstance(audit, dict) else {}
    warnings = []
    warnings.extend(source.get("warnings") or [])
    warnings.extend(audit.get("warnings") or [])

    print("saved_wav_path:", str(payload.get("wav_path", "n/a")))
    print("duration_seconds:", source.get("duration_seconds", "n/a"))
    print("decoded_rms:", decoded_stats.get("rms"))
    print(
        "decoded_low_energy_percent:",
        decoded_stats.get("low_energy_percent_abs_le_threshold"),
    )
    print("transcript:", decoded_output.get("transcript", ""))
    if isinstance(metrics, dict):
        print("cer:", metrics.get("cer"))
        print("wer:", metrics.get("wer"))
    else:
        print("cer:", "n/a")
        print("wer:", "n/a")
    print("warnings:", json.dumps(warnings))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record local microphone audio outside browser and run the existing "
            "audio branch audit path on the resulting WAV."
        )
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.005,
        help="Recording duration in seconds (default: 3.005).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=48_000,
        help=(
            "Recording sample rate in Hz (default: 48000). "
            "Use <=0 to request device default sample rate."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Recording input device index or name (sounddevice backend).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available input devices if recording backend supports it.",
    )
    parser.add_argument(
        "--expected-text",
        default=None,
        help="Optional expected transcript for CER/WER scoring.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for full JSON diagnostics.",
    )
    parser.add_argument(
        "--wav-out",
        default=str(REPO_ROOT / "docs" / "local_mic_capture_latest.wav"),
        help=(
            "Output WAV path for captured microphone audio "
            "(default: docs/local_mic_capture_latest.wav)."
        ),
    )
    parser.add_argument(
        "--audit-only",
        default=None,
        help="Skip recording and audit an existing WAV path.",
    )
    parser.add_argument(
        "--torch-device",
        default="cpu",
        help="Torch inference device for audio audit path (default: cpu).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    libs = _probe_recording_libraries()
    payload: dict[str, Any] = {
        "mode": "local_mic_audio_audit",
        "timestamp_utc": _now_utc_iso(),
        "script_path": str(THIS_FILE),
        "repo_root": str(REPO_ROOT),
        "recording_library_availability": libs,
        "arguments": {
            "duration": float(args.duration),
            "sample_rate": int(args.sample_rate),
            "device": args.device,
            "list_devices": bool(args.list_devices),
            "expected_text": args.expected_text,
            "json_out": args.json_out,
            "wav_out": args.wav_out,
            "audit_only": args.audit_only,
            "torch_device": args.torch_device,
        },
    }

    if args.list_devices:
        if libs["sounddevice_available"]:
            try:
                payload["input_devices"] = _list_input_devices_sounddevice()
            except Exception as exc:
                payload["input_devices"] = {
                    "error": f"Failed to list input devices: {exc}"
                }
        else:
            payload["input_devices"] = {
                "error": "sounddevice is unavailable; cannot list input devices."
            }

    if args.list_devices and args.audit_only is None:
        print(json.dumps(payload, indent=2))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    wav_path: Path
    audio_source: dict[str, Any] = {}
    source_warnings: list[str] = []

    if args.audit_only:
        wav_path = Path(args.audit_only).expanduser().resolve()
        if not wav_path.exists():
            payload["status"] = "error"
            payload["error"] = {
                "code": "missing_audit_only_wav",
                "message": f"Audit-only WAV does not exist: {wav_path}",
            }
            print(json.dumps(payload, indent=2))
            if args.json_out:
                out_path = Path(args.json_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return 2
        audio_source = {
            "source": "audit_only_existing_wav",
            "duration_seconds": None,
            "warnings": [],
        }
    else:
        if not libs["sounddevice_available"]:
            payload["status"] = "error"
            payload["error"] = {
                "code": "missing_recording_dependency",
                "message": (
                    "No supported microphone recording backend is available in this venv. "
                    "Use --audit-only with an existing WAV. "
                    "Recommended capture tools: Windows Voice Recorder or Audacity."
                ),
            }
            print(json.dumps(payload, indent=2))
            if args.json_out:
                out_path = Path(args.json_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return 2

        import sounddevice as sd

        device = _parse_device_arg(args.device)
        chosen_sample_rate_hz, sample_rate_source = _resolve_sample_rate_for_device(
            sd_module=sd,
            requested_sample_rate=int(args.sample_rate),
            device=device,
        )
        mono_samples, capture_meta = _record_with_sounddevice(
            duration_seconds=max(0.1, float(args.duration)),
            sample_rate_hz=chosen_sample_rate_hz,
            device=device,
        )
        wav_path = Path(args.wav_out).expanduser().resolve()
        _write_wav_pcm16(wav_path, mono_samples, chosen_sample_rate_hz)
        capture_stats = _waveform_stats(mono_samples, chosen_sample_rate_hz)
        source_warnings.extend(capture_meta.get("warnings", []))
        audio_source = {
            "source": "recorded_microphone",
            "recording_backend": capture_meta.get("backend"),
            "duration_seconds": capture_stats.get("duration_seconds"),
            "sample_rate_hz": chosen_sample_rate_hz,
            "sample_rate_source": sample_rate_source,
            "device_requested": _safe_device_label(device),
            "captured_channels": capture_meta.get("captured_channels"),
            "downmixed_to_mono": capture_meta.get("downmixed_to_mono"),
            "waveform_stats": capture_stats,
            "warnings": source_warnings,
        }

    audit_result = _run_audio_branch_audit(
        wav_path=wav_path,
        expected_text=args.expected_text,
        torch_device=str(args.torch_device),
    )

    payload["status"] = str(audit_result.get("status", "unknown"))
    payload["wav_path"] = str(wav_path)
    payload["audio_source"] = audio_source
    payload["audit_result"] = audit_result
    payload["summary"] = {
        "transcript": (
            audit_result.get("decoded_output", {}).get("transcript")
            if isinstance(audit_result, dict)
            else None
        ),
        "cer": (
            audit_result.get("metrics", {}).get("cer")
            if isinstance(audit_result.get("metrics"), dict)
            else None
        ),
        "wer": (
            audit_result.get("metrics", {}).get("wer")
            if isinstance(audit_result.get("metrics"), dict)
            else None
        ),
        "decoded_rms": (
            audit_result.get("decoded_audio", {})
            .get("waveform_stats", {})
            .get("rms")
        ),
        "decoded_low_energy_percent_abs_le_threshold": (
            audit_result.get("decoded_audio", {})
            .get("waveform_stats", {})
            .get("low_energy_percent_abs_le_threshold")
        ),
        "warnings": source_warnings + list(audit_result.get("warnings", [])),
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _print_concise_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

