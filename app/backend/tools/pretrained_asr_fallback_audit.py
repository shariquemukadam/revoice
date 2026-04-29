from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import sys
import time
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
    from app.backend.services.media_decode import decode_wav_bytes_to_float32_mono  # type: ignore
except Exception:  # pragma: no cover - direct script fallback
    from services.media_decode import decode_wav_bytes_to_float32_mono  # type: ignore


BACKEND_ORDER = ["openai_whisper", "transformers", "faster_whisper"]
KNOWN_OPENAI_WHISPER_MODELS = [
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large",
    "large-v1",
    "large-v2",
    "large-v3",
    "turbo",
]


def _now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _normalize_text_for_eval(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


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
    return {
        "expected_text_raw": expected_text,
        "predicted_text_raw": predicted_text,
        "expected_text_normalized": normalized_expected,
        "predicted_text_normalized": normalized_predicted,
        "char_distance": char_distance,
        "word_distance": word_distance,
        "expected_char_count": len(expected_chars),
        "expected_word_count": len(expected_words),
        "cer": char_distance / max(1, len(expected_chars)),
        "wer": word_distance / max(1, len(expected_words)),
    }


def _package_probe(name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(name)
    row: dict[str, Any] = {
        "available": spec is not None,
        "origin": spec.origin if spec else None,
        "version": None,
        "import_error": None,
    }
    if spec is None:
        return row

    try:
        module = importlib.import_module(name)
        row["version"] = getattr(module, "__version__", None)
    except Exception as exc:
        row["import_error"] = f"{type(exc).__name__}: {exc}"
    return row


def _default_hf_hub_cache() -> Path:
    raw = (
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or os.environ.get("TRANSFORMERS_CACHE")
    )
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "huggingface" / "hub"


def _default_openai_whisper_cache() -> Path:
    return Path.home() / ".cache" / "whisper"


def _read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


def _scan_openai_whisper_cache(cache_root: Path) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    if not cache_root.exists():
        return models

    for model_name in KNOWN_OPENAI_WHISPER_MODELS:
        candidate = cache_root / f"{model_name}.pt"
        if candidate.exists() and candidate.is_file():
            models.append(
                {
                    "model_name": model_name,
                    "path": str(candidate.resolve()),
                    "size_bytes": int(candidate.stat().st_size),
                }
            )
    return models


def _scan_hf_snapshots(hf_hub: Path) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    if not hf_hub.exists():
        return snapshots

    for model_dir in sorted(hf_hub.glob("models--*")):
        snapshot_root = model_dir / "snapshots"
        if not snapshot_root.exists():
            continue
        for snapshot in sorted(snapshot_root.glob("*")):
            if not snapshot.is_dir():
                continue
            files = sorted(p.name for p in snapshot.iterdir() if p.is_file())
            file_set = set(files)
            config = _read_json_if_present(snapshot / "config.json") or {}
            repo_id = model_dir.name.replace("models--", "").replace("--", "/")
            has_weight = any(
                name in file_set
                for name in ("pytorch_model.bin", "model.safetensors", "model.bin")
            ) or any(
                name.endswith(".bin") or name.endswith(".safetensors")
                for name in file_set
            )
            has_tokenizer = bool(
                {"tokenizer.json", "tokenizer_config.json", "vocab.json"} & file_set
            )
            has_feature_extractor = bool(
                {"preprocessor_config.json", "feature_extractor_config.json"} & file_set
            )
            model_type = config.get("model_type") if isinstance(config, dict) else None
            architectures = (
                config.get("architectures") if isinstance(config, dict) else None
            )
            is_systran_faster_whisper = repo_id.lower().startswith(
                "systran/faster-whisper"
            )
            transformers_runnable = (
                has_weight
                and has_tokenizer
                and has_feature_extractor
                and (
                    model_type in {"whisper", "wav2vec2", "hubert", "wavlm"}
                    or "whisper" in repo_id.lower()
                    or "asr" in repo_id.lower()
                )
            )
            faster_whisper_runnable = (
                is_systran_faster_whisper
                and {"config.json", "model.bin", "tokenizer.json"} <= file_set
            )
            snapshots.append(
                {
                    "repo_id": repo_id,
                    "snapshot_path": str(snapshot.resolve()),
                    "files": files,
                    "model_type": model_type,
                    "architectures": architectures,
                    "has_weight": has_weight,
                    "has_tokenizer": has_tokenizer,
                    "has_feature_extractor": has_feature_extractor,
                    "transformers_asr_candidate": transformers_runnable,
                    "faster_whisper_candidate": faster_whisper_runnable,
                }
            )
    return snapshots


def build_availability() -> dict[str, Any]:
    packages = {
        "whisper": _package_probe("whisper"),
        "transformers": _package_probe("transformers"),
        "torch": _package_probe("torch"),
        "torchaudio": _package_probe("torchaudio"),
        "faster_whisper": _package_probe("faster_whisper"),
    }
    openai_cache = _default_openai_whisper_cache()
    hf_hub = _default_hf_hub_cache()
    openai_models = _scan_openai_whisper_cache(openai_cache)
    hf_snapshots = _scan_hf_snapshots(hf_hub)
    transformers_candidates = [
        row for row in hf_snapshots if row["transformers_asr_candidate"]
    ]
    faster_whisper_candidates = [
        row for row in hf_snapshots if row["faster_whisper_candidate"]
    ]

    return {
        "packages": packages,
        "cache_roots": {
            "openai_whisper": str(openai_cache),
            "huggingface_hub": str(hf_hub),
        },
        "cached_models": {
            "openai_whisper": openai_models,
            "huggingface_snapshots": hf_snapshots,
            "transformers_asr_candidates": transformers_candidates,
            "faster_whisper_candidates": faster_whisper_candidates,
        },
        "runnable_backends_now": {
            "openai_whisper": bool(packages["whisper"]["available"] and openai_models),
            "transformers": bool(
                packages["transformers"]["available"] and transformers_candidates
            ),
            "faster_whisper": bool(
                packages["faster_whisper"]["available"] and faster_whisper_candidates
            ),
        },
    }


def _decode_wav_16k(path: Path) -> np.ndarray:
    waveform, _diag = decode_wav_bytes_to_float32_mono(
        path.read_bytes(), target_sample_rate=16_000, allow_resample=True
    )
    return np.asarray(waveform, dtype=np.float32).reshape(-1)


def _result_unavailable(
    backend: str,
    wav_path: Path,
    message: str,
    started: float,
) -> dict[str, Any]:
    return {
        "backend": backend,
        "input_path": str(wav_path.resolve()) if wav_path.exists() else str(wav_path),
        "status": "unavailable",
        "error": {"code": "backend_unavailable", "message": message},
        "timing": {"total_s": round(time.perf_counter() - started, 4)},
    }


def _result_error(
    backend: str,
    wav_path: Path,
    exc: Exception,
    started: float,
) -> dict[str, Any]:
    return {
        "backend": backend,
        "input_path": str(wav_path.resolve()) if wav_path.exists() else str(wav_path),
        "status": "error",
        "error": {"code": "asr_failure", "message": f"{type(exc).__name__}: {exc}"},
        "timing": {"total_s": round(time.perf_counter() - started, 4)},
    }


def _with_metrics(
    row: dict[str, Any],
    transcript: str,
    expected_text: str | None,
) -> dict[str, Any]:
    normalized = _normalize_text_for_eval(transcript)
    row["transcript"] = transcript
    row["normalized_transcript"] = normalized
    row["metrics"] = (
        _compute_cer_wer(expected_text, transcript) if expected_text else None
    )
    return row


def _run_openai_whisper(
    wav_path: Path,
    *,
    expected_text: str | None,
    availability: dict[str, Any],
    model_name: str | None,
    allow_download: bool,
    device: str,
    language: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    package = availability["packages"]["whisper"]
    cached = availability["cached_models"]["openai_whisper"]
    if not package["available"]:
        return _result_unavailable("openai_whisper", wav_path, "Package 'whisper' is not installed.", started)

    selected_name = model_name or (cached[0]["model_name"] if cached else "tiny")
    cache_root = Path(availability["cache_roots"]["openai_whisper"])
    selected_path = cache_root / f"{selected_name}.pt"
    loaded_from_cache = selected_path.exists()
    if not allow_download and not loaded_from_cache:
        return _result_unavailable(
            "openai_whisper",
            wav_path,
            f"OpenAI Whisper model '{selected_name}' is not cached and --allow-download was not set.",
            started,
        )

    try:
        import whisper  # type: ignore

        model = whisper.load_model(
            selected_name,
            device=device,
            download_root=str(cache_root),
        )
        audio = _decode_wav_16k(wav_path)
        options: dict[str, Any] = {"fp16": False}
        if language:
            options["language"] = language
        result = model.transcribe(audio, **options)
        transcript = str(result.get("text") or "").strip()
        row = {
            "backend": "openai_whisper",
            "input_path": str(wav_path.resolve()),
            "status": "ok",
            "model": selected_name,
            "loaded_from_cache": bool(loaded_from_cache),
            "cache_or_local_path": str(selected_path.resolve()) if loaded_from_cache else None,
            "timing": {"total_s": round(time.perf_counter() - started, 4)},
        }
        return _with_metrics(row, transcript, expected_text)
    except Exception as exc:
        return _result_error("openai_whisper", wav_path, exc, started)


def _choose_transformers_model(
    availability: dict[str, Any], requested: str | None, allow_download: bool
) -> tuple[str | None, bool, str | None]:
    if requested:
        path = Path(requested).expanduser()
        if path.exists():
            return str(path.resolve()), True, None
        if allow_download:
            return requested, False, None
        return None, False, (
            f"Transformers model '{requested}' is not a local path and --allow-download was not set."
        )

    candidates = availability["cached_models"]["transformers_asr_candidates"]
    if candidates:
        return str(candidates[0]["snapshot_path"]), True, None
    return None, False, "No locally runnable transformers ASR snapshot was found."


def _run_transformers(
    wav_path: Path,
    *,
    expected_text: str | None,
    availability: dict[str, Any],
    requested_model: str | None,
    allow_download: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    package = availability["packages"]["transformers"]
    if not package["available"]:
        return _result_unavailable("transformers", wav_path, "Package 'transformers' is not installed.", started)

    model_ref, loaded_from_cache, error = _choose_transformers_model(
        availability, requested_model, allow_download
    )
    if error or model_ref is None:
        return _result_unavailable("transformers", wav_path, str(error), started)

    try:
        if not allow_download:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import pipeline  # type: ignore

        audio = _decode_wav_16k(wav_path)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model_ref,
            tokenizer=model_ref,
            feature_extractor=model_ref,
            device=-1,
        )
        result = pipe({"array": audio, "sampling_rate": 16_000})
        transcript = str(result.get("text") if isinstance(result, dict) else result).strip()
        row = {
            "backend": "transformers",
            "input_path": str(wav_path.resolve()),
            "status": "ok",
            "model": model_ref,
            "loaded_from_cache": bool(loaded_from_cache),
            "cache_or_local_path": model_ref if loaded_from_cache else None,
            "timing": {"total_s": round(time.perf_counter() - started, 4)},
        }
        return _with_metrics(row, transcript, expected_text)
    except Exception as exc:
        return _result_error("transformers", wav_path, exc, started)


def _choose_faster_whisper_model(
    availability: dict[str, Any], requested: str | None, allow_download: bool
) -> tuple[str | None, bool, str | None]:
    if requested:
        path = Path(requested).expanduser()
        if path.exists():
            return str(path.resolve()), True, None
        if allow_download:
            return requested, False, None
        return None, False, (
            f"faster-whisper model '{requested}' is not a local path and --allow-download was not set."
        )

    candidates = availability["cached_models"]["faster_whisper_candidates"]
    if candidates:
        return str(candidates[0]["snapshot_path"]), True, None
    return None, False, "No cached Systran faster-whisper snapshot was found."


def _run_faster_whisper(
    wav_path: Path,
    *,
    expected_text: str | None,
    availability: dict[str, Any],
    requested_model: str | None,
    allow_download: bool,
    device: str,
    language: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    package = availability["packages"]["faster_whisper"]
    if not package["available"]:
        return _result_unavailable("faster_whisper", wav_path, "Package 'faster_whisper' is not installed.", started)

    model_ref, loaded_from_cache, error = _choose_faster_whisper_model(
        availability, requested_model, allow_download
    )
    if error or model_ref is None:
        return _result_unavailable("faster_whisper", wav_path, str(error), started)

    try:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(
            model_ref,
            device=device,
            compute_type="int8" if device == "cpu" else "float16",
            local_files_only=not allow_download,
        )
        segments, info = model.transcribe(
            str(wav_path),
            language=language,
            beam_size=1,
            vad_filter=False,
        )
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        row = {
            "backend": "faster_whisper",
            "input_path": str(wav_path.resolve()),
            "status": "ok",
            "model": model_ref,
            "loaded_from_cache": bool(loaded_from_cache),
            "cache_or_local_path": model_ref if loaded_from_cache else None,
            "detected_language": getattr(info, "language", None),
            "language_probability": getattr(info, "language_probability", None),
            "timing": {"total_s": round(time.perf_counter() - started, 4)},
        }
        return _with_metrics(row, transcript, expected_text)
    except Exception as exc:
        return _result_error("faster_whisper", wav_path, exc, started)


def _select_backends(raw_backend: str) -> list[str]:
    if raw_backend == "all":
        return BACKEND_ORDER
    return [raw_backend]


def _parse_expected_for(values: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(
                "--expected-for values must use PATH=TEXT, got: " + raw
            )
        path_raw, text = raw.split("=", 1)
        path_key = str(Path(path_raw.strip()).expanduser().resolve()).lower()
        mapping[path_key] = text.strip()
    return mapping


def _expected_for_path(
    wav_path: Path,
    *,
    expected_text: str | None,
    expected_by_path: dict[str, str],
) -> str | None:
    key = str(wav_path.expanduser().resolve()).lower()
    return expected_by_path.get(key) or expected_text


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    availability = build_availability()
    selected_backends = _select_backends(args.backend)
    wav_paths = [Path(p).expanduser() for p in args.wav_paths]
    expected_by_path = _parse_expected_for(args.expected_for or [])

    payload: dict[str, Any] = {
        "mode": "pretrained_asr_fallback_audit",
        "timestamp_utc": _now_utc_iso(),
        "script_path": str(THIS_FILE),
        "repo_root": str(REPO_ROOT),
        "allow_download": bool(args.allow_download),
        "selected_backends": selected_backends,
        "availability": availability,
        "expected_text": args.expected_text,
        "expected_text_by_path": expected_by_path,
        "results": [],
        "summary": None,
    }

    if args.availability_only:
        return payload

    results: list[dict[str, Any]] = []
    for wav_path in wav_paths:
        if not wav_path.exists() or not wav_path.is_file():
            for backend in selected_backends:
                results.append(
                    {
                        "backend": backend,
                        "input_path": str(wav_path),
                        "status": "error",
                        "error": {
                            "code": "missing_wav",
                            "message": "WAV path does not exist or is not a file.",
                        },
                        "timing": {"total_s": 0.0},
                    }
                )
            continue

        expected_text_for_file = _expected_for_path(
            wav_path,
            expected_text=args.expected_text,
            expected_by_path=expected_by_path,
        )
        for backend in selected_backends:
            if backend == "openai_whisper":
                results.append(
                    _run_openai_whisper(
                        wav_path,
                        expected_text=expected_text_for_file,
                        availability=availability,
                        model_name=args.whisper_model,
                        allow_download=bool(args.allow_download),
                        device=args.device,
                        language=args.language,
                    )
                )
            elif backend == "transformers":
                results.append(
                    _run_transformers(
                        wav_path,
                        expected_text=expected_text_for_file,
                        availability=availability,
                        requested_model=args.transformers_model,
                        allow_download=bool(args.allow_download),
                    )
                )
            elif backend == "faster_whisper":
                results.append(
                    _run_faster_whisper(
                        wav_path,
                        expected_text=expected_text_for_file,
                        availability=availability,
                        requested_model=args.faster_whisper_model,
                        allow_download=bool(args.allow_download),
                        device=args.device,
                        language=args.language,
                    )
                )

    ok_rows = [row for row in results if row.get("status") == "ok"]
    payload["results"] = results
    payload["summary"] = {
        "wav_count": len(wav_paths),
        "result_count": len(results),
        "ok_count": len(ok_rows),
        "unavailable_count": sum(1 for row in results if row.get("status") == "unavailable"),
        "error_count": sum(1 for row in results if row.get("status") == "error"),
        "backends_with_success": sorted(set(row["backend"] for row in ok_rows)),
        "pretrained_asr_works_locally_now": bool(ok_rows),
    }
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit local pretrained ASR fallback availability and optionally run "
            "offline/local transcript baselines. Does not replace the current CTC "
            "audio branch and does not download by default."
        )
    )
    parser.add_argument("wav_paths", nargs="*", help="One or more local WAV paths.")
    parser.add_argument(
        "--expected-text",
        default=None,
        help="Optional expected transcript used for CER/WER scoring.",
    )
    parser.add_argument(
        "--expected-for",
        action="append",
        default=[],
        help=(
            "Per-file expected transcript as PATH=TEXT. Can be repeated. "
            "Overrides --expected-text for matching resolved paths."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=["all", "openai_whisper", "transformers", "faster_whisper"],
        default="all",
        help="Backend to try. Default is safe order across all backends.",
    )
    parser.add_argument(
        "--availability-only",
        action="store_true",
        help="Only report packages and local/cached model candidates.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow model downloads for explicitly requested backends/models. Default is offline/local only.",
    )
    parser.add_argument("--json-out", default=None, help="Optional JSON output path.")
    parser.add_argument("--device", default="cpu", help="ASR device, default cpu.")
    parser.add_argument("--language", default="en", help="Language hint, default en.")
    parser.add_argument(
        "--whisper-model",
        default=None,
        help="OpenAI whisper model name. Default selects first cached model, then tiny if downloads are allowed.",
    )
    parser.add_argument(
        "--transformers-model",
        default=None,
        help="Transformers model id or local model directory. Local path required unless --allow-download is set.",
    )
    parser.add_argument(
        "--faster-whisper-model",
        default=None,
        help="faster-whisper model id or local model directory. Local path required unless --allow-download is set.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.availability_only and not args.wav_paths:
        print("Provide WAV paths or use --availability-only.", file=sys.stderr)
        return 2

    payload = run_audit(args)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
