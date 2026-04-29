from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Any


BACKEND_NAME = "faster_whisper"
MODEL_REPO_ID = "Systran/faster-whisper-base"
_MODEL_DIR_NAME = "models--Systran--faster-whisper-base"
_REQUIRED_SNAPSHOT_FILES = {"config.json", "model.bin", "tokenizer.json"}
TARGET_AWARE_OVERMATCH_TARGET_SIMILARITY = 0.9
TARGET_AWARE_OVERMATCH_BASIC_SIMILARITY = 0.6
TARGET_AWARE_OVERMATCH_WARNING = (
    "Target-aware ASR matched the displayed phrase much more strongly than free ASR; "
    "treat as assisted hypothesis, not proof of spoken content."
)

_MODEL_LOCK = Lock()
_MODEL: Any | None = None
_MODEL_PATH: Path | None = None


def _base_response() -> dict[str, Any]:
    return {
        "pretrained_asr_enabled": True,
        "pretrained_asr_status": "unavailable",
        "pretrained_asr_backend": BACKEND_NAME,
        "pretrained_asr_model": MODEL_REPO_ID,
        "pretrained_asr_decode_mode": "basic",
        "pretrained_asr_decode_options_used": {},
        "pretrained_asr_target_prompt_used": None,
        "pretrained_asr_raw_transcript": "",
        "pretrained_asr_transcript": "",
        "pretrained_asr_basic_transcript": "",
        "pretrained_asr_basic_raw_transcript": "",
        "pretrained_asr_basic_decode_options_used": {},
        "pretrained_asr_basic_timing_s": None,
        "pretrained_asr_target_transcript": "",
        "pretrained_asr_target_raw_transcript": "",
        "pretrained_asr_target_decode_options_used": {},
        "pretrained_asr_target_timing_s": None,
        "pretrained_asr_target_prompt_used": None,
        "target_aware_overmatch_risk": False,
        "target_aware_overmatch_warning": None,
        "pretrained_asr_timing_s": None,
        "pretrained_asr_warning": None,
        "pretrained_asr_error": None,
    }


def _candidate_hf_hub_roots() -> list[Path]:
    raw_roots: list[str] = []
    for env_name in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        value = os.environ.get(env_name)
        if value:
            raw_roots.append(value)

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        raw_roots.append(str(Path(hf_home) / "hub"))

    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        raw_roots.append(str(Path(user_profile) / ".cache" / "huggingface" / "hub"))

    raw_roots.append(str(Path.home() / ".cache" / "huggingface" / "hub"))

    roots: list[Path] = []
    seen: set[str] = set()
    for raw_root in raw_roots:
        try:
            resolved = Path(raw_root).expanduser().resolve()
        except OSError:
            continue
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        roots.append(resolved)
    return roots


def find_cached_faster_whisper_base_snapshot() -> Path | None:
    for hub_root in _candidate_hf_hub_roots():
        snapshot_root = hub_root / _MODEL_DIR_NAME / "snapshots"
        if not snapshot_root.exists():
            continue

        try:
            snapshots = [
                path for path in snapshot_root.iterdir()
                if path.is_dir()
            ]
        except OSError:
            continue

        snapshots.sort(
            key=lambda path: path.stat().st_mtime if path.exists() else 0.0,
            reverse=True,
        )
        for snapshot in snapshots:
            try:
                file_names = {path.name for path in snapshot.iterdir() if path.is_file()}
            except OSError:
                continue
            if _REQUIRED_SNAPSHOT_FILES <= file_names:
                return snapshot.resolve()
    return None


def _load_cached_model() -> tuple[Any | None, Path | None, str | None]:
    global _MODEL, _MODEL_PATH

    with _MODEL_LOCK:
        if _MODEL is not None and _MODEL_PATH is not None:
            return _MODEL, _MODEL_PATH, None

        snapshot = find_cached_faster_whisper_base_snapshot()
        if snapshot is None:
            return (
                None,
                None,
                "Cached Systran/faster-whisper-base snapshot was not found; "
                "pretrained ASR was skipped without downloading.",
            )

        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:
            return None, snapshot, f"faster_whisper import failed: {exc}"

        try:
            model = WhisperModel(
                str(snapshot),
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
        except Exception as exc:
            return None, snapshot, f"Cached faster-whisper model load failed: {exc}"

        _MODEL = model
        _MODEL_PATH = snapshot
        return _MODEL, _MODEL_PATH, None


def _clean_target_phrase(expected_phrase: str | None) -> str:
    return " ".join(str(expected_phrase or "").strip().split())


def _normalize_for_target_scoring(text: str | None) -> str:
    import re

    normalized = str(text or "").lower()
    normalized = re.sub(r"\bk\s*9\b", "k nine", normalized)
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\bk\s*9\b", "k nine", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _levenshtein_distance(sequence_a: list[str], sequence_b: list[str]) -> int:
    a_len = len(sequence_a)
    b_len = len(sequence_b)
    dp = [[0] * (b_len + 1) for _ in range(a_len + 1)]
    for i in range(a_len + 1):
        dp[i][0] = i
    for j in range(b_len + 1):
        dp[0][j] = j

    for i in range(1, a_len + 1):
        for j in range(1, b_len + 1):
            cost = 0 if sequence_a[i - 1] == sequence_b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return int(dp[a_len][b_len])


def _target_similarity(expected_phrase: str | None, transcript: str | None) -> float | None:
    expected = _normalize_for_target_scoring(expected_phrase)
    predicted = _normalize_for_target_scoring(transcript)
    if not expected or not predicted:
        return None
    distance = _levenshtein_distance(list(expected), list(predicted))
    cer = distance / max(1, len(expected))
    return max(0.0, 1.0 - cer)


def _supported_transcribe_options(model: Any) -> set[str]:
    try:
        import inspect

        return set(inspect.signature(model.transcribe).parameters)
    except Exception:
        return set()


def _build_transcribe_options(
    model: Any,
    *,
    decode_mode: str,
    expected_phrase: str | None,
    language: str | None,
) -> tuple[str, dict[str, Any], str | None]:
    clean_phrase = _clean_target_phrase(expected_phrase)
    requested_mode = str(decode_mode or "auto").strip().lower()
    options: dict[str, Any] = {
        "language": language or "en",
        "beam_size": 5,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "vad_filter": False,
    }
    actual_mode = "basic_free"
    target_prompt: str | None = None

    if bool(clean_phrase) and requested_mode == "target_aware":
        actual_mode = "target_aware"
        options.update(
            {
                "initial_prompt": (
                    "This is prompted speech practice. The displayed target phrase is: "
                    f"{clean_phrase}"
                ),
                "hotwords": clean_phrase,
            }
        )
        target_prompt = str(options["initial_prompt"])

    supported = _supported_transcribe_options(model)
    filtered_options = {
        key: value for key, value in options.items()
        if not supported or key in supported
    }
    if "initial_prompt" not in filtered_options:
        target_prompt = None
    return actual_mode, filtered_options, target_prompt


def _run_single_decode(
    model: Any,
    wav_path: Path,
    *,
    decode_mode: str,
    expected_phrase: str | None,
    language: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    actual_mode, transcribe_options, target_prompt = _build_transcribe_options(
        model,
        decode_mode=decode_mode,
        expected_phrase=expected_phrase,
        language=language,
    )
    segments, _info = model.transcribe(
        str(wav_path),
        **transcribe_options,
    )
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    return {
        "decode_mode": actual_mode,
        "decode_options_used": dict(transcribe_options),
        "target_prompt_used": target_prompt,
        "raw_transcript": transcript,
        "transcript": transcript,
        "timing_s": round(time.perf_counter() - started, 4),
    }


def run_pretrained_asr_on_wav_path(
    wav_path: str | Path,
    *,
    language: str | None = None,
    expected_phrase: str | None = None,
    decode_mode: str = "auto",
) -> dict[str, Any]:
    started = time.perf_counter()
    response = _base_response()
    path = Path(wav_path)

    if not path.exists():
        response["pretrained_asr_status"] = "error"
        response["pretrained_asr_error"] = f"WAV path does not exist: {path}"
        response["pretrained_asr_timing_s"] = round(time.perf_counter() - started, 4)
        return response

    model, _snapshot, load_error = _load_cached_model()
    if load_error or model is None:
        response["pretrained_asr_warning"] = load_error or "Pretrained ASR model unavailable."
        response["pretrained_asr_timing_s"] = round(time.perf_counter() - started, 4)
        return response

    try:
        clean_phrase = _clean_target_phrase(expected_phrase)
        basic_result = _run_single_decode(
            model,
            path,
            decode_mode="basic",
            expected_phrase=None,
            language=language,
        )
        response["pretrained_asr_basic_transcript"] = basic_result["transcript"]
        response["pretrained_asr_basic_raw_transcript"] = basic_result["raw_transcript"]
        response["pretrained_asr_basic_decode_options_used"] = basic_result[
            "decode_options_used"
        ]
        response["pretrained_asr_basic_timing_s"] = basic_result["timing_s"]

        requested_mode = str(decode_mode or "auto").strip().lower()
        should_run_target = bool(clean_phrase) and requested_mode in {
            "auto",
            "target_aware",
            "dual_basic_and_target_aware",
        }
        if should_run_target:
            target_result = _run_single_decode(
                model,
                path,
                decode_mode="target_aware",
                expected_phrase=clean_phrase,
                language=language,
            )
            response["pretrained_asr_decode_mode"] = "dual_basic_and_target_aware"
            response["pretrained_asr_target_transcript"] = target_result["transcript"]
            response["pretrained_asr_target_raw_transcript"] = target_result[
                "raw_transcript"
            ]
            response["pretrained_asr_target_decode_options_used"] = target_result[
                "decode_options_used"
            ]
            response["pretrained_asr_target_timing_s"] = target_result["timing_s"]
            response["pretrained_asr_target_prompt_used"] = target_result[
                "target_prompt_used"
            ]

            # Backward-compatible fields remain mapped to the assisted target-aware
            # decode, but callers should use the explicit basic/target fields.
            response["pretrained_asr_decode_options_used"] = target_result[
                "decode_options_used"
            ]
            response["pretrained_asr_target_prompt_used"] = target_result[
                "target_prompt_used"
            ]
            response["pretrained_asr_raw_transcript"] = target_result["raw_transcript"]
            response["pretrained_asr_transcript"] = target_result["transcript"]

            basic_similarity = _target_similarity(
                clean_phrase, basic_result["transcript"]
            )
            target_similarity = _target_similarity(
                clean_phrase, target_result["transcript"]
            )
            if (
                target_similarity is not None
                and basic_similarity is not None
                and target_similarity >= TARGET_AWARE_OVERMATCH_TARGET_SIMILARITY
                and basic_similarity <= TARGET_AWARE_OVERMATCH_BASIC_SIMILARITY
            ):
                response["target_aware_overmatch_risk"] = True
                response["target_aware_overmatch_warning"] = (
                    TARGET_AWARE_OVERMATCH_WARNING
                )
        else:
            response["pretrained_asr_decode_mode"] = "basic_free"
            response["pretrained_asr_decode_options_used"] = basic_result[
                "decode_options_used"
            ]
            response["pretrained_asr_raw_transcript"] = basic_result["raw_transcript"]
            response["pretrained_asr_transcript"] = basic_result["transcript"]

        response["pretrained_asr_status"] = "ok"
        response["pretrained_asr_timing_s"] = round(time.perf_counter() - started, 4)
        return response
    except Exception as exc:
        response["pretrained_asr_status"] = "error"
        response["pretrained_asr_error"] = str(exc)
        response["pretrained_asr_timing_s"] = round(time.perf_counter() - started, 4)
        return response


def run_pretrained_asr_on_wav_bytes(
    wav_bytes: bytes,
    *,
    filename: str | None = None,
    language: str | None = None,
    expected_phrase: str | None = None,
    decode_mode: str = "auto",
) -> dict[str, Any]:
    response = _base_response()
    if not wav_bytes:
        response["pretrained_asr_status"] = "error"
        response["pretrained_asr_error"] = "No WAV bytes were provided for pretrained ASR."
        response["pretrained_asr_timing_s"] = 0.0
        return response

    temp_path: str | None = None
    try:
        suffix = Path(filename or "input.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(
            prefix="amac_pretrained_asr_",
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_file.write(wav_bytes)
            temp_path = temp_file.name

        return run_pretrained_asr_on_wav_path(
            temp_path,
            language=language,
            expected_phrase=expected_phrase,
            decode_mode=decode_mode,
        )
    except Exception as exc:
        response["pretrained_asr_status"] = "error"
        response["pretrained_asr_error"] = str(exc)
        response["pretrained_asr_timing_s"] = None
        return response
    finally:
        if temp_path:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except OSError:
                pass
