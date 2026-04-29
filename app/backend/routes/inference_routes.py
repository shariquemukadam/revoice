from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

try:
    from .. import inference as multimodal_inference  # type: ignore
    from ..services.media_decode import (
        MediaDecodeError,
        compute_audio_quality_summary,
        decode_media_audio_bytes_to_float32_mono,
        decode_wav_bytes_to_float32_mono,
        encode_float32_mono_as_wav_bytes,
        validate_video_upload_metadata,
    )
    from ..services.pretrained_asr_fallback import run_pretrained_asr_on_wav_bytes
    from ..services.segmentation import summarize_segment_plan
    from ..services.video_preprocess import (
        VideoPreprocessError,
        get_video_preprocess_capabilities,
        preprocess_video_to_lip_frames,
    )
except ImportError:
    import inference as multimodal_inference  # type: ignore
    from services.media_decode import (  # type: ignore
        MediaDecodeError,
        compute_audio_quality_summary,
        decode_media_audio_bytes_to_float32_mono,
        decode_wav_bytes_to_float32_mono,
        encode_float32_mono_as_wav_bytes,
        validate_video_upload_metadata,
    )
    from services.pretrained_asr_fallback import run_pretrained_asr_on_wav_bytes  # type: ignore
    from services.segmentation import summarize_segment_plan  # type: ignore
    from services.video_preprocess import (  # type: ignore
        VideoPreprocessError,
        get_video_preprocess_capabilities,
        preprocess_video_to_lip_frames,
    )


router = APIRouter(tags=["inference"])


class MultimodalInferenceRequest(BaseModel):
    # Preferred backend contract: already-decoded arrays.
    audio: list[float] | None = Field(
        default=None,
        description="Raw mono PCM samples (float-like), expected ~16 kHz source.",
    )
    video_frames: list[Any] | None = Field(
        default=None,
        description="Video frame payload as nested lists, shape [N,H,W] or [N,1,H,W]/[N,H,W,1].",
    )
    video_timestamps: list[float] | None = Field(
        default=None,
        description="Optional per-frame timestamps in milliseconds, length N.",
    )

    # Fusion/device options.
    device: str | None = None
    alpha: float = 0.5
    tau_a: float = 1.0
    tau_v: float = 1.0
    beta_a: float = 0.0
    beta_v: float = 0.0


def _raise_api_error(
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    raise HTTPException(
        status_code=status_code,
        detail={
            "status": "error",
            "code": code,
            "message": message,
            "details": details or {},
        },
    )


@router.get("/api/inference/health")
async def inference_health(load_models: bool = False, device: str | None = None):
    audio_ckpt = multimodal_inference._AUDIO_CKPT_PATH.resolve()
    video_ckpt = multimodal_inference._VIDEO_CKPT_PATH.resolve()
    cache_keys = [
        f"{name}@{dev}" for (name, dev) in multimodal_inference._MODEL_CACHE.keys()
    ]

    response: dict[str, Any] = {
        "status": "ok",
        "inference_module_imported": True,
        "checkpoints": {
            "audio_path": str(audio_ckpt),
            "video_path": str(video_ckpt),
            "audio_exists": audio_ckpt.exists(),
            "video_exists": video_ckpt.exists(),
        },
        "models_cached": cache_keys,
        "models_loaded": bool(cache_keys),
    }

    if load_models:
        try:
            target_device = device if device is not None else None
            multimodal_inference.load_audio_model(device=target_device)
            multimodal_inference.load_video_model(device=target_device)
            response["models_loaded"] = True
            response["models_cached"] = [
                f"{name}@{dev}" for (name, dev) in multimodal_inference._MODEL_CACHE.keys()
            ]
        except FileNotFoundError as exc:
            _raise_api_error(
                status_code=500,
                code="checkpoint_missing",
                message=str(exc),
            )
        except (ImportError, ModuleNotFoundError) as exc:
            _raise_api_error(
                status_code=500,
                code="model_import_failure",
                message=str(exc),
            )
        except Exception as exc:
            _raise_api_error(
                status_code=500,
                code="model_load_failure",
                message=str(exc),
            )

    return response


@router.post("/api/inference/multimodal")
async def multimodal_inference_endpoint(payload: MultimodalInferenceRequest):
    if payload.audio is None:
        _raise_api_error(
            status_code=400,
            code="missing_audio",
            message="Missing required field 'audio'.",
        )
    if payload.video_frames is None:
        _raise_api_error(
            status_code=400,
            code="missing_video",
            message="Missing required field 'video_frames'.",
        )

    try:
        audio_np = np.asarray(payload.audio, dtype=np.float32)
    except Exception as exc:
        _raise_api_error(
            status_code=422,
            code="invalid_audio_format",
            message=f"Unable to parse 'audio' as numeric array: {exc}",
        )

    try:
        video_np = np.asarray(payload.video_frames, dtype=np.float32)
    except Exception as exc:
        _raise_api_error(
            status_code=422,
            code="invalid_video_format",
            message=f"Unable to parse 'video_frames' as numeric array: {exc}",
        )

    if audio_np.size == 0:
        _raise_api_error(
            status_code=400,
            code="missing_audio",
            message="'audio' must contain at least one sample.",
        )
    if video_np.size == 0 or video_np.ndim < 3:
        _raise_api_error(
            status_code=400,
            code="missing_video",
            message="'video_frames' must contain at least one frame and valid frame dimensions.",
        )

    timestamps_np = None
    if payload.video_timestamps is not None:
        try:
            timestamps_np = np.asarray(payload.video_timestamps, dtype=np.float32).reshape(
                -1
            )
        except Exception as exc:
            _raise_api_error(
                status_code=422,
                code="invalid_video_timestamps",
                message=f"Unable to parse 'video_timestamps' as float array: {exc}",
            )
        if timestamps_np.size != int(video_np.shape[0]):
            _raise_api_error(
                status_code=400,
                code="video_timestamp_length_mismatch",
                message=(
                    "video_timestamps length must match number of frames: "
                    f"{timestamps_np.size} != {int(video_np.shape[0])}"
                ),
            )

    try:
        result = multimodal_inference.run_inference(
            audio=audio_np,
            video_frames=video_np,
            video_timestamps=timestamps_np,
            device=payload.device,
            alpha=payload.alpha,
            tau_a=payload.tau_a,
            tau_v=payload.tau_v,
            beta_a=payload.beta_a,
            beta_v=payload.beta_v,
        )
    except FileNotFoundError as exc:
        _raise_api_error(
            status_code=500,
            code="checkpoint_missing",
            message=str(exc),
        )
    except (ImportError, ModuleNotFoundError) as exc:
        _raise_api_error(
            status_code=500,
            code="model_import_failure",
            message=str(exc),
        )
    except ValueError as exc:
        _raise_api_error(
            status_code=422,
            code="preprocessing_or_shape_validation_failed",
            message=str(exc),
        )
    except RuntimeError as exc:
        error_text = str(exc)
        if "out of memory" in error_text.lower():
            _raise_api_error(
                status_code=503,
                code="inference_oom",
                message=error_text,
            )
        _raise_api_error(
            status_code=500,
            code="inference_runtime_failure",
            message=error_text,
        )
    except Exception as exc:
        _raise_api_error(
            status_code=500,
            code="inference_failure",
            message=str(exc),
        )

    return {
        "status": "ok",
        "transcript": result.get("transcript"),
        "audio_transcript": result.get("audio_transcript"),
        "video_transcript": result.get("video_transcript"),
        "fused_transcript": result.get("fused_transcript"),
        "audio_token_ids": result.get("audio_token_ids"),
        "video_token_ids": result.get("video_token_ids"),
        "fused_token_ids": result.get("fused_token_ids"),
        "audio_logits_shape": result.get("audio_logits_shape"),
        "video_logits_shape": result.get("video_logits_shape"),
        "fused_logits_or_log_probs_shape": result.get("fused_logits_or_log_probs_shape"),
        "device": result.get("device"),
        "warnings": result.get("warnings"),
        "timing": result.get("timing"),
    }


def _is_probably_wav(audio_file: UploadFile) -> bool:
    content_type = (audio_file.content_type or "").lower()
    filename = (audio_file.filename or "").lower()
    return (
        filename.endswith(".wav")
        and content_type
        in {
            "",
            "application/octet-stream",
            "audio/wav",
            "audio/wave",
            "audio/x-wav",
            "audio/vnd.wave",
        }
    ) or filename.endswith(".wav") and not content_type


def _video_suffix_from_upload(video_file: UploadFile) -> str:
    extension = Path(video_file.filename or "").suffix.lower()
    if extension:
        return extension
    content_type = (video_file.content_type or "").lower()
    if "mp4" in content_type:
        return ".mp4"
    if "webm" in content_type:
        return ".webm"
    if "quicktime" in content_type:
        return ".mov"
    return ".webm"


def _audio_content_type_for_extracted_wav() -> str:
    return "audio/wav"


def _video_failure_reason_from_code(code: str) -> str:
    if code == "raw_video_lip_preprocess_unavailable":
        return "dependency_missing"
    return code


def _video_error_message_from_code(code: str, default_message: str) -> str:
    if code == "no_face_or_mouth_detected":
        return "Video preprocessing ran, but no usable face/mouth ROI was detected."
    if code == "raw_video_lip_preprocess_unavailable":
        return (
            "Raw video lip preprocessing is unavailable because MediaPipe is not installed or not configured."
        )
    return default_message


def _visual_effort_fields(video_meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "lip_tracking_quality_score": video_meta.get("lip_tracking_quality_score"),
        "lip_motion_score": video_meta.get("lip_motion_score"),
        "lip_active_frame_ratio": video_meta.get("lip_active_frame_ratio"),
        "visual_effort_score": video_meta.get("visual_effort_score"),
        "visual_effort_label": video_meta.get("visual_effort_label"),
        "visual_effort_warning": video_meta.get("visual_effort_warning"),
    }


@router.post("/api/inference/video/preprocess-check")
async def video_preprocess_check_endpoint(video_file: UploadFile | None = File(default=None)):
    if video_file is None:
        _raise_api_error(
            status_code=400,
            code="missing_video_file",
            message="Missing multipart field 'video_file'.",
        )

    try:
        video_bytes = await video_file.read()
    except Exception as exc:
        _raise_api_error(
            status_code=400,
            code="invalid_video_upload",
            message=f"Failed to read uploaded video_file: {exc}",
        )

    capabilities = get_video_preprocess_capabilities()
    suffix = _video_suffix_from_upload(video_file)

    try:
        preprocessed = preprocess_video_to_lip_frames(
            video_bytes=video_bytes,
            suffix=suffix,
            target_size=64,
        )
    except VideoPreprocessError as exc:
        details = {
            "filename": video_file.filename,
            "content_type": video_file.content_type,
            "mediapipe_available": bool(capabilities["mediapipe_available"]),
            "lip_preprocessing_available": bool(
                capabilities["lip_preprocessing_available"]
            ),
        }
        if exc.details:
            details.update(exc.details)
        _raise_api_error(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=details,
        )
    except Exception as exc:
        _raise_api_error(
            status_code=500,
            code="video_preprocess_failure",
            message=f"Unexpected video preprocessing failure: {exc}",
            details={
                "filename": video_file.filename,
                "content_type": video_file.content_type,
            },
        )

    diagnostics = preprocessed["diagnostics"]
    return {
        "status": "ok",
        "filename": video_file.filename,
        "content_type": video_file.content_type,
        "decoded_frame_count": diagnostics.get("decoded_frame_count"),
        "fps": diagnostics.get("fps"),
        "duration_estimate_ms": diagnostics.get("duration_estimate_ms"),
        "timestamp_availability": diagnostics.get("timestamp_availability"),
        "timestamp_count": diagnostics.get("timestamp_count"),
        "mediapipe_available": bool(capabilities["mediapipe_available"]),
        "lip_preprocessing_available": bool(capabilities["lip_preprocessing_available"]),
        "lip_preprocess_diagnostics": diagnostics,
        "inference_executed": False,
    }


@router.post("/api/inference/multimodal/upload")
async def multimodal_inference_upload_placeholder(
    audio_file: UploadFile | None = File(default=None),
    video_file: UploadFile | None = File(default=None),
    alpha: float = Form(default=0.5),
    tau_a: float = Form(default=1.0),
    tau_v: float = Form(default=1.0),
    beta_a: float = Form(default=0.0),
    beta_v: float = Form(default=0.0),
    enable_pretrained_asr: bool = Form(default=False),
    expected_phrase: str | None = Form(default=None),
):
    if audio_file is None and video_file is None:
        _raise_api_error(
            status_code=400,
            code="missing_media_file",
            message="Upload requires either audio_file WAV or a video_file with an audio track.",
        )

    video_bytes: bytes | None = None
    video_suffix: str | None = None
    if video_file is not None:
        try:
            video_bytes = await video_file.read()
        except Exception as exc:
            _raise_api_error(
                status_code=400,
                code="invalid_video_upload",
                message=f"Failed to read uploaded video_file: {exc}",
            )
        video_suffix = _video_suffix_from_upload(video_file)

    audio_bytes_for_asr: bytes | None = None
    audio_filename: str | None = None
    audio_content_type: str | None = None

    if audio_file is not None and not _is_probably_wav(audio_file):
        _raise_api_error(
            status_code=415,
            code="unsupported_audio_format",
            message=(
                "Upload route accepts WAV for audio_file, or a single video_file "
                "with an extractable audio track."
            ),
            details={
                "filename": audio_file.filename,
                "content_type": audio_file.content_type,
            },
        )

    if audio_file is not None:
        try:
            uploaded_audio_bytes = await audio_file.read()
        except Exception as exc:
            _raise_api_error(
                status_code=400,
                code="invalid_audio_upload",
                message=f"Failed to read uploaded audio_file: {exc}",
            )

        try:
            waveform_16k, audio_diag = decode_wav_bytes_to_float32_mono(
                uploaded_audio_bytes, target_sample_rate=16_000, allow_resample=True
            )
        except MediaDecodeError as exc:
            _raise_api_error(
                status_code=exc.status_code,
                code=exc.code,
                message=exc.message,
                details=exc.details,
            )
        except Exception as exc:
            _raise_api_error(
                status_code=500,
                code="audio_decode_failure",
                message=f"Unexpected audio decode failure: {exc}",
            )

        audio_bytes_for_asr = uploaded_audio_bytes
        audio_filename = audio_file.filename
        audio_content_type = audio_file.content_type
    else:
        assert video_file is not None
        assert video_bytes is not None
        try:
            waveform_16k, audio_diag = decode_media_audio_bytes_to_float32_mono(
                video_bytes,
                suffix=video_suffix or ".webm",
                target_sample_rate=16_000,
            )
        except MediaDecodeError as exc:
            _raise_api_error(
                status_code=exc.status_code,
                code=exc.code,
                message=exc.message,
                details={
                    **(exc.details or {}),
                    "video_filename": video_file.filename,
                    "video_content_type": video_file.content_type,
                },
            )
        except Exception as exc:
            _raise_api_error(
                status_code=500,
                code="media_audio_decode_failure",
                message=f"Unexpected media audio decode failure: {exc}",
                details={
                    "video_filename": video_file.filename,
                    "video_content_type": video_file.content_type,
                },
            )

        audio_bytes_for_asr = encode_float32_mono_as_wav_bytes(
            waveform_16k, sample_rate=16_000
        )
        audio_filename = f"{Path(video_file.filename or 'recorded_attempt').stem}_extracted.wav"
        audio_content_type = _audio_content_type_for_extracted_wav()

    audio_quality = compute_audio_quality_summary(waveform_16k, sample_rate=16_000)
    audio_response = {
        "filename": audio_filename,
        "content_type": audio_content_type,
        **audio_diag,
        "audio_quality": audio_quality,
    }

    response: dict[str, Any] = {
        "status": "ok",
        "mode": "upload_decode_diagnostics",
        "audio": audio_response,
        "video": None,
        "inference_ready": False,
        "warnings": [
            "Full run_inference requires 75 preprocessed lip frames (64x64 grayscale).",
        ],
        "accepted_fusion_params": {
            "alpha": alpha,
            "tau_a": tau_a,
            "tau_v": tau_v,
            "beta_a": beta_a,
            "beta_v": beta_v,
        },
    }

    if video_file is not None:
        assert video_bytes is not None

        capabilities = get_video_preprocess_capabilities()
        video_meta = validate_video_upload_metadata(
            filename=video_file.filename,
            content_type=video_file.content_type,
        )
        video_meta = {
            **video_meta,
            "preprocessing_available": bool(capabilities["lip_preprocessing_available"]),
            "preprocessing_attempted": False,
            "preprocessing_succeeded": False,
            "failure_reason": None,
            "mediapipe_available": bool(capabilities["mediapipe_available"]),
            "lip_preprocessing_available": bool(
                capabilities["lip_preprocessing_available"]
            ),
            "lip_preprocess_backend": capabilities.get("lip_preprocess_backend"),
            "unavailability_reason": capabilities.get("unavailability_reason"),
            "audio_extracted_from_same_file": audio_file is None,
        }

        try:
            video_meta["preprocessing_attempted"] = True
            preprocessed = preprocess_video_to_lip_frames(
                video_bytes=video_bytes,
                suffix=video_suffix or ".webm",
                target_size=64,
            )
            video_diag = preprocessed["diagnostics"]
            video_meta = {
                **video_meta,
                **video_diag,
                "message": "MediaPipe mouth ROI preprocessing succeeded.",
                "preprocessing_implemented": True,
                "preprocessing_available": bool(capabilities["lip_preprocessing_available"]),
                "preprocessing_attempted": True,
                "preprocessing_succeeded": True,
                "failure_reason": None,
                "mediapipe_available": bool(capabilities["mediapipe_available"]),
                "lip_preprocessing_available": bool(
                    capabilities["lip_preprocessing_available"]
                ),
            }
        except VideoPreprocessError as exc:
            failure_reason = _video_failure_reason_from_code(exc.code)
            failure_message = _video_error_message_from_code(exc.code, exc.message)
            error_video = {
                **video_meta,
                **(exc.details or {}),
                "preprocessing_implemented": True,
                "preprocessing_available": bool(capabilities["lip_preprocessing_available"]),
                "preprocessing_attempted": True,
                "preprocessing_succeeded": False,
                "failure_reason": failure_reason,
                "message": failure_message,
                "mediapipe_available": bool(capabilities["mediapipe_available"]),
                "lip_preprocessing_available": bool(
                    capabilities["lip_preprocessing_available"]
                ),
                "lip_preprocess_backend": capabilities.get("lip_preprocess_backend"),
                "unavailability_reason": capabilities.get("unavailability_reason"),
            }
            _raise_api_error(
                status_code=exc.status_code,
                code=exc.code,
                message=failure_message,
                details={
                    "audio": response["audio"],
                    "video": error_video,
                    "inference_ready": False,
                },
            )
        except Exception as exc:
            _raise_api_error(
                status_code=500,
                code="video_preprocess_failure",
                message=f"Unexpected video preprocessing failure: {exc}",
                details={
                    "audio": response["audio"],
                    "video": video_meta,
                    "inference_ready": False,
                },
            )

        try:
            inference_result = multimodal_inference.run_inference(
                audio=waveform_16k,
                video_frames=preprocessed["video_frames"],
                video_timestamps=preprocessed["timestamps_ms"],
                alpha=alpha,
                tau_a=tau_a,
                tau_v=tau_v,
                beta_a=beta_a,
                beta_v=beta_v,
            )
        except FileNotFoundError as exc:
            _raise_api_error(
                status_code=500,
                code="checkpoint_missing",
                message=str(exc),
            )
        except (ImportError, ModuleNotFoundError) as exc:
            _raise_api_error(
                status_code=500,
                code="model_import_failure",
                message=str(exc),
            )
        except ValueError as exc:
            _raise_api_error(
                status_code=422,
                code="preprocessing_or_shape_validation_failed",
                message=str(exc),
                details={
                    "audio": response["audio"],
                    "video": video_meta,
                },
            )
        except RuntimeError as exc:
            error_text = str(exc)
            if "out of memory" in error_text.lower():
                _raise_api_error(
                    status_code=503,
                    code="inference_oom",
                    message=error_text,
                )
            _raise_api_error(
                status_code=500,
                code="inference_runtime_failure",
                message=error_text,
            )
        except Exception as exc:
            _raise_api_error(
                status_code=500,
                code="inference_failure",
                message=str(exc),
            )

        result_response = {
            "status": "ok",
            "mode": (
                "upload_recorded_video_inference"
                if audio_file is None
                else "upload_multimodal_inference"
            ),
            "audio": response["audio"],
            "video": video_meta,
            "inference_ready": True,
            "transcript": inference_result.get("transcript"),
            "audio_transcript": inference_result.get("audio_transcript"),
            "video_transcript": inference_result.get("video_transcript"),
            "fused_transcript": inference_result.get("fused_transcript"),
            "audio_token_ids": inference_result.get("audio_token_ids"),
            "video_token_ids": inference_result.get("video_token_ids"),
            "fused_token_ids": inference_result.get("fused_token_ids"),
            "audio_logits_shape": inference_result.get("audio_logits_shape"),
            "video_logits_shape": inference_result.get("video_logits_shape"),
            "fused_logits_or_log_probs_shape": inference_result.get(
                "fused_logits_or_log_probs_shape"
            ),
            "device": inference_result.get("device"),
            "warnings": inference_result.get("warnings"),
            "timing": inference_result.get("timing"),
            "accepted_fusion_params": response["accepted_fusion_params"],
            **_visual_effort_fields(video_meta),
        }
        if enable_pretrained_asr:
            result_response.update(
                run_pretrained_asr_on_wav_bytes(
                    audio_bytes_for_asr or b"",
                    filename=audio_filename,
                    expected_phrase=expected_phrase,
                    decode_mode="auto",
                )
            )
        return result_response

    if enable_pretrained_asr:
        response.update(
            run_pretrained_asr_on_wav_bytes(
                audio_bytes_for_asr or b"",
                filename=audio_filename,
                expected_phrase=expected_phrase,
                decode_mode="auto",
            )
        )
    return response


@router.post("/api/inference/audio/segment-plan")
async def audio_segment_plan_endpoint(
    audio_file: UploadFile | None = File(default=None),
    stride_ms: float = Form(default=2500.0),
    min_tail_ms: float = Form(default=300.0),
):
    if audio_file is None:
        _raise_api_error(
            status_code=400,
            code="missing_audio_file",
            message="Missing multipart field 'audio_file'.",
        )

    if not _is_probably_wav(audio_file):
        _raise_api_error(
            status_code=415,
            code="unsupported_audio_format",
            message="Segment planner currently accepts WAV only (audio_file with .wav filename).",
            details={
                "filename": audio_file.filename,
                "content_type": audio_file.content_type,
            },
        )

    if stride_ms <= 0:
        _raise_api_error(
            status_code=422,
            code="invalid_stride_ms",
            message=f"stride_ms must be > 0, got {stride_ms}",
        )
    if min_tail_ms < 0:
        _raise_api_error(
            status_code=422,
            code="invalid_min_tail_ms",
            message=f"min_tail_ms must be >= 0, got {min_tail_ms}",
        )

    try:
        audio_bytes = await audio_file.read()
    except Exception as exc:
        _raise_api_error(
            status_code=400,
            code="invalid_audio_upload",
            message=f"Failed to read uploaded audio_file: {exc}",
        )

    try:
        waveform_16k, audio_diag = decode_wav_bytes_to_float32_mono(
            audio_bytes, target_sample_rate=16_000, allow_resample=True
        )
        segment_plan = summarize_segment_plan(
            waveform_16k,
            sample_rate=16_000,
            target_samples=int(multimodal_inference.AUDIO_TARGET_SAMPLES),
            stride_ms=float(stride_ms),
            min_tail_ms=float(min_tail_ms),
        )
    except MediaDecodeError as exc:
        _raise_api_error(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )
    except ValueError as exc:
        _raise_api_error(
            status_code=422,
            code="segmentation_validation_failed",
            message=str(exc),
        )
    except Exception as exc:
        _raise_api_error(
            status_code=500,
            code="segment_plan_failure",
            message=f"Unexpected segment planning failure: {exc}",
        )

    return {
        "status": "ok",
        "mode": "audio_segment_plan",
        "audio": {
            "filename": audio_file.filename,
            "content_type": audio_file.content_type,
            **audio_diag,
        },
        "segment_plan": segment_plan,
        "inference_executed": False,
        "warnings": [
            "This endpoint only returns segmentation metadata.",
            "Segmented model execution and transcript merging are not implemented yet.",
            "Synchronized video chunking and lip-frame preprocessing are still TODO.",
        ],
    }
