from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Callable

import cv2
import numpy as np

try:
    import mediapipe as mp
except (ImportError, AttributeError):  # pragma: no cover - optional dependency
    mp = None


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]

_SAFE_VIDEO_SUFFIXES = {
    ".webm",
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".mpg",
    ".mpeg",
    ".m4v",
}
_FACE_LANDMARKER_TASK_CANDIDATES = [
    _REPO_ROOT / "research" / "AMAC-Project1" / "face_landmarker.task",
    _REPO_ROOT / "research" / "AMAC-Project1" / "utils" / "face_landmarker.task",
]
_MOUTH_IDX = [
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    308,
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
]
_CROP_PADDING_RATIO = 0.3
_LIP_ACTIVE_MOTION_THRESHOLD = 0.012
_LIP_MOTION_SCORE_REFERENCE = 0.035


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


@dataclass
class VideoPreprocessError(Exception):
    code: str
    message: str
    status_code: int = 422
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return self.message


def _resolve_face_landmarker_task_path() -> Path | None:
    for candidate in _FACE_LANDMARKER_TASK_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _detect_lip_backend() -> tuple[str | None, str | None, Path | None]:
    if mp is None:
        return None, "mediapipe_import_failed", None

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        return "solutions_face_mesh", None, None

    tasks_api_ok = (
        hasattr(mp, "tasks")
        and hasattr(mp.tasks, "vision")
        and hasattr(mp.tasks.vision, "FaceLandmarker")
        and hasattr(mp.tasks.vision, "FaceLandmarkerOptions")
        and hasattr(mp.tasks, "BaseOptions")
        and hasattr(mp, "Image")
        and hasattr(mp, "ImageFormat")
    )
    if tasks_api_ok:
        task_path = _resolve_face_landmarker_task_path()
        if task_path is not None:
            return "tasks_face_landmarker", None, task_path
        return None, "face_landmarker_task_missing", None

    return None, "mediapipe_face_landmarker_api_missing", None


def is_mediapipe_available() -> bool:
    # True means lip landmark backend is available for this service.
    backend, _, _ = _detect_lip_backend()
    return backend is not None


def get_video_preprocess_capabilities() -> dict[str, Any]:
    backend, unavailable_reason, task_path = _detect_lip_backend()
    mediapipe_importable = mp is not None
    return {
        "opencv_available": True,
        "mediapipe_importable": mediapipe_importable,
        "mediapipe_available": mediapipe_importable,
        "mediapipe_version": getattr(mp, "__version__", None)
        if mediapipe_importable
        else None,
        "lip_preprocessing_available": backend is not None,
        "lip_preprocess_backend": backend,
        "face_landmarker_task_path": str(task_path) if task_path else None,
        "unavailability_reason": unavailable_reason,
        "expected_lip_frame_contract": {
            "shape": "[N,64,64]",
            "dtype": "float32",
            "range": "[0,1]",
            "notes": "Grayscale mouth ROI crops suitable for later LipNet formatting.",
        },
    }


def _coerce_video_suffix(suffix: str | None) -> str:
    candidate = (suffix or "").strip().lower()
    if not candidate.startswith("."):
        candidate = f".{candidate}" if candidate else ""
    if candidate in _SAFE_VIDEO_SUFFIXES:
        return candidate
    return ".webm"


def _decode_video_file_path(video_path: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise VideoPreprocessError(
            code="invalid_video",
            message="OpenCV failed to open uploaded video bytes.",
            status_code=422,
        )

    frames_bgr: list[np.ndarray] = []
    timestamps_ms_raw: list[float] = []
    valid_timestamp_count = 0

    fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps_raw if fps_raw > 0 else None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frames_bgr.append(frame)
        ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        timestamps_ms_raw.append(ts)
        if np.isfinite(ts) and ts >= 0.0:
            valid_timestamp_count += 1

    frame_count = len(frames_bgr)
    cap_frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()

    if frame_count <= 0:
        raise VideoPreprocessError(
            code="invalid_video",
            message="Video decoded but contained zero readable frames.",
            status_code=422,
        )

    timestamps_available = valid_timestamp_count > 0
    if timestamps_available:
        timestamps_ms = np.asarray(timestamps_ms_raw, dtype=np.float32)
    elif fps is not None:
        timestamps_ms = np.arange(frame_count, dtype=np.float32) * (
            1000.0 / float(fps)
        )
    else:
        timestamps_ms = np.arange(frame_count, dtype=np.float32)

    duration_estimate_ms: float | None = None
    if timestamps_available and timestamps_ms.size > 0:
        duration_estimate_ms = float(max(0.0, float(timestamps_ms[-1])))
    elif fps is not None and frame_count > 0:
        duration_estimate_ms = float((frame_count / float(fps)) * 1000.0)
    elif cap_frame_count > 0 and fps is not None:
        duration_estimate_ms = float((cap_frame_count / float(fps)) * 1000.0)

    return {
        "frames_bgr": frames_bgr,
        "timestamps_ms": timestamps_ms,
        "frame_count": frame_count,
        "fps": float(fps) if fps is not None else None,
        "duration_estimate_ms": duration_estimate_ms,
        "timestamp_availability": timestamps_available,
        "timestamp_valid_count": valid_timestamp_count,
        "frame_color_space": "BGR",
    }


def decode_video_to_frames_with_timestamps(
    video_bytes: bytes, suffix: str = ".webm"
) -> dict[str, Any]:
    if not video_bytes:
        raise VideoPreprocessError(
            code="invalid_video_upload",
            message="Uploaded video file is empty.",
            status_code=400,
        )

    safe_suffix = _coerce_video_suffix(suffix)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=safe_suffix, delete=False
        ) as tmp_video:
            tmp_video.write(video_bytes)
            tmp_video.flush()
            tmp_path = tmp_video.name
        return _decode_video_file_path(tmp_path)
    except VideoPreprocessError:
        raise
    except Exception as exc:
        raise VideoPreprocessError(
            code="video_decode_failure",
            message=f"Unexpected OpenCV decode failure: {exc}",
            status_code=500,
        ) from exc
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass


def _crop_mouth_from_landmarks(
    frame_bgr: np.ndarray,
    landmarks: list[Any] | None,
    *,
    target_size: int,
) -> np.ndarray | None:
    if not landmarks:
        return None

    h, w = frame_bgr.shape[:2]
    xs = [landmarks[i].x * w for i in _MOUTH_IDX]
    ys = [landmarks[i].y * h for i in _MOUTH_IDX]
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))

    pad_x = int((x_max - x_min) * _CROP_PADDING_RATIO)
    pad_y = int((y_max - y_min) * _CROP_PADDING_RATIO)
    x_min = max(0, int(x_min - pad_x))
    x_max = min(int(w), int(x_max + pad_x))
    y_min = max(0, int(y_min - pad_y))
    y_max = min(int(h), int(y_max + pad_y))

    if x_max <= x_min or y_max <= y_min:
        return None

    mouth = frame_bgr[y_min:y_max, x_min:x_max]
    if mouth.size <= 0:
        return None

    gray = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return np.clip(resized.astype(np.float32) / 255.0, 0.0, 1.0)


def _extract_lip_frames_with_detector(
    *,
    frames_bgr: list[np.ndarray],
    timestamps_full: np.ndarray,
    target_size: int,
    detect_landmarks: Callable[[np.ndarray], list[Any] | None],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    detection_success_count = 0
    fallback_count = 0
    failed_detection_count = 0
    processed_frames: list[np.ndarray] = []
    processed_timestamps: list[float] = []
    last_valid_crop: np.ndarray | None = None

    for idx, frame in enumerate(frames_bgr):
        landmarks = detect_landmarks(frame)
        crop = _crop_mouth_from_landmarks(
            frame_bgr=frame,
            landmarks=landmarks,
            target_size=target_size,
        )

        if crop is not None:
            detection_success_count += 1
            last_valid_crop = crop
            processed_frames.append(crop)
            processed_timestamps.append(float(timestamps_full[idx]))
            continue

        if last_valid_crop is not None:
            fallback_count += 1
            processed_frames.append(last_valid_crop.copy())
            processed_timestamps.append(float(timestamps_full[idx]))
        else:
            failed_detection_count += 1

    if processed_frames:
        video_frames = np.stack(processed_frames, axis=0).astype(np.float32, copy=False)
        timestamps_ms = np.asarray(processed_timestamps, dtype=np.float32).reshape(-1)
    else:
        video_frames = np.empty((0, target_size, target_size), dtype=np.float32)
        timestamps_ms = np.empty((0,), dtype=np.float32)

    counts = {
        "processed_frame_count": int(video_frames.shape[0]),
        "detection_success_count": int(detection_success_count),
        "fallback_count": int(fallback_count),
        "failed_detection_count": int(failed_detection_count),
    }
    return video_frames, timestamps_ms, counts


def _compute_visual_effort_metrics(
    *,
    video_frames: np.ndarray,
    decoded_frame_count: int,
    processed_frame_count: int,
    detection_success_count: int,
) -> dict[str, Any]:
    decoded_count = max(0, int(decoded_frame_count))
    processed_count = max(0, int(processed_frame_count))
    detection_count = max(0, int(detection_success_count))

    processed_coverage = (
        processed_count / decoded_count if decoded_count > 0 else 0.0
    )
    detection_success_ratio = (
        detection_count / decoded_count if decoded_count > 0 else 0.0
    )
    usable_lip_frame_ratio = processed_coverage
    lip_tracking_quality_score = _clamp01(
        0.5 * usable_lip_frame_ratio + 0.5 * detection_success_ratio
    )

    lip_motion_score: float | None = None
    lip_active_frame_ratio: float | None = None
    mean_lip_motion: float | None = None
    visual_effort_warning: str | None = None

    if video_frames.ndim >= 3 and int(video_frames.shape[0]) >= 2:
        frames = np.asarray(video_frames, dtype=np.float32)
        diffs = np.abs(np.diff(frames, axis=0))
        per_transition_motion = diffs.reshape(diffs.shape[0], -1).mean(axis=1)
        mean_lip_motion = float(per_transition_motion.mean())
        lip_active_frame_ratio = float(
            np.mean(per_transition_motion >= _LIP_ACTIVE_MOTION_THRESHOLD)
        )
        lip_motion_score = _clamp01(mean_lip_motion / _LIP_MOTION_SCORE_REFERENCE)
    else:
        visual_effort_warning = (
            "Lip ROI motion could not be estimated because fewer than two "
            "usable mouth frames were available."
        )

    motion_component = lip_motion_score if lip_motion_score is not None else 0.0
    active_component = (
        lip_active_frame_ratio if lip_active_frame_ratio is not None else 0.0
    )
    visual_effort_score = _clamp01(
        0.45 * lip_tracking_quality_score
        + 0.35 * motion_component
        + 0.20 * active_component
    )

    if visual_effort_score >= 0.75:
        visual_effort_label = "strong"
    elif visual_effort_score >= 0.50:
        visual_effort_label = "adequate"
    elif visual_effort_score >= 0.25:
        visual_effort_label = "low"
    else:
        visual_effort_label = "insufficient"

    if visual_effort_warning is None and lip_tracking_quality_score < 0.5:
        visual_effort_warning = (
            "Lip tracking quality was low; visual effort score may be unreliable."
        )
    elif visual_effort_warning is None and (lip_motion_score or 0.0) < 0.2:
        visual_effort_warning = (
            "Detected mouth ROI motion was low; score indicates capture/movement "
            "evidence only, not articulation quality."
        )

    return {
        "lip_tracking_quality_score": lip_tracking_quality_score,
        "lip_motion_score": lip_motion_score,
        "lip_active_frame_ratio": lip_active_frame_ratio,
        "mean_lip_motion": mean_lip_motion,
        "lip_active_motion_threshold": _LIP_ACTIVE_MOTION_THRESHOLD,
        "lip_motion_score_reference": _LIP_MOTION_SCORE_REFERENCE,
        "visual_effort_score": visual_effort_score,
        "visual_effort_label": visual_effort_label,
        "visual_effort_warning": visual_effort_warning,
    }


def preprocess_video_to_lip_frames(
    video_bytes: bytes, suffix: str = ".webm", target_size: int = 64
) -> dict[str, Any]:
    if target_size <= 0:
        raise VideoPreprocessError(
            code="invalid_target_size",
            message=f"target_size must be > 0, got {target_size}",
            status_code=422,
        )

    decoded = decode_video_to_frames_with_timestamps(video_bytes=video_bytes, suffix=suffix)
    capabilities = get_video_preprocess_capabilities()
    backend = capabilities.get("lip_preprocess_backend")

    if not capabilities["lip_preprocessing_available"]:
        raise VideoPreprocessError(
            code="raw_video_lip_preprocess_unavailable",
            message=(
                "Raw video lip preprocessing is unavailable because MediaPipe is not installed or not configured."
            ),
            status_code=501,
            details={
                "mediapipe_available": bool(capabilities["mediapipe_available"]),
                "lip_preprocessing_available": False,
                "preprocessing_available": False,
                "preprocessing_attempted": True,
                "preprocessing_succeeded": False,
                "failure_reason": "dependency_missing",
                "unavailability_reason": capabilities.get("unavailability_reason"),
                "decoded_frame_count": int(decoded["frame_count"]),
                "fps": decoded.get("fps"),
                "duration_estimate_ms": decoded.get("duration_estimate_ms"),
                "timestamp_availability": bool(decoded["timestamp_availability"]),
            },
        )

    frames_bgr = decoded["frames_bgr"]
    timestamps_full = np.asarray(decoded["timestamps_ms"], dtype=np.float32).reshape(-1)
    if timestamps_full.size != len(frames_bgr):
        timestamps_full = np.arange(len(frames_bgr), dtype=np.float32)

    if backend == "solutions_face_mesh":
        assert mp is not None
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as face_mesh:

            def _detect_landmarks(frame_bgr: np.ndarray) -> list[Any] | None:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                if result.multi_face_landmarks:
                    return result.multi_face_landmarks[0].landmark
                return None

            video_frames, timestamps_ms, counts = _extract_lip_frames_with_detector(
                frames_bgr=frames_bgr,
                timestamps_full=timestamps_full,
                target_size=target_size,
                detect_landmarks=_detect_landmarks,
            )
    elif backend == "tasks_face_landmarker":
        assert mp is not None
        task_path = capabilities.get("face_landmarker_task_path")
        if not task_path:
            raise VideoPreprocessError(
                code="raw_video_lip_preprocess_unavailable",
                message="MediaPipe tasks backend is present but face_landmarker.task was not found.",
                status_code=501,
                details={
                    "decoded_frame_count": int(decoded["frame_count"]),
                    "lip_preprocessing_available": False,
                },
            )

        base_options = mp.tasks.BaseOptions(model_asset_path=str(task_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:

            def _detect_landmarks(frame_bgr: np.ndarray) -> list[Any] | None:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_image)
                if result.face_landmarks:
                    return result.face_landmarks[0]
                return None

            video_frames, timestamps_ms, counts = _extract_lip_frames_with_detector(
                frames_bgr=frames_bgr,
                timestamps_full=timestamps_full,
                target_size=target_size,
                detect_landmarks=_detect_landmarks,
            )
    else:  # pragma: no cover - defensive
        raise VideoPreprocessError(
            code="raw_video_lip_preprocess_unavailable",
            message=f"Unsupported lip preprocessing backend: {backend}",
            status_code=501,
        )

    diagnostics: dict[str, Any] = {
        "decoded_frame_count": int(decoded["frame_count"]),
        "processed_frame_count": int(counts["processed_frame_count"]),
        "detection_success_count": int(counts["detection_success_count"]),
        "fallback_count": int(counts["fallback_count"]),
        "failed_detection_count": int(counts["failed_detection_count"]),
        "target_size": int(target_size),
        "timestamp_count": int(timestamps_ms.shape[0]),
        "fps": decoded.get("fps"),
        "duration_estimate_ms": decoded.get("duration_estimate_ms"),
        "timestamp_availability": bool(decoded["timestamp_availability"]),
        "frame_color_space_before_grayscale": "BGR",
        "mouth_landmark_indices": list(_MOUTH_IDX),
        "crop_padding_ratio": _CROP_PADDING_RATIO,
        "lip_preprocess_backend": backend,
    }

    if video_frames.shape[0] == 0:
        diagnostics.update(
            {
                "pixel_min": None,
                "pixel_max": None,
                "output_shape": [0, int(target_size), int(target_size)],
                "preprocessing_available": bool(capabilities["lip_preprocessing_available"]),
                "preprocessing_attempted": True,
                "preprocessing_succeeded": False,
                "failure_reason": "no_face_or_mouth_detected",
            }
        )
        raise VideoPreprocessError(
            code="no_face_or_mouth_detected",
            message=(
                "Video preprocessing ran, but no usable face/mouth ROI was detected."
            ),
            status_code=422,
            details=diagnostics,
        )

    diagnostics.update(
        {
            "pixel_min": float(video_frames.min()),
            "pixel_max": float(video_frames.max()),
            "output_shape": [int(dim) for dim in video_frames.shape],
            "timestamp_count": int(timestamps_ms.shape[0]),
        }
    )
    diagnostics.update(
        _compute_visual_effort_metrics(
            video_frames=video_frames,
            decoded_frame_count=int(decoded["frame_count"]),
            processed_frame_count=int(counts["processed_frame_count"]),
            detection_success_count=int(counts["detection_success_count"]),
        )
    )

    return {
        "video_frames": video_frames,  # [N,64,64], float32 in [0,1]
        "timestamps_ms": timestamps_ms,  # [N]
        "diagnostics": diagnostics,
    }
