from __future__ import annotations

import io
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class MediaDecodeError(Exception):
    code: str
    message: str
    status_code: int = 422
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return self.message


def _decode_pcm_samples(raw_bytes: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        pcm = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32, copy=False)
        return (pcm - 128.0) / 128.0

    if sample_width == 2:
        pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32, copy=False)
        return pcm / 32768.0

    if sample_width == 3:
        data = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
        values = (
            data[:, 0].astype(np.int32)
            | (data[:, 1].astype(np.int32) << 8)
            | (data[:, 2].astype(np.int32) << 16)
        )
        sign_mask = 1 << 23
        values = (values ^ sign_mask) - sign_mask
        return values.astype(np.float32) / 8388608.0

    if sample_width == 4:
        pcm = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float32, copy=False)
        return pcm / 2147483648.0

    raise MediaDecodeError(
        code="invalid_wav_sample_width",
        message=f"Unsupported WAV sample width: {sample_width} bytes.",
        status_code=422,
    )


def _maybe_resample_with_torchaudio(
    mono_waveform: np.ndarray, sample_rate: int, target_sample_rate: int
) -> tuple[np.ndarray, bool, str | None]:
    if sample_rate == target_sample_rate:
        return mono_waveform, False, None

    try:
        import torch
        import torchaudio.functional as ta_func
    except Exception:
        return mono_waveform, False, "torchaudio.functional.resample is unavailable."

    try:
        tensor = torch.from_numpy(mono_waveform).unsqueeze(0)
        resampled = ta_func.resample(
            tensor, orig_freq=sample_rate, new_freq=target_sample_rate
        )
        output = resampled.squeeze(0).to(dtype=torch.float32).cpu().numpy()
        return output.astype(np.float32, copy=False), True, None
    except Exception as exc:  # pragma: no cover - defensive
        return mono_waveform, False, f"torchaudio resample failed: {exc}"


def decode_wav_bytes_to_float32_mono(
    audio_bytes: bytes,
    *,
    target_sample_rate: int = 16_000,
    allow_resample: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not audio_bytes:
        raise MediaDecodeError(
            code="invalid_wav",
            message="Uploaded audio file is empty.",
            status_code=400,
        )

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
            channels = int(wav.getnchannels())
            sample_width = int(wav.getsampwidth())
            sample_rate = int(wav.getframerate())
            frame_count = int(wav.getnframes())
            compression = wav.getcomptype()
            raw_frames = wav.readframes(frame_count)
    except wave.Error as exc:
        raise MediaDecodeError(
            code="invalid_wav",
            message=f"Invalid WAV file: {exc}",
            status_code=422,
        ) from exc

    if compression != "NONE":
        raise MediaDecodeError(
            code="invalid_wav_encoding",
            message=(
                "Unsupported WAV encoding. Only uncompressed PCM WAV is accepted."
            ),
            status_code=422,
            details={"compression": compression},
        )

    if channels <= 0 or frame_count <= 0:
        raise MediaDecodeError(
            code="invalid_wav",
            message="WAV must contain at least one channel and one frame.",
            status_code=422,
        )

    samples = _decode_pcm_samples(raw_frames, sample_width=sample_width)
    expected_values = frame_count * channels
    if samples.size != expected_values:
        raise MediaDecodeError(
            code="invalid_wav",
            message=(
                "WAV frame payload length mismatch. "
                f"Expected {expected_values} values, got {samples.size}."
            ),
            status_code=422,
        )

    waveform = samples.reshape(frame_count, channels)
    if channels == 1:
        mono_waveform = waveform[:, 0]
        channel_handling = "input_mono"
    else:
        mono_waveform = waveform.mean(axis=1, dtype=np.float32)
        channel_handling = f"downmixed_mean_from_{channels}_channels"

    resampled = False
    resample_note: str | None = None
    if sample_rate != target_sample_rate:
        if allow_resample:
            mono_waveform, resampled, resample_note = _maybe_resample_with_torchaudio(
                mono_waveform.astype(np.float32, copy=False),
                sample_rate=sample_rate,
                target_sample_rate=target_sample_rate,
            )
        if not resampled:
            raise MediaDecodeError(
                code="unsupported_sample_rate",
                message=(
                    "Uploaded WAV must be 16000 Hz for current backend contract."
                ),
                status_code=422,
                details={
                    "input_sample_rate": sample_rate,
                    "target_sample_rate": target_sample_rate,
                    "resample_supported": bool(allow_resample),
                    "resample_error": resample_note,
                },
            )

    mono_waveform = np.clip(
        mono_waveform.astype(np.float32, copy=False), -1.0, 1.0
    )

    diagnostics: dict[str, Any] = {
        "decode_backend": "python_wave",
        "extraction_source": "audio_file",
        "input_sample_rate": sample_rate,
        "output_sample_rate": target_sample_rate,
        "num_input_channels": channels,
        "channel_handling": channel_handling,
        "num_samples": int(mono_waveform.shape[0]),
        "duration_seconds": float(mono_waveform.shape[0] / target_sample_rate),
        "dtype": str(mono_waveform.dtype),
        "resampled": resampled,
        "compatible_with_inference_preprocessing": bool(
            mono_waveform.ndim == 1 and mono_waveform.shape[0] > 0
        ),
    }
    if resample_note:
        diagnostics["resample_note"] = resample_note

    return mono_waveform, diagnostics


def compute_audio_quality_summary(
    mono_waveform: np.ndarray,
    *,
    sample_rate: int = 16_000,
    low_energy_threshold: float = 0.001,
    near_clipping_threshold: float = 0.98,
) -> dict[str, Any]:
    waveform = np.asarray(mono_waveform, dtype=np.float32).reshape(-1)
    sample_count = int(waveform.shape[0])
    if sample_count <= 0:
        return {
            "duration_seconds": 0.0,
            "sample_rate_hz": int(sample_rate),
            "num_samples": 0,
            "min": None,
            "max": None,
            "mean": None,
            "rms": None,
            "peak_abs": None,
            "low_energy_threshold": float(low_energy_threshold),
            "low_energy_percent": None,
            "near_clipping_threshold": float(near_clipping_threshold),
            "near_clipping_percent": None,
        }

    clipped = np.clip(waveform, -1.0, 1.0)
    abs_values = np.abs(clipped)
    return {
        "duration_seconds": float(sample_count / float(sample_rate)),
        "sample_rate_hz": int(sample_rate),
        "num_samples": sample_count,
        "min": float(clipped.min()),
        "max": float(clipped.max()),
        "mean": float(clipped.mean()),
        "rms": float(np.sqrt(np.mean(np.square(clipped)))),
        "peak_abs": float(abs_values.max()),
        "low_energy_threshold": float(low_energy_threshold),
        "low_energy_percent": float(np.mean(abs_values <= low_energy_threshold)),
        "near_clipping_threshold": float(near_clipping_threshold),
        "near_clipping_percent": float(np.mean(abs_values >= near_clipping_threshold)),
    }


def encode_float32_mono_as_wav_bytes(
    mono_waveform: np.ndarray,
    *,
    sample_rate: int = 16_000,
) -> bytes:
    waveform = np.asarray(mono_waveform, dtype=np.float32).reshape(-1)
    pcm = np.clip(waveform, -1.0, 1.0)
    pcm_i16 = np.clip(pcm * 32767.0, -32768, 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm_i16.tobytes())
    return buffer.getvalue()


def _coerce_audio_frame_to_mono_float32(frame: Any) -> np.ndarray:
    array = np.asarray(frame.to_ndarray(), dtype=np.float32)
    if array.ndim == 1:
        return array.reshape(-1)
    if array.ndim == 2:
        if array.shape[0] == 1:
            return array[0].reshape(-1)
        if array.shape[1] == 1:
            return array[:, 0].reshape(-1)
        return array.mean(axis=0, dtype=np.float32).reshape(-1)
    return array.reshape(-1)


def decode_media_audio_bytes_to_float32_mono(
    media_bytes: bytes,
    *,
    suffix: str = ".webm",
    target_sample_rate: int = 16_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not media_bytes:
        raise MediaDecodeError(
            code="invalid_media_upload",
            message="Uploaded media file is empty.",
            status_code=400,
        )

    try:
        import av  # type: ignore
        from av.audio.resampler import AudioResampler  # type: ignore
    except Exception as exc:
        raise MediaDecodeError(
            code="media_audio_decode_unavailable",
            message=f"PyAV is required to extract audio from uploaded media: {exc}",
            status_code=501,
        ) from exc

    safe_suffix = Path(suffix or ".webm").suffix.lower() or ".webm"
    temp_path: str | None = None
    container: Any | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as temp_file:
            temp_file.write(media_bytes)
            temp_file.flush()
            temp_path = temp_file.name

        container = av.open(temp_path)
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        if not audio_streams:
            raise MediaDecodeError(
                code="media_audio_track_missing",
                message="Uploaded video/media file does not contain a decodable audio track.",
                status_code=422,
            )

        audio_stream = audio_streams[0]
        input_sample_rate = int(audio_stream.rate or 0) or None
        input_layout = str(audio_stream.layout) if audio_stream.layout else None
        input_channels = int(getattr(audio_stream.codec_context, "channels", 0) or 0)
        resampler = AudioResampler(
            format="flt",
            layout="mono",
            rate=int(target_sample_rate),
        )
        chunks: list[np.ndarray] = []
        decoded_frame_count = 0
        resampled_frame_count = 0

        for frame in container.decode(audio=0):
            decoded_frame_count += 1
            resampled = resampler.resample(frame)
            if resampled is None:
                continue
            if not isinstance(resampled, (list, tuple)):
                resampled = [resampled]
            for out_frame in resampled:
                chunk = _coerce_audio_frame_to_mono_float32(out_frame)
                if chunk.size > 0:
                    chunks.append(chunk)
                    resampled_frame_count += 1

        try:
            flushed = resampler.resample(None)
        except Exception:
            flushed = []
        if flushed is not None:
            if not isinstance(flushed, (list, tuple)):
                flushed = [flushed]
            for out_frame in flushed:
                chunk = _coerce_audio_frame_to_mono_float32(out_frame)
                if chunk.size > 0:
                    chunks.append(chunk)
                    resampled_frame_count += 1

        if not chunks:
            raise MediaDecodeError(
                code="media_audio_track_empty",
                message="Uploaded video/media audio track decoded to zero samples.",
                status_code=422,
                details={"decoded_audio_frame_count": decoded_frame_count},
            )

        mono_waveform = np.clip(
            np.concatenate(chunks).astype(np.float32, copy=False),
            -1.0,
            1.0,
        )
        diagnostics: dict[str, Any] = {
            "decode_backend": "pyav",
            "extraction_source": "video_file_audio_track",
            "input_sample_rate": input_sample_rate,
            "output_sample_rate": int(target_sample_rate),
            "num_input_channels": input_channels or None,
            "input_layout": input_layout,
            "channel_handling": "pyav_resample_to_mono",
            "num_samples": int(mono_waveform.shape[0]),
            "duration_seconds": float(mono_waveform.shape[0] / target_sample_rate),
            "dtype": str(mono_waveform.dtype),
            "resampled": True,
            "decoded_audio_frame_count": int(decoded_frame_count),
            "resampled_audio_frame_count": int(resampled_frame_count),
            "compatible_with_inference_preprocessing": bool(mono_waveform.shape[0] > 0),
        }
        return mono_waveform, diagnostics
    except MediaDecodeError:
        raise
    except Exception as exc:
        raise MediaDecodeError(
            code="media_audio_decode_failure",
            message=f"Unexpected media audio decode failure: {exc}",
            status_code=500,
        ) from exc
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        if temp_path:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except OSError:
                pass


def validate_video_upload_metadata(
    filename: str | None, content_type: str | None
) -> dict[str, Any]:
    extension = Path(filename or "").suffix.lower()
    likely_browser_video = extension in {".webm", ".mp4", ".mov", ".mkv"} or (
        (content_type or "").lower().startswith("video/")
    )
    return {
        "filename": filename,
        "content_type": content_type,
        "extension": extension,
        "likely_browser_video": likely_browser_video,
        "preprocessing_implemented": True,
        "preprocessing_available": None,
        "preprocessing_attempted": False,
        "preprocessing_succeeded": False,
        "failure_reason": None,
        "message": "Video preprocessing has not been attempted yet.",
    }
