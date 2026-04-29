from __future__ import annotations

from typing import Any

import numpy as np


def _to_mono_float32_1d(waveform: Any) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(
            f"waveform must be a 1D mono float32 array, got shape {tuple(arr.shape)}"
        )
    return arr


def _samples_to_ms(samples: int, sample_rate: int) -> float:
    return round((float(samples) * 1000.0) / float(sample_rate), 3)


def segment_audio_16k(
    waveform: Any,
    sample_rate: int = 16_000,
    target_samples: int = 48_080,
    stride_ms: float = 2500.0,
    min_tail_ms: float = 300.0,
) -> list[dict[str, Any]]:
    """
    Build chunk metadata for fixed-window inference planning.

    This planner never returns raw chunk arrays; it only returns offsets and
    per-chunk bookkeeping flags suitable for downstream execution.
    """
    if sample_rate != 16_000:
        raise ValueError(
            f"segment_audio_16k requires sample_rate=16000, got {sample_rate}"
        )
    if target_samples <= 0:
        raise ValueError(f"target_samples must be > 0, got {target_samples}")
    if stride_ms <= 0:
        raise ValueError(f"stride_ms must be > 0, got {stride_ms}")
    if min_tail_ms < 0:
        raise ValueError(f"min_tail_ms must be >= 0, got {min_tail_ms}")

    stride_samples = int(round((float(stride_ms) * float(sample_rate)) / 1000.0))
    if stride_samples <= 0:
        raise ValueError(
            f"Computed stride_samples must be > 0, got {stride_samples} (stride_ms={stride_ms})"
        )
    if stride_samples > target_samples:
        raise ValueError(
            "stride_ms is too large for overlap-safe segmentation: "
            f"stride_samples={stride_samples} > target_samples={target_samples}"
        )

    min_tail_samples = int(round((float(min_tail_ms) * float(sample_rate)) / 1000.0))
    wav = _to_mono_float32_1d(waveform)
    num_samples = int(wav.shape[0])

    chunks: list[dict[str, Any]] = []

    def append_chunk(start_sample: int) -> None:
        start = int(max(0, start_sample))
        end = int(min(start + target_samples, num_samples))
        actual = int(max(0, end - start))
        chunk = {
            "chunk_index": len(chunks),
            "start_sample": start,
            "end_sample_exclusive": end,
            "actual_num_samples": actual,
            "target_num_samples": int(target_samples),
            "padded": bool(actual < target_samples),
            "truncated": bool(actual == target_samples and end < num_samples),
            "start_ms": _samples_to_ms(start, sample_rate),
            "end_ms": _samples_to_ms(end, sample_rate),
            "duration_ms": _samples_to_ms(actual, sample_rate),
        }
        chunks.append(chunk)

    # Always produce at least one chunk, even for empty/short input.
    if num_samples <= target_samples:
        append_chunk(0)
        return chunks

    # Add full-size chunks on stride.
    start = 0
    while (start + target_samples) <= num_samples:
        append_chunk(start)
        start += stride_samples

    # Optional tail chunk: only if long enough by min_tail threshold.
    next_start = int(chunks[-1]["start_sample"]) + stride_samples
    if next_start < num_samples:
        remaining_tail = num_samples - next_start
        if remaining_tail >= min_tail_samples:
            append_chunk(next_start)

    return chunks


def summarize_segment_plan(
    waveform: Any,
    *,
    sample_rate: int = 16_000,
    target_samples: int = 48_080,
    stride_ms: float = 2500.0,
    min_tail_ms: float = 300.0,
) -> dict[str, Any]:
    wav = _to_mono_float32_1d(waveform)
    chunks = segment_audio_16k(
        wav,
        sample_rate=sample_rate,
        target_samples=target_samples,
        stride_ms=stride_ms,
        min_tail_ms=min_tail_ms,
    )

    target_duration_ms = _samples_to_ms(int(target_samples), int(sample_rate))
    overlap_ms = round(target_duration_ms - float(stride_ms), 3)

    return {
        "input_num_samples": int(wav.shape[0]),
        "input_duration_ms": _samples_to_ms(int(wav.shape[0]), int(sample_rate)),
        "sample_rate": int(sample_rate),
        "target_samples": int(target_samples),
        "target_duration_ms": target_duration_ms,
        "stride_ms": float(stride_ms),
        "overlap_ms": overlap_ms,
        "num_chunks": len(chunks),
        "chunks": chunks,
    }


__all__ = ["segment_audio_16k", "summarize_segment_plan"]

