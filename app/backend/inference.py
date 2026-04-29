from __future__ import annotations

import importlib.util
import re
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# Runtime contracts and model constants.
AUDIO_TARGET_SAMPLES = 48_080
AUDIO_TIME_STEPS = 150
VIDEO_TARGET_FRAMES = 75
NUM_CLASSES = 28
VIDEO_HEIGHT = 64
VIDEO_WIDTH = 64


# Repository-relative paths.
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_RESEARCH_ROOT = _REPO_ROOT / "research" / "AMAC-Project1"

_AUDIO_DEF_PATH = _RESEARCH_ROOT / "utils" / "audio_model.py"
_VIDEO_DEF_PATH = _RESEARCH_ROOT / "models" / "video_model.py"
_CONTRACTS_PATH = _RESEARCH_ROOT / "utils" / "multimodal_contracts.py"


def _resolve_checkpoint_path(filename: str) -> Path:
    candidates = [
        _RESEARCH_ROOT / "models" / filename,
        _REPO_ROOT / "models" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


_AUDIO_CKPT_PATH = _resolve_checkpoint_path("audio_model_full.pt")
_VIDEO_CKPT_PATH = _resolve_checkpoint_path("video_model_full.pt")


_MODULE_CACHE: dict[Path, ModuleType] = {}
_MODEL_CACHE: dict[tuple[str, str], torch.nn.Module] = {}
_CONTRACT_CACHE: dict[str, Any] | None = None


class _OfflineDysarthricWav2Vec2(nn.Module):
    """Offline-safe audio model wrapper that mirrors DysarthricWav2Vec2 interface."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

        config = Wav2Vec2Config(
            vocab_size=vocab_size,
            num_labels=vocab_size,
            pad_token_id=0,
        )
        self.model = Wav2Vec2ForCTC(config)

        # Keep parity with research model freezing policy.
        for param in self.model.wav2vec2.feature_extractor.parameters():
            param.requires_grad = False

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_values=input_values)
        logits = outputs.logits
        if logits.shape[1] != AUDIO_TIME_STEPS:
            raise ValueError(
                f"Expected {AUDIO_TIME_STEPS} audio time steps, got {logits.shape[1]}"
            )
        return logits


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        try:
            resolved = torch.device(device)
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid device string '{device}': {exc}") from exc
    else:
        raise TypeError(f"device must be None, str, or torch.device; got {type(device)}")

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            f"CUDA device '{resolved}' requested but CUDA is not available in this environment."
        )
    return resolved


def clear_cuda_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def maybe_move_to_cpu(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_cuda:
        return tensor.detach().to("cpu")
    return tensor.detach()


def _autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _load_module_from_path(path: Path, module_tag: str) -> ModuleType:
    resolved = path.resolve()
    if resolved in _MODULE_CACHE:
        return _MODULE_CACHE[resolved]

    if not resolved.exists():
        raise FileNotFoundError(f"Required module file not found: {resolved}")

    module_name = f"_revoice_{module_tag}_{len(_MODULE_CACHE)}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for: {resolved}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE_CACHE[resolved] = module
    return module


def _load_contracts() -> dict[str, Any]:
    global _CONTRACT_CACHE
    if _CONTRACT_CACHE is not None:
        return _CONTRACT_CACHE

    module = _load_module_from_path(_CONTRACTS_PATH, "multimodal_contracts")
    required = (
        "normalize_video_vfr_to_75",
        "standardize_audio_robust_valid_only",
        "late_fuse_ctc_logits_calibrated",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ImportError(
            "multimodal_contracts.py is missing required symbols: "
            + ", ".join(missing)
        )

    _CONTRACT_CACHE = {
        "normalize_video_vfr_to_75": getattr(module, "normalize_video_vfr_to_75"),
        "standardize_audio_robust_valid_only": getattr(
            module, "standardize_audio_robust_valid_only"
        ),
        "late_fuse_ctc_logits_calibrated": getattr(
            module, "late_fuse_ctc_logits_calibrated"
        ),
    }
    return _CONTRACT_CACHE


def _load_audio_class():
    module = _load_module_from_path(_AUDIO_DEF_PATH, "audio_model")
    if not hasattr(module, "DysarthricWav2Vec2"):
        raise ImportError(
            f"Missing DysarthricWav2Vec2 in {_AUDIO_DEF_PATH}"
        )
    return getattr(module, "DysarthricWav2Vec2")


def _load_video_class():
    module = _load_module_from_path(_VIDEO_DEF_PATH, "video_model")
    if not hasattr(module, "LipNet"):
        raise ImportError(f"Missing LipNet in {_VIDEO_DEF_PATH}")
    return getattr(module, "LipNet")


def load_checkpoint_safely(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Mapping[str, torch.Tensor]:
    ckpt_path = Path(checkpoint_path).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {ckpt_path}")

    try:
        loaded = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except TypeError:
        loaded = torch.load(ckpt_path, map_location=map_location)

    if isinstance(loaded, Mapping):
        # Common wrapped checkpoint formats.
        for key in ("state_dict", "model_state_dict", "model", "net"):
            candidate = loaded.get(key)
            if isinstance(candidate, Mapping):
                return candidate
        # Raw state_dict format.
        if loaded and all(isinstance(k, str) for k in loaded.keys()) and any(
            isinstance(v, torch.Tensor) for v in loaded.values()
        ):
            return loaded  # type: ignore[return-value]

    raise ValueError(
        f"Unsupported checkpoint format in {ckpt_path}. "
        "Expected a state_dict mapping or a wrapper containing state_dict/model_state_dict."
    )


def _infer_audio_vocab_size_from_state(state: Mapping[str, torch.Tensor]) -> int:
    weight_key = "model.lm_head.weight"
    bias_key = "model.lm_head.bias"
    if weight_key in state and isinstance(state[weight_key], torch.Tensor):
        return int(state[weight_key].shape[0])
    if bias_key in state and isinstance(state[bias_key], torch.Tensor):
        return int(state[bias_key].shape[0])
    raise ValueError(
        "Could not infer audio vocab size from checkpoint; expected model.lm_head.weight or model.lm_head.bias."
    )


def _should_fallback_audio_init(exc: Exception) -> bool:
    msg = str(exc).lower()
    triggers = (
        "can't load the model for 'facebook/wav2vec2-base'",
        "size mismatch for model.lm_head",
        "cannot send a request, as the client has been closed",
        "winerror 10013",
    )
    return any(t in msg for t in triggers)


def load_audio_model(device: str | torch.device | None = None) -> torch.nn.Module:
    resolved_device = resolve_device(device)
    cache_key = ("audio", str(resolved_device))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    state = load_checkpoint_safely(_AUDIO_CKPT_PATH, map_location=resolved_device)
    checkpoint_vocab = _infer_audio_vocab_size_from_state(state)

    if checkpoint_vocab != NUM_CLASSES:
        # Avoid forcing an online base-model download when checkpoint head shape
        # is known to diverge from the 28-class contract.
        model = _OfflineDysarthricWav2Vec2(vocab_size=checkpoint_vocab).to(
            resolved_device
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        _MODEL_CACHE[cache_key] = model
        return model

    try:
        model_cls = _load_audio_class()
        model = model_cls().to(resolved_device)
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        if not _should_fallback_audio_init(exc):
            raise
        vocab_size = _infer_audio_vocab_size_from_state(state)
        model = _OfflineDysarthricWav2Vec2(vocab_size=vocab_size).to(resolved_device)
        model.load_state_dict(state, strict=True)

    model.eval()
    _MODEL_CACHE[cache_key] = model
    return model


def load_video_model(device: str | torch.device | None = None) -> torch.nn.Module:
    resolved_device = resolve_device(device)
    cache_key = ("video", str(resolved_device))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model_cls = _load_video_class()
    model = model_cls().to(resolved_device)
    state = load_checkpoint_safely(_VIDEO_CKPT_PATH, map_location=resolved_device)
    model.load_state_dict(state, strict=True)
    model.eval()
    _MODEL_CACHE[cache_key] = model
    return model


def validate_logits_shape(
    logits: torch.Tensor,
    *,
    name: str,
    expected_time: int,
    expected_classes: int = NUM_CLASSES,
) -> None:
    if logits.ndim != 3:
        raise ValueError(
            f"{name} must be rank-3 [B,T,C], got shape {tuple(logits.shape)}"
        )
    if logits.shape[0] != 1:
        raise ValueError(
            f"{name} batch size must be 1 for runtime inference, got B={logits.shape[0]}"
        )
    if logits.shape[1] != expected_time:
        raise ValueError(
            f"{name} time dimension must be {expected_time}, got {logits.shape[1]}"
        )
    if logits.shape[2] != expected_classes:
        raise ValueError(
            f"{name} class dimension must be {expected_classes}, got {logits.shape[2]}"
        )


def _adapt_audio_logits_to_28_contract(
    audio_logits: torch.Tensor,
    warnings: list[str],
) -> torch.Tensor:
    """Map checkpoint-dependent audio head outputs into the 28-class contract.

    Contract target space:
      0 = blank, 1..26 = a..z, 27 = space

    If the audio checkpoint has extra trailing classes (e.g. 32 total), those
    classes are never produced by this project's transcript encoder (which emits
    only 1..27 targets). We conservatively fold all extra classes into blank via
    log-sum-exp, preserving probability mass rather than dropping it.
    """
    class_count = int(audio_logits.shape[-1])
    if class_count == NUM_CLASSES:
        return audio_logits
    if class_count < NUM_CLASSES:
        raise ValueError(
            "Audio logits class count is smaller than contract: "
            f"expected at least {NUM_CLASSES}, got {class_count}"
        )

    # Preserve mass from undefined trailing classes by marginalizing them into blank.
    blank_merged = torch.logsumexp(
        torch.cat((audio_logits[:, :, :1], audio_logits[:, :, NUM_CLASSES:]), dim=-1),
        dim=-1,
        keepdim=True,
    )
    remapped = torch.cat((blank_merged, audio_logits[:, :, 1:NUM_CLASSES]), dim=-1)
    warnings.append(
        "Audio checkpoint produced "
        f"{class_count} classes; remapped to {NUM_CLASSES} by folding classes "
        f"[{NUM_CLASSES}..{class_count - 1}] into blank index 0."
    )
    return remapped


def greedy_ctc_decode(
    logits_or_log_probs: torch.Tensor,
) -> tuple[str, list[int]]:
    if logits_or_log_probs.ndim == 3:
        if logits_or_log_probs.shape[0] != 1:
            raise ValueError(
                "greedy_ctc_decode expects batch size 1 when rank is 3."
            )
        token_stream = logits_or_log_probs.argmax(dim=-1).squeeze(0).tolist()
    elif logits_or_log_probs.ndim == 2:
        token_stream = logits_or_log_probs.argmax(dim=-1).tolist()
    else:
        raise ValueError(
            "greedy_ctc_decode expects [B,T,C] or [T,C], "
            f"got shape {tuple(logits_or_log_probs.shape)}"
        )

    collapsed: list[int] = []
    prev: int | None = None
    for token_id in token_stream:
        token_id = int(token_id)
        if token_id != prev:
            if token_id != 0:
                collapsed.append(token_id)
        prev = token_id

    chars: list[str] = []
    for token_id in collapsed:
        if 1 <= token_id <= 26:
            chars.append(chr(ord("a") + token_id - 1))
        elif token_id == 27:
            chars.append(" ")
        else:
            # Should not happen when class dimension is 28.
            raise ValueError(f"Invalid decoded token id {token_id}; expected range [0,27].")

    transcript = re.sub(r"\s+", " ", "".join(chars)).strip()
    return transcript, collapsed


def _to_array_or_tensor(value: Any, name: str) -> np.ndarray | torch.Tensor:
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value
    try:
        arr = np.asarray(value)
    except Exception as exc:
        raise TypeError(f"{name} must be numpy-like or torch.Tensor: {exc}") from exc
    if arr.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension.")
    return arr


def _prepare_video_input_tensor(video_75: torch.Tensor) -> torch.Tensor:
    if video_75.shape[0] != VIDEO_TARGET_FRAMES:
        raise ValueError(
            "Wrong video frame count after VFR normalization: "
            f"expected {VIDEO_TARGET_FRAMES}, got {video_75.shape[0]}"
        )

    if video_75.ndim == 3:
        # [T,H,W] -> [T,1,H,W]
        video_75 = video_75.unsqueeze(1)
    elif video_75.ndim == 4:
        if video_75.shape[1] == 1:
            # [T,1,H,W]
            pass
        elif video_75.shape[-1] == 1:
            # [T,H,W,1] -> [T,1,H,W]
            video_75 = video_75.permute(0, 3, 1, 2)
        else:
            raise ValueError(
                "video_75 must be [T,H,W], [T,1,H,W], or [T,H,W,1]; "
                f"got {tuple(video_75.shape)}"
            )
    else:
        raise ValueError(
            "video_75 must be rank 3 or 4 after normalization; "
            f"got shape {tuple(video_75.shape)}"
        )

    if video_75.shape[1] != 1:
        raise ValueError(
            f"Video channel count must be 1 for LipNet, got {video_75.shape[1]}"
        )
    if video_75.shape[2] != VIDEO_HEIGHT or video_75.shape[3] != VIDEO_WIDTH:
        raise ValueError(
            "Video spatial shape must be 64x64 for LipNet, got "
            f"{video_75.shape[2]}x{video_75.shape[3]}"
        )

    # Model expects [B,T,1,H,W].
    return video_75.unsqueeze(0).to(dtype=torch.float32)


def run_inference(
    audio: Any,
    video_frames: Any,
    video_timestamps: Any = None,
    *,
    device: str | torch.device | None = None,
    alpha: float = 0.5,
    tau_a: float = 1.0,
    tau_v: float = 1.0,
    beta_a: float = 0.0,
    beta_v: float = 0.0,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    warnings: list[str] = []
    started = time.perf_counter()
    resolved_device = resolve_device(device)

    try:
        contracts = _load_contracts()
        normalize_video_vfr_to_75 = contracts["normalize_video_vfr_to_75"]
        standardize_audio_robust_valid_only = contracts[
            "standardize_audio_robust_valid_only"
        ]
        late_fuse_ctc_logits_calibrated = contracts[
            "late_fuse_ctc_logits_calibrated"
        ]

        t_load0 = time.perf_counter()
        audio_model = load_audio_model(resolved_device)
        video_model = load_video_model(resolved_device)
        timings["model_load_s"] = round(time.perf_counter() - t_load0, 4)

        with torch.inference_mode():
            # 1) Audio preprocessing.
            t_a0 = time.perf_counter()
            audio_input_raw = _to_array_or_tensor(audio, "audio")
            audio_48080 = standardize_audio_robust_valid_only(
                audio_input_raw, target_samples=AUDIO_TARGET_SAMPLES
            )
            if audio_48080.ndim != 1 or audio_48080.numel() != AUDIO_TARGET_SAMPLES:
                raise ValueError(
                    "Wrong audio sample length after preprocessing: "
                    f"expected 1D tensor with {AUDIO_TARGET_SAMPLES} samples, got "
                    f"shape {tuple(audio_48080.shape)}"
                )
            audio_batch = (
                audio_48080.unsqueeze(0)
                .to(device=resolved_device, dtype=torch.float32, non_blocking=True)
            )
            timings["audio_preprocess_s"] = round(time.perf_counter() - t_a0, 4)

            # 2) Audio forward pass.
            t_a1 = time.perf_counter()
            with _autocast_context(resolved_device):
                audio_logits_gpu = audio_model(audio_batch)
            audio_logits_gpu = _adapt_audio_logits_to_28_contract(
                audio_logits_gpu, warnings
            )

            validate_logits_shape(
                audio_logits_gpu, name="audio_logits", expected_time=AUDIO_TIME_STEPS
            )
            audio_logits = maybe_move_to_cpu(audio_logits_gpu)
            audio_transcript, audio_token_ids = greedy_ctc_decode(audio_logits)
            timings["audio_forward_s"] = round(time.perf_counter() - t_a1, 4)

            # Release large audio tensors before video path.
            del audio_batch
            del audio_48080
            del audio_logits_gpu
            clear_cuda_memory()

            # 3) Video preprocessing.
            t_v0 = time.perf_counter()
            video_input_raw = _to_array_or_tensor(video_frames, "video_frames")
            n_input_frames = int(video_input_raw.shape[0])
            if n_input_frames <= 0:
                raise ValueError("video_frames must contain at least one frame.")

            if video_timestamps is None:
                video_timestamps = np.linspace(
                    0.0,
                    3000.0,
                    num=n_input_frames,
                    endpoint=False,
                    dtype=np.float32,
                )
                warnings.append(
                    "video_timestamps was None; generated uniform timestamps over 3000 ms."
                )
            else:
                video_timestamps = _to_array_or_tensor(
                    video_timestamps, "video_timestamps"
                )

            video_75, valid_mask_75 = normalize_video_vfr_to_75(
                video_input_raw,
                video_timestamps,
                duration_ms=3000.0,
                tol_ms=60.0,
            )
            if video_75.shape[0] != VIDEO_TARGET_FRAMES:
                raise ValueError(
                    "Wrong video frame count after VFR normalization: "
                    f"expected {VIDEO_TARGET_FRAMES}, got {video_75.shape[0]}"
                )
            video_batch = (
                _prepare_video_input_tensor(video_75)
                .to(device=resolved_device, dtype=torch.float32, non_blocking=True)
            )
            timings["video_preprocess_s"] = round(time.perf_counter() - t_v0, 4)

            # 4) Video forward pass.
            t_v1 = time.perf_counter()
            with _autocast_context(resolved_device):
                video_logits_gpu = video_model(video_batch)
            validate_logits_shape(
                video_logits_gpu, name="video_logits", expected_time=VIDEO_TARGET_FRAMES
            )
            video_logits = maybe_move_to_cpu(video_logits_gpu)
            video_transcript, video_token_ids = greedy_ctc_decode(video_logits)
            valid_mask_75 = maybe_move_to_cpu(valid_mask_75.to(dtype=torch.float32))
            timings["video_forward_s"] = round(time.perf_counter() - t_v1, 4)

            # Release large video tensors before fusion.
            del video_batch
            del video_75
            del video_logits_gpu
            clear_cuda_memory()

            # 5) Calibrated late fusion + decode.
            t_f0 = time.perf_counter()
            fused_log_probs = late_fuse_ctc_logits_calibrated(
                audio_logits,
                video_logits,
                valid_mask_75,
                alpha=alpha,
                tau_a=tau_a,
                tau_v=tau_v,
                beta_a=beta_a,
                beta_v=beta_v,
            )
            validate_logits_shape(
                fused_log_probs,
                name="fused_log_probs",
                expected_time=AUDIO_TIME_STEPS,
            )
            fused_transcript, fused_token_ids = greedy_ctc_decode(fused_log_probs)
            timings["fusion_decode_s"] = round(time.perf_counter() - t_f0, 4)

        timings["total_s"] = round(time.perf_counter() - started, 4)

        return {
            # Backward-compatible transcript field remains fused output.
            "transcript": fused_transcript,
            "audio_transcript": audio_transcript,
            "video_transcript": video_transcript,
            "fused_transcript": fused_transcript,
            "audio_token_ids": audio_token_ids,
            "video_token_ids": video_token_ids,
            "fused_token_ids": fused_token_ids,
            "audio_logits_shape": list(audio_logits.shape),
            "video_logits_shape": list(video_logits.shape),
            "fused_logits_or_log_probs_shape": list(fused_log_probs.shape),
            "device": str(resolved_device),
            "mixed_precision": {
                "autocast_enabled": resolved_device.type == "cuda",
                "autocast_dtype": "float16" if resolved_device.type == "cuda" else None,
                "audio_logits_dtype": str(audio_logits.dtype),
                "video_logits_dtype": str(video_logits.dtype),
                "fused_dtype": str(fused_log_probs.dtype),
            },
            "warnings": warnings,
            "timing": timings,
            "checkpoint_paths": {
                "audio": str(_AUDIO_CKPT_PATH.resolve()),
                "video": str(_VIDEO_CKPT_PATH.resolve()),
            },
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            clear_cuda_memory()
            raise RuntimeError(
                "CUDA OOM during multimodal inference. "
                "Try CPU fallback (`device='cpu'`) or reduce retained tensors per request."
            ) from exc
        raise


def _todo_cli_hook() -> None:
    print("TODO: wire backend media decoding to call run_inference(audio, video_frames, video_timestamps).")
    print("No heavy decoding dependencies are added in this module.")


if __name__ == "__main__":
    _todo_cli_hook()
