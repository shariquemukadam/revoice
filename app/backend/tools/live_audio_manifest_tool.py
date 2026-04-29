from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any


THIS_FILE = Path(__file__).resolve()
BACKEND_ROOT = THIS_FILE.parents[1]
REPO_ROOT = THIS_FILE.parents[3]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

LIVE_AUDIO_ROOT = REPO_ROOT / "data" / "live_audio"
LIVE_AUDIO_DIRS = [
    LIVE_AUDIO_ROOT,
    LIVE_AUDIO_ROOT / "raw",
    LIVE_AUDIO_ROOT / "manifests",
    LIVE_AUDIO_ROOT / "splits",
]

REQUIRED_INPUT_COLUMNS = ["wav_path", "text", "source", "phrase_id"]
MANIFEST_COLUMNS = [
    "id",
    "wav_path",
    "text",
    "normalized_text",
    "source",
    "phrase_id",
    "speaker_tag",
    "capture_date",
    "notes",
]

VALID_NORMALIZED_RE = re.compile(r"^[a-z ]+$")


def normalize_text_28(text: str) -> str:
    """Normalize text to the runtime 28-class vocabulary: a-z plus space."""
    lowered = (text or "").lower()
    letters_and_spaces = re.sub(r"[^a-z]+", " ", lowered)
    return re.sub(r"\s+", " ", letters_and_spaces).strip()


def _today_iso() -> str:
    return dt.date.today().isoformat()


def _safe_strip(value: Any) -> str:
    return str(value or "").strip()


def _resolve_audio_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path.resolve()

    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    return (base_dir / path).resolve()


def _row_location(row_number: int) -> str:
    return f"row {row_number}"


def ensure_live_audio_dirs() -> list[str]:
    created_or_present: list[str] = []
    for directory in LIVE_AUDIO_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        created_or_present.append(str(directory))
    return created_or_present


def _read_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return rows, fieldnames


def _write_csv_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _check_required_columns(
    fieldnames: list[str],
    required_columns: list[str],
) -> list[str]:
    missing = [column for column in required_columns if column not in fieldnames]
    if not missing:
        return []
    return [f"Missing required column(s): {', '.join(missing)}"]


def build_manifest_rows(source_csv: Path) -> tuple[list[dict[str, str]], list[str]]:
    rows, fieldnames = _read_csv_rows(source_csv)
    errors = _check_required_columns(fieldnames, REQUIRED_INPUT_COLUMNS)
    if errors:
        return [], errors

    today = _today_iso()
    manifest_rows: list[dict[str, str]] = []

    for index, row in enumerate(rows, start=1):
        text = _safe_strip(row.get("text"))
        normalized_text = normalize_text_28(text)
        wav_path_raw = _safe_strip(row.get("wav_path"))
        row_id = _safe_strip(row.get("id")) or f"live_{index:06d}"
        capture_date = _safe_strip(row.get("capture_date")) or today
        speaker_tag = _safe_strip(row.get("speaker_tag")) or "user_primary"

        resolved_wav_path = (
            str(_resolve_audio_path(wav_path_raw, source_csv.parent)) if wav_path_raw else ""
        )

        manifest_rows.append(
            {
                "id": row_id,
                "wav_path": resolved_wav_path,
                "text": text,
                "normalized_text": normalized_text,
                "source": _safe_strip(row.get("source")),
                "phrase_id": _safe_strip(row.get("phrase_id")),
                "speaker_tag": speaker_tag,
                "capture_date": capture_date,
                "notes": _safe_strip(row.get("notes")),
            }
        )

    validation = validate_manifest_rows(manifest_rows, base_dir=source_csv.parent)
    errors.extend(validation["errors"])
    return manifest_rows, errors


def validate_manifest_rows(
    rows: list[dict[str, str]],
    *,
    base_dir: Path,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: dict[str, int] = {}
    seen_wav_paths: dict[str, int] = {}

    for index, row in enumerate(rows, start=1):
        location = _row_location(index)
        row_id = _safe_strip(row.get("id"))
        wav_path_raw = _safe_strip(row.get("wav_path"))
        text = _safe_strip(row.get("text"))
        normalized_text = _safe_strip(row.get("normalized_text"))

        if not row_id:
            errors.append(f"{location}: id is empty")
        elif row_id in seen_ids:
            errors.append(
                f"{location}: duplicate id '{row_id}' also seen at row {seen_ids[row_id]}"
            )
        else:
            seen_ids[row_id] = index

        if not wav_path_raw:
            errors.append(f"{location}: wav_path is empty")
        else:
            resolved_wav_path = _resolve_audio_path(wav_path_raw, base_dir)
            wav_key = os.path.normcase(str(resolved_wav_path))
            if not resolved_wav_path.exists() or not resolved_wav_path.is_file():
                errors.append(f"{location}: wav_path does not exist: {wav_path_raw}")
            if wav_key in seen_wav_paths:
                errors.append(
                    f"{location}: duplicate wav_path '{wav_path_raw}' also seen at row "
                    f"{seen_wav_paths[wav_key]}"
                )
            else:
                seen_wav_paths[wav_key] = index

        if not text:
            errors.append(f"{location}: text is empty")

        if not normalized_text:
            errors.append(f"{location}: normalized_text is empty after normalization")
        elif not VALID_NORMALIZED_RE.fullmatch(normalized_text):
            errors.append(
                f"{location}: normalized_text contains characters outside a-z plus space"
            )

        recomputed = normalize_text_28(text)
        if text and normalized_text and normalized_text != recomputed:
            warnings.append(
                f"{location}: normalized_text differs from recomputed normalization"
            )

    return {
        "row_count": len(rows),
        "valid": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "duplicate_id_count": max(0, len(rows) - len(seen_ids)),
        "duplicate_wav_path_count": max(0, len(rows) - len(seen_wav_paths)),
    }


def validate_manifest_file(manifest_csv: Path) -> dict[str, Any]:
    rows, fieldnames = _read_csv_rows(manifest_csv)
    errors = _check_required_columns(fieldnames, MANIFEST_COLUMNS)
    validation = validate_manifest_rows(rows, base_dir=manifest_csv.parent)
    if errors:
        validation["valid"] = False
        validation["errors"] = errors + validation["errors"]
        validation["error_count"] = len(validation["errors"])
    validation["manifest_path"] = str(manifest_csv)
    return validation


def _normalized_ratios(train_ratio: float, dev_ratio: float, eval_ratio: float) -> tuple[float, float, float]:
    ratios = [float(train_ratio), float(dev_ratio), float(eval_ratio)]
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("Split ratios must be non-negative.")
    total = sum(ratios)
    if total <= 0:
        raise ValueError("At least one split ratio must be greater than zero.")
    return ratios[0] / total, ratios[1] / total, ratios[2] / total


def split_manifest_rows(
    rows: list[dict[str, str]],
    *,
    train_ratio: float,
    dev_ratio: float,
    eval_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    train_norm, dev_norm, eval_norm = _normalized_ratios(
        train_ratio, dev_ratio, eval_ratio
    )
    shuffled = list(rows)
    random.Random(int(seed)).shuffle(shuffled)

    total = len(shuffled)
    if total == 0:
        return {"train": [], "dev": [], "eval": []}

    eval_count = max(1, int(round(total * eval_norm)))
    eval_count = min(total, eval_count)
    remaining_after_eval = total - eval_count

    dev_count = int(round(total * dev_norm))
    dev_count = min(remaining_after_eval, dev_count)
    train_count = total - eval_count - dev_count

    train_rows = shuffled[:train_count]
    dev_rows = shuffled[train_count : train_count + dev_count]
    eval_rows = shuffled[train_count + dev_count :]
    return {"train": train_rows, "dev": dev_rows, "eval": eval_rows}


def make_manifest(source_csv: Path, manifest_out: Path) -> int:
    rows, errors = build_manifest_rows(source_csv)
    if errors:
        print_summary(
            {
                "mode": "make_manifest_from_csv",
                "source_csv": str(source_csv),
                "manifest_out": str(manifest_out),
                "written": False,
                "valid": False,
                "row_count": len(rows),
                "errors": errors,
            }
        )
        return 1

    _write_csv_rows(manifest_out, rows, MANIFEST_COLUMNS)
    print_summary(
        {
            "mode": "make_manifest_from_csv",
            "source_csv": str(source_csv),
            "manifest_out": str(manifest_out),
            "written": True,
            "valid": True,
            "row_count": len(rows),
        }
    )
    return 0


def split_manifest(
    manifest_csv: Path,
    *,
    train_ratio: float,
    dev_ratio: float,
    eval_ratio: float,
    seed: int,
) -> int:
    validation = validate_manifest_file(manifest_csv)
    if not validation["valid"]:
        print_summary(
            {
                "mode": "split_manifest",
                "manifest_path": str(manifest_csv),
                "written": False,
                "validation": validation,
            }
        )
        return 1

    rows, _fieldnames = _read_csv_rows(manifest_csv)
    splits = split_manifest_rows(
        rows,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        eval_ratio=eval_ratio,
        seed=seed,
    )

    out_dir = LIVE_AUDIO_ROOT / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_rows in splits.items():
        _write_csv_rows(out_dir / f"{split_name}.csv", split_rows, MANIFEST_COLUMNS)

    print_summary(
        {
            "mode": "split_manifest",
            "manifest_path": str(manifest_csv),
            "splits_out_dir": str(out_dir),
            "written": True,
            "seed": int(seed),
            "ratios_requested": {
                "train": float(train_ratio),
                "dev": float(dev_ratio),
                "eval": float(eval_ratio),
            },
            "row_counts": {name: len(split_rows) for name, split_rows in splits.items()},
            "eval_has_at_least_one_row_if_possible": (
                len(rows) == 0 or len(splits["eval"]) >= 1
            ),
        }
    )
    return 0


def _now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _mean_or_none(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _metric_values(audit_rows: list[dict[str, Any]], metric_name: str) -> list[float]:
    values: list[float] = []
    for row in audit_rows:
        audit_result = row.get("audit_result")
        if not isinstance(audit_result, dict) or audit_result.get("status") != "ok":
            continue
        metrics = audit_result.get("metrics")
        if not isinstance(metrics, dict):
            continue
        value = metrics.get(metric_name)
        if value is not None:
            values.append(float(value))
    return values


def _summarize_group(
    audit_rows: list[dict[str, Any]],
    group_key: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in audit_rows:
        manifest_row = row.get("manifest_row", {})
        if not isinstance(manifest_row, dict):
            continue
        key = _safe_strip(manifest_row.get(group_key)) or "unknown"
        grouped.setdefault(key, []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for key, rows in sorted(grouped.items()):
        success_count = sum(
            1
            for row in rows
            if isinstance(row.get("audit_result"), dict)
            and row["audit_result"].get("status") == "ok"
        )
        summary[key] = {
            "count": len(rows),
            "success_count": success_count,
            "failed_count": len(rows) - success_count,
            "mean_cer": _mean_or_none(_metric_values(rows, "cer")),
            "mean_wer": _mean_or_none(_metric_values(rows, "wer")),
        }
    return summary


def _summarize_baseline_audit(audit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    success_count = sum(
        1
        for row in audit_rows
        if isinstance(row.get("audit_result"), dict)
        and row["audit_result"].get("status") == "ok"
    )
    return {
        "row_count": len(audit_rows),
        "success_count": success_count,
        "failed_count": len(audit_rows) - success_count,
        "mean_cer": _mean_or_none(_metric_values(audit_rows, "cer")),
        "mean_wer": _mean_or_none(_metric_values(audit_rows, "wer")),
        "by_source": _summarize_group(audit_rows, "source"),
        "by_phrase_id": _summarize_group(audit_rows, "phrase_id"),
    }


def run_baseline_audit(
    manifest_csv: Path,
    *,
    limit: int | None,
) -> int:
    if limit is not None and int(limit) <= 0:
        print("--limit must be greater than zero when supplied.", file=sys.stderr)
        return 2

    validation = validate_manifest_file(manifest_csv)
    if not validation["valid"]:
        print_summary(
            {
                "mode": "baseline_audit",
                "manifest_path": str(manifest_csv),
                "written": False,
                "validation": validation,
            }
        )
        return 1

    try:
        from app.backend.tools import audio_branch_audit as branch_audit  # type: ignore
    except Exception:  # pragma: no cover - direct script fallback
        import audio_branch_audit as branch_audit  # type: ignore

    rows, _fieldnames = _read_csv_rows(manifest_csv)
    selected_rows = rows[: int(limit)] if limit is not None else rows

    resolved_device = branch_audit.multimodal_inference.resolve_device("cpu")
    t_load = time.perf_counter()
    audio_model = branch_audit.multimodal_inference.load_audio_model(
        device=resolved_device
    )
    model_load_s = round(time.perf_counter() - t_load, 4)

    audit_rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected_rows, start=1):
        wav_path = _resolve_audio_path(_safe_strip(row.get("wav_path")), manifest_csv.parent)
        expected_text = _safe_strip(row.get("text")) or _safe_strip(
            row.get("normalized_text")
        )
        audit_result = branch_audit._audit_single_wav(
            wav_path,
            audio_model=audio_model,
            resolved_device=resolved_device,
            expected_text=expected_text,
        )
        audit_rows.append(
            {
                "manifest_index": index,
                "manifest_row": row,
                "audit_result": audit_result,
            }
        )

    summary = _summarize_baseline_audit(audit_rows)
    out_path = (
        LIVE_AUDIO_ROOT
        / "manifests"
        / f"baseline_audit_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    payload = {
        "mode": "live_audio_baseline_audit",
        "timestamp_utc": _now_utc_iso(),
        "manifest_path": str(manifest_csv),
        "limit": int(limit) if limit is not None else None,
        "device_resolved": str(resolved_device),
        "checkpoint_audio_path": str(
            branch_audit.multimodal_inference._AUDIO_CKPT_PATH.resolve()
        ),
        "model_load_s": model_load_s,
        "summary": summary,
        "rows": audit_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print_summary(
        {
            "mode": "baseline_audit",
            "manifest_path": str(manifest_csv),
            "json_out": str(out_path),
            "written": True,
            "limit": int(limit) if limit is not None else None,
            "row_count": summary["row_count"],
            "success_count": summary["success_count"],
            "failed_count": summary["failed_count"],
            "mean_cer": summary["mean_cer"],
            "mean_wer": summary["mean_wer"],
            "by_source": summary["by_source"],
            "by_phrase_id": summary["by_phrase_id"],
        }
    )
    return 0 if summary["failed_count"] == 0 else 1


def print_summary(payload: dict[str, Any]) -> None:
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            print(f"{key}: {value}")
        else:
            print(f"{key}: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare live-audio manifests and deterministic splits. "
            "Tooling only: no training, checkpoint edits, or backend inference changes."
        )
    )
    parser.add_argument(
        "--init-live-audio-dirs",
        action="store_true",
        help="Create data/live_audio/raw, manifests, and splits directories.",
    )
    parser.add_argument(
        "--make-manifest-from-csv",
        default=None,
        help="Input CSV with wav_path,text,source,phrase_id columns.",
    )
    parser.add_argument(
        "--manifest-out",
        default=None,
        help="Output manifest CSV path for --make-manifest-from-csv.",
    )
    parser.add_argument(
        "--validate-only",
        default=None,
        help="Validate an existing manifest CSV and write no files.",
    )
    parser.add_argument(
        "--split-manifest",
        default=None,
        help="Validate and split an existing manifest CSV into train/dev/eval CSV files.",
    )
    parser.add_argument(
        "--baseline-audit",
        default=None,
        help=(
            "Run existing audio_branch_audit logic for each manifest row using text "
            "as expected transcript. Writes baseline_audit_*.json under manifests."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of rows to process for --baseline-audit.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    actions = [
        bool(args.init_live_audio_dirs),
        bool(args.make_manifest_from_csv),
        bool(args.validate_only),
        bool(args.split_manifest),
        bool(args.baseline_audit),
    ]
    if sum(actions) != 1:
        print(
            "Choose exactly one action: --init-live-audio-dirs, "
            "--make-manifest-from-csv, --validate-only, --split-manifest, "
            "or --baseline-audit.",
            file=sys.stderr,
        )
        return 2

    if args.init_live_audio_dirs:
        created_or_present = ensure_live_audio_dirs()
        print_summary(
            {
                "mode": "init_live_audio_dirs",
                "live_audio_root": str(LIVE_AUDIO_ROOT),
                "directories": created_or_present,
            }
        )
        return 0

    if args.make_manifest_from_csv:
        if not args.manifest_out:
            print("--manifest-out is required with --make-manifest-from-csv.", file=sys.stderr)
            return 2
        return make_manifest(Path(args.make_manifest_from_csv), Path(args.manifest_out))

    if args.validate_only:
        validation = validate_manifest_file(Path(args.validate_only))
        print_summary({"mode": "validate_only", **validation})
        return 0 if validation["valid"] else 1

    if args.split_manifest:
        try:
            return split_manifest(
                Path(args.split_manifest),
                train_ratio=float(args.train_ratio),
                dev_ratio=float(args.dev_ratio),
                eval_ratio=float(args.eval_ratio),
                seed=int(args.seed),
            )
        except ValueError as exc:
            print(f"Invalid split configuration: {exc}", file=sys.stderr)
            return 2

    if args.baseline_audit:
        return run_baseline_audit(
            Path(args.baseline_audit),
            limit=args.limit,
        )

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
