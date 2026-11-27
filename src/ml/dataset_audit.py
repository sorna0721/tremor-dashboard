"""
Machine learning dataset sufficiency audit for the Tremor Monitoring System.

Enforces scientific and engineering integrity rules before any ML training:
- Scans ONLY real hardware recordings in ``data/raw/`` (strictly ignoring any
  ``is_simulated=True`` or ``SIM_`` prefixed files).
- Requires explicit ``subject_id`` and ``label`` metadata tags in ``.meta.json``.
- Verifies minimum subject count, per-class session count, and estimated
  window count before marking the dataset ready for subject-wise CV.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.storage.file_manager import list_sessions
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


@dataclass
class DatasetAuditReport:
    """Structured ML dataset sufficiency audit for real hardware recordings."""

    raw_data_dir: str
    is_ready_for_ml: bool
    total_csv_files_scanned: int
    ignored_simulated_files: int
    valid_real_recordings: int
    labeled_real_recordings: int
    unique_subjects: int
    subjects_per_class: dict[str, int]
    sessions_per_class: dict[str, int]
    estimated_windows_per_class: dict[str, int]
    min_subjects_required: int
    min_sessions_per_class_required: int
    min_windows_per_class_required: int
    recommended_cv_strategy: str
    blocking_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = ENGINEERING_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report to a JSON-compatible dictionary."""
        return asdict(self)


def _estimate_window_count(
    validation_meta: dict[str, Any],
    window_sec: float,
    overlap_ratio: float,
    default_fs_hz: float,
) -> int:
    """Estimate number of sliding windows from recorded sample count & rate."""
    num_samples = validation_meta.get("num_samples")
    est_fs = validation_meta.get("estimated_fs_hz") or default_fs_hz
    if not num_samples or not est_fs or float(est_fs) <= 0:
        return 0

    win_samples = int(round(window_sec * float(est_fs)))
    if int(num_samples) < win_samples or win_samples < 4:
        return 0

    step_samples = max(1, int(round(win_samples * (1.0 - overlap_ratio))))
    return 1 + (int(num_samples) - win_samples) // step_samples


def _extract_subject_and_label(meta: dict[str, Any]) -> tuple[str | None, str | None]:
    """Read subject_id and label from top-level metadata or optional ml_tags dict."""
    ml_tags = meta.get("ml_tags") if isinstance(meta.get("ml_tags"), dict) else {}
    raw_subject = meta.get("subject_id") or ml_tags.get("subject_id")
    raw_label = meta.get("label") or ml_tags.get("label")

    subject = str(raw_subject).strip() if raw_subject not in (None, "") else None
    label = str(raw_label).strip() if raw_label not in (None, "") else None
    return subject, label


def audit_ml_dataset(
    raw_data_dir: Path | str | None = None,
    *,
    config: dict[str, Any] | None = None,
    min_subjects: int = 5,
    min_sessions_per_class: int = 5,
    min_windows_per_class: int = 20,
) -> DatasetAuditReport:
    """Audit real hardware recordings in ``data/raw/`` for ML readiness.

    Explicitly excludes simulated files (``SIM_`` prefix, ``is_simulated=True``,
    or ``data_source="simulated"``) so synthetic waveforms never inflate real
    dataset sufficiency counts.

    Args:
        raw_data_dir: Directory containing real hardware CSV + ``.meta.json``
            recordings. Defaults to ``config["paths"]["raw_data_dir"]``.
        config: Validated configuration dictionary. Loads default if omitted.
        min_subjects: Minimum distinct real subjects required for subject-wise CV.
        min_sessions_per_class: Minimum labeled real recordings per class.
        min_windows_per_class: Minimum estimated sliding windows per class.

    Returns:
        ``DatasetAuditReport`` with ``is_ready_for_ml`` flag, per-class counts,
        ``blocking_reasons``, and ``recommended_cv_strategy``.
    """
    active_config = config if config is not None else load_config()
    if raw_data_dir is None:
        raw_path = Path(active_config["paths"]["raw_data_dir"])
        if not raw_path.is_absolute():
            raw_path = PROJECT_ROOT / raw_path
    else:
        raw_path = Path(raw_data_dir)

    window_sec = float(active_config["features"]["window_sec"])
    overlap_ratio = float(active_config["features"]["overlap_ratio"])
    default_fs = float(active_config["hardware"]["target_sampling_rate_hz"])

    csv_files = list_sessions(raw_path)
    ignored_simulated = 0
    valid_real = 0
    labeled_real = 0
    warnings: list[str] = []

    all_subjects: set[str] = set()
    class_subjects: dict[str, set[str]] = defaultdict(set)
    sessions_per_class: dict[str, int] = defaultdict(int)
    windows_per_class: dict[str, int] = defaultdict(int)

    for csv_path in csv_files:
        meta_path = csv_path.with_suffix(".meta.json")
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                warnings.append(f"Corrupted metadata sidecar {meta_path.name}: {exc}")
                continue
        else:
            if csv_path.name.upper().startswith("SIM_"):
                ignored_simulated += 1
                warnings.append(
                    f"Ignored simulated file in raw_data_dir: {csv_path.name}"
                )
            else:
                warnings.append(
                    f"Skipped {csv_path.name}: missing .meta.json sidecar."
                )
            continue

        # Strictly exclude any simulated dataset
        is_sim = (
            csv_path.name.upper().startswith("SIM_")
            or meta.get("is_simulated") is True
            or meta.get("data_source") == "simulated"
        )
        if is_sim:
            ignored_simulated += 1
            warnings.append(
                f"Ignored simulated file in raw_data_dir: {csv_path.name}"
            )
            continue

        val_meta = meta.get("validation") or {}
        if val_meta.get("is_valid") is not True:
            warnings.append(
                f"Skipped {csv_path.name}: recording did not pass validation."
            )
            continue

        valid_real += 1

        subject_id, label = _extract_subject_and_label(meta)
        if not subject_id or not label:
            warnings.append(
                f"Skipped {csv_path.name}: missing required 'subject_id' and/or 'label' in .meta.json."
            )
            continue

        labeled_real += 1
        all_subjects.add(subject_id)
        class_subjects[label].add(subject_id)
        sessions_per_class[label] += 1
        windows_per_class[label] += _estimate_window_count(
            val_meta,
            window_sec=window_sec,
            overlap_ratio=overlap_ratio,
            default_fs_hz=default_fs,
        )

    blocking_reasons: list[str] = []
    if labeled_real == 0:
        blocking_reasons.append(
            f"No valid, labeled real hardware recordings found in '{raw_path}'. "
            "Collect real ESP32 sessions and tag 'subject_id' and 'label' in .meta.json."
        )
    if len(sessions_per_class) < 2:
        blocking_reasons.append(
            f"Need at least 2 distinct signal-pattern classes (e.g., 'tremor' and "
            f"'non_tremor'), found {len(sessions_per_class)}."
        )
    if len(all_subjects) < min_subjects:
        blocking_reasons.append(
            f"Insufficient real subjects: found {len(all_subjects)}, need at least "
            f"{min_subjects} unique subjects for reliable subject-wise evaluation."
        )

    for cls_name in sorted(sessions_per_class):
        sess_count = sessions_per_class[cls_name]
        win_count = windows_per_class[cls_name]
        subj_count = len(class_subjects[cls_name])

        if sess_count < min_sessions_per_class:
            blocking_reasons.append(
                f"Class '{cls_name}' has {sess_count} real session(s), need at least "
                f"{min_sessions_per_class}."
            )
        if win_count < min_windows_per_class:
            blocking_reasons.append(
                f"Class '{cls_name}' has ~{win_count} sliding windows, need at least "
                f"{min_windows_per_class}."
            )
        if subj_count < 2:
            blocking_reasons.append(
                f"Class '{cls_name}' appears in only {subj_count} subject(s); "
                "need >= 2 subjects per class for out-of-subject evaluation."
            )

    is_ready = len(blocking_reasons) == 0
    if not is_ready:
        recommended_cv = (
            "Gated — collect labeled multi-subject hardware recordings before training ML."
        )
    elif len(all_subjects) <= 10:
        recommended_cv = (
            f"LeaveOneGroupOut (LOSO across {len(all_subjects)} subjects, grouped by subject_id)"
        )
    else:
        recommended_cv = (
            f"GroupKFold (5 folds across {len(all_subjects)} subjects, grouped by subject_id)"
        )

    report = DatasetAuditReport(
        raw_data_dir=str(raw_path),
        is_ready_for_ml=is_ready,
        total_csv_files_scanned=len(csv_files),
        ignored_simulated_files=ignored_simulated,
        valid_real_recordings=valid_real,
        labeled_real_recordings=labeled_real,
        unique_subjects=len(all_subjects),
        subjects_per_class={k: len(v) for k, v in sorted(class_subjects.items())},
        sessions_per_class=dict(sorted(sessions_per_class.items())),
        estimated_windows_per_class=dict(sorted(windows_per_class.items())),
        min_subjects_required=min_subjects,
        min_sessions_per_class_required=min_sessions_per_class,
        min_windows_per_class_required=min_windows_per_class,
        recommended_cv_strategy=recommended_cv,
        blocking_reasons=blocking_reasons,
        warnings=warnings,
    )

    logger.info(
        "ML dataset audit (%s): ready=%s, real_valid=%d, labeled=%d, subjects=%d, ignored_sim=%d",
        raw_path,
        report.is_ready_for_ml,
        report.valid_real_recordings,
        report.labeled_real_recordings,
        report.unique_subjects,
        report.ignored_simulated_files,
    )
    return report


if __name__ == "__main__":
    cfg = load_config()
    audit = audit_ml_dataset(config=cfg)

    print("\n--- ML Dataset Sufficiency Audit (data/raw/) ---")
    print(f"Disclaimer:               {audit.disclaimer}")
    print(f"Raw Data Directory:       {audit.raw_data_dir}")
    print(f"Ready for ML Training:    {audit.is_ready_for_ml}")
    print(f"CSV Files Scanned:        {audit.total_csv_files_scanned}")
    print(f"Ignored Simulated Files:  {audit.ignored_simulated_files}")
    print(f"Valid Real Recordings:    {audit.valid_real_recordings}")
    print(f"Labeled Real Recordings:  {audit.labeled_real_recordings}")
    print(
        f"Unique Real Subjects:     {audit.unique_subjects} "
        f"(minimum required: {audit.min_subjects_required})"
    )
    print(f"Sessions per Class:       {audit.sessions_per_class}")
    print(f"Est. Windows per Class:   {audit.estimated_windows_per_class}")
    print(f"Recommended CV Strategy:  {audit.recommended_cv_strategy}")
    if audit.blocking_reasons:
        print("\nBlocking Reasons:")
        for reason in audit.blocking_reasons:
            print(f"  - {reason}")
    if audit.warnings:
        print("\nAudit Warnings:")
        for warn in audit.warnings:
            print(f"  - {warn}")
