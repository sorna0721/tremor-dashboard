"""
UI-independent offline analysis pipeline and caching backend for the Streamlit
dashboard.

Coordinates session discovery, loading, validation, IMU/EMG preprocessing,
windowed feature extraction, tremor analysis, and IMU+EMG sensor fusion without
mutating input DataFrames or config/settings.yaml.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import sys
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.acquisition.validator import ValidationReport, validate_dataframe
from src.analysis.tremor_analyzer import SessionTremorReport, analyze_tremor_session
from src.features.emg_features import extract_emg_features
from src.features.imu_features import extract_imu_features
from src.fusion.sensor_fusion import (
    FusionSessionReport,
    _inject_emg_with_lead,
    evaluate_fusion_session,
)
from src.preprocessing.emg_preprocessor import EmgQualityReport, preprocess_emg_dataframe
from src.preprocessing.imu_preprocessor import (
    estimate_sampling_rate_hz,
    preprocess_imu_dataframe,
)
from src.storage.file_manager import list_sessions, load_session
from src.utils.config_loader import PROJECT_ROOT, load_config
from src.utils.simulator import generate_synthetic_data, save_simulated_session

logger = logging.getLogger(__name__)


@dataclass
class OfflinePipelineResult:
    """Structured container returned by ``run_offline_pipeline``."""

    metadata: dict[str, Any]
    is_simulated: bool
    has_emg: bool
    fs_hz: float
    validation_report: ValidationReport
    processed_df: pd.DataFrame
    emg_quality_report: EmgQualityReport | None = None
    imu_features_df: pd.DataFrame | None = None
    emg_features_df: pd.DataFrame | None = None
    tremor_report: SessionTremorReport | None = None
    fusion_report: FusionSessionReport | None = None
    fused_features_df: pd.DataFrame | None = None
    pipeline_warnings: list[str] = field(default_factory=list)


def infer_is_simulated(metadata: dict[str, Any], csv_path: Path | None = None) -> bool:
    """Determine whether a session is simulated from metadata or file provenance."""
    if metadata.get("is_simulated") is True:
        return True
    if metadata.get("data_source") == "simulated":
        return True
    if metadata.get("is_simulated") is False or metadata.get("data_source") == "hardware":
        return False
    if csv_path is not None:
        if csv_path.name.upper().startswith("SIM_"):
            return True
        if "simulated" in {part.lower() for part in csv_path.parts}:
            return True
    return False


def discover_recordings(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Discover all CSV recordings in data/raw/ and data/simulated/, newest first.

    Reads lightweight ``.meta.json`` sidecars when available so history tables
    and sidebar dropdowns load rapidly without parsing every CSV upfront.
    """
    active_config = config if config is not None else load_config()
    raw_dir = Path(active_config["paths"]["raw_data_dir"])
    sim_dir = Path(active_config["paths"]["simulated_data_dir"])
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    if not sim_dir.is_absolute():
        sim_dir = PROJECT_ROOT / sim_dir

    entries: list[tuple[float, dict[str, Any]]] = []
    for default_source, folder in (("hardware", raw_dir), ("simulated", sim_dir)):
        for csv_path in list_sessions(folder):
            meta_path = csv_path.with_suffix(".meta.json")
            meta: dict[str, Any] = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    logger.warning("Could not parse metadata %s: %s", meta_path, exc)

            validation = meta.get("validation") or {}
            hardware = meta.get("hardware") or {}
            is_sim = (
                bool(meta["is_simulated"])
                if meta.get("is_simulated") is not None
                else (default_source == "simulated")
            )
            data_source = str(meta.get("data_source") or default_source)
            mtime = csv_path.stat().st_mtime

            entries.append(
                (
                    mtime,
                    {
                        "csv_path": csv_path,
                        "filename": csv_path.name,
                        "session_name": str(meta.get("session_name") or csv_path.stem),
                        "data_source": data_source,
                        "is_simulated": is_sim,
                        "saved_at": str(meta.get("saved_at_iso") or ""),
                        "duration_sec": validation.get("duration_sec"),
                        "estimated_fs_hz": validation.get("estimated_fs_hz"),
                        "num_samples": validation.get("num_samples"),
                        "is_valid": validation.get("is_valid"),
                        "emg_enabled": bool(
                            hardware.get("emg_enabled")
                            or ("emg_v" in (meta.get("columns") or []))
                        ),
                        "notes": str(meta.get("notes") or ""),
                    },
                )
            )

    entries.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in entries]


def load_recording_by_path(
    csv_path: Path | str,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], ValidationReport]:
    """Load a CSV session and ensure simulated/hardware provenance metadata is clear."""
    active_config = config if config is not None else load_config()
    path = Path(csv_path)
    df, metadata, report = load_session(path, active_config)

    is_sim = infer_is_simulated(metadata, path)
    enriched_meta = copy.deepcopy(metadata)
    enriched_meta["is_simulated"] = is_sim
    if enriched_meta.get("data_source") in (None, "unknown"):
        enriched_meta["data_source"] = "simulated" if is_sim else "hardware"
    enriched_meta["csv_path"] = str(path)
    return df, enriched_meta, report


def generate_demo_simulated_session(
    config: dict[str, Any] | None = None,
    *,
    duration_sec: float = 12.0,
    tremor_freq_hz: float = 5.0,
    accel_tremor_amp_g: float = 0.16,
    gyro_tremor_amp_dps: float = 26.0,
    emg_lead_ms: float = 30.0,
    include_emg: bool = True,
    save_to_disk: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any], Path | None]:
    """Generate a clearly labeled 5 Hz simulated IMU (+ optional EMG) demo session."""
    active_config = config if config is not None else load_config()
    df = generate_synthetic_data(
        config=active_config,
        duration_sec=duration_sec,
        tremor_freq_hz=tremor_freq_hz,
        accel_tremor_amp_g=accel_tremor_amp_g,
        gyro_tremor_amp_dps=gyro_tremor_amp_dps,
        include_emg=include_emg,
        seed=seed,
    )
    if include_emg:
        df = _inject_emg_with_lead(
            df,
            freq_hz=tremor_freq_hz,
            emg_lead_ms=emg_lead_ms,
            seed=seed,
        )

    session_label = f"dashboard_demo_{tremor_freq_hz:g}hz_{'imu_emg' if include_emg else 'imu'}"
    notes = (
        f"Dashboard interactive demo: {tremor_freq_hz:g} Hz tremor, "
        f"duration={duration_sec:g}s, include_emg={include_emg}, "
        f"emg_lead_ms={emg_lead_ms if include_emg else 'N/A'}"
    )

    if save_to_disk:
        saved = save_simulated_session(
            df=df,
            config=active_config,
            session_name=session_label,
            notes=notes,
        )
        meta = copy.deepcopy(saved["metadata"])
        meta["csv_path"] = str(saved["csv_path"])
        return df, meta, saved["csv_path"]

    meta = {
        "session_name": session_label,
        "data_source": "simulated",
        "is_simulated": True,
        "notes": f"[SYNTHETIC / SIMULATED DATA - NOT CLINICAL] {notes}",
        "columns": list(df.columns),
    }
    return df, meta, None


def run_offline_pipeline(
    df: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    imu_filter_overrides: dict[str, Any] | None = None,
) -> OfflinePipelineResult:
    """Execute the full offline validation, preprocessing, feature, analysis, and fusion pipeline.

    Never mutates the caller's ``df`` or ``config`` dictionary. Temporary UI
    filter adjustments passed via ``imu_filter_overrides`` are applied only to
    a private deep copy of ``config``.

    Args:
        df: Raw sensor DataFrame (never mutated).
        metadata: Session metadata dictionary (provenance, session_name, notes).
        config: Project configuration dict; loads config/settings.yaml if omitted.
        imu_filter_overrides: Optional temporary overrides for
            ``preprocessing.imu`` keys (``bandpass_low_hz``,
            ``bandpass_high_hz``, ``filter_order``, ``detrend_before_filter``).

    Returns:
        ``OfflinePipelineResult`` containing all intermediate and final outputs.

    Raises:
        ValueError: If filter overrides violate physical/Nyquist constraints or
            required IMU/timestamp columns are missing.
    """
    base_config = config if config is not None else load_config()
    active_config = copy.deepcopy(base_config)
    work_df = df.copy()
    meta_copy = copy.deepcopy(metadata) if metadata is not None else {}

    schema = active_config["schema"]
    ts_col = schema["timestamp_column"]
    optional_emg = schema.get("optional_emg_columns", [])
    emg_col = optional_emg[0] if optional_emg else "emg_v"

    has_emg = emg_col in work_df.columns
    active_config["hardware"]["emg_enabled"] = has_emg
    is_simulated = infer_is_simulated(meta_copy)
    meta_copy["is_simulated"] = is_simulated
    meta_copy.setdefault("data_source", "simulated" if is_simulated else "hardware")

    if imu_filter_overrides:
        imu_cfg = active_config["preprocessing"]["imu"]
        for key in (
            "bandpass_low_hz",
            "bandpass_high_hz",
            "filter_order",
            "detrend_before_filter",
        ):
            if key in imu_filter_overrides and imu_filter_overrides[key] is not None:
                imu_cfg[key] = imu_filter_overrides[key]

    warnings_list: list[str] = []

    # 1) Schema & timing validation
    validation_report = validate_dataframe(work_df, active_config)
    if not validation_report.is_valid:
        raise ValueError(
            "Recording failed structural validation: " + "; ".join(validation_report.errors)
        )

    effective_fs = (
        float(validation_report.estimated_fs_hz)
        if validation_report.estimated_fs_hz > 0
        else estimate_sampling_rate_hz(work_df, timestamp_col=ts_col)
    )

    # 2) IMU preprocessing (validates filter overrides against actual Nyquist)
    processed_df = preprocess_imu_dataframe(work_df, active_config, fs_hz=effective_fs)

    # 3) Optional MyoWare EMG envelope preprocessing
    emg_quality_report: EmgQualityReport | None = None
    if has_emg:
        processed_df, emg_quality_report = preprocess_emg_dataframe(
            processed_df, active_config, fs_hz=effective_fs
        )

    # 4) Windowed feature extraction, tremor analysis, and optional sensor fusion
    imu_features_df: pd.DataFrame | None = None
    emg_features_df: pd.DataFrame | None = None
    tremor_report: SessionTremorReport | None = None
    fusion_report: FusionSessionReport | None = None
    fused_features_df: pd.DataFrame | None = None

    window_sec = float(active_config["features"]["window_sec"])
    min_window_samples = int(round(window_sec * effective_fs))

    if len(processed_df) < min_window_samples:
        warnings_list.append(
            f"Recording ({len(processed_df)} samples, {validation_report.duration_sec:.2f} s) "
            f"is shorter than one {window_sec:g} s feature window "
            f"({min_window_samples} samples at {effective_fs:.1f} Hz); "
            "windowed features, tremor analysis, and fusion were skipped."
        )
    else:
        imu_features_df = extract_imu_features(
            processed_df, active_config, fs_hz=effective_fs
        )
        if has_emg:
            emg_features_df = extract_emg_features(
                processed_df, active_config, fs_hz=effective_fs
            )

        tremor_report = analyze_tremor_session(
            imu_features_df,
            active_config,
            emg_features_df=emg_features_df,
            is_simulated=is_simulated,
        )

        if has_emg and emg_features_df is not None:
            fused_features_df, fusion_report = evaluate_fusion_session(
                imu_features_df,
                emg_features_df,
                processed_df,
                active_config,
                fs_hz=effective_fs,
                is_simulated=is_simulated,
            )

    return OfflinePipelineResult(
        metadata=meta_copy,
        is_simulated=is_simulated,
        has_emg=has_emg,
        fs_hz=effective_fs,
        validation_report=validation_report,
        processed_df=processed_df,
        emg_quality_report=emg_quality_report,
        imu_features_df=imu_features_df,
        emg_features_df=emg_features_df,
        tremor_report=tremor_report,
        fusion_report=fusion_report,
        fused_features_df=fused_features_df,
        pipeline_warnings=warnings_list,
    )


# ---------------------------------------------------------------------------
# Streamlit caching wrappers (imported lazily so backend stays UI-independent)
# ---------------------------------------------------------------------------
try:
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def load_config_cached() -> dict[str, Any]:
        """Load and cache config/settings.yaml across Streamlit reruns."""
        return load_config()

    @st.cache_data(show_spinner=False)
    def load_session_cached(csv_path_str: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load and cache a saved CSV recording + metadata by path."""
        cfg = load_config_cached()
        df, meta, _ = load_recording_by_path(csv_path_str, cfg)
        return df, meta

    @st.cache_data(show_spinner="Running signal processing & tremor analysis...")
    def run_offline_pipeline_cached(
        df: pd.DataFrame,
        metadata_json: str,
        lowcut_hz: float,
        highcut_hz: float,
        filter_order: int,
        detrend: bool,
    ) -> OfflinePipelineResult:
        """Cached wrapper around ``run_offline_pipeline`` keyed by filter parameters."""
        cfg = load_config_cached()
        metadata = json.loads(metadata_json)
        overrides = {
            "bandpass_low_hz": float(lowcut_hz),
            "bandpass_high_hz": float(highcut_hz),
            "filter_order": int(filter_order),
            "detrend_before_filter": bool(detrend),
        }
        return run_offline_pipeline(
            df=df,
            metadata=metadata,
            config=cfg,
            imu_filter_overrides=overrides,
        )

except ImportError:  # pragma: no cover - fallback when streamlit is not installed
    load_config_cached = load_config  # type: ignore[assignment]
