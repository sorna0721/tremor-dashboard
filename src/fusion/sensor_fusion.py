"""
IMU + MyoWare EMG envelope sensor fusion and cross-modal coupling module.

Synchronizes sliding-window IMU and EMG feature tables, quantifies time-domain
and spectral neuro-mechanical coupling (frequency lock, normalized signed
cross-correlation via 1st PCA axis of filtered IMU, electromechanical EMG lead
lag, and composite coupling score), and compares IMU-only vs. EMG-only vs.
Fused IMU+EMG engineering session verdicts.

IMPORTANT SCOPE NOTICE:
This module is an engineering signal-analysis prototype and does NOT diagnose
Parkinson's disease or any medical condition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from src.analysis.tremor_analyzer import (
    ENGINEERING_DISCLAIMER,
    analyze_tremor_session,
)
from src.features.imu_features import segment_windows
from src.preprocessing.imu_preprocessor import estimate_sampling_rate_hz
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

VALID_REFERENCE_MODALITIES = ("accel", "gyro")

WINDOW_METADATA_COLUMNS = (
    "window_index",
    "start_ms",
    "end_ms",
    "start_time_sec",
    "end_time_sec",
    "num_samples",
)


@dataclass
class ModalityVerdict:
    """Compact engineering summary for one sensing modality or fused pipeline."""

    modality: str
    tremor_like_detected: bool
    dominant_freq_hz: float
    persistence_ratio: float
    summary_label: str


@dataclass
class FusionSessionReport:
    """Structured comparison of IMU-only, EMG-only, and Fused IMU+EMG verdicts."""

    disclaimer: str
    is_simulated: bool | None
    reference_modality: str
    num_windows: int
    imu_only_verdict: ModalityVerdict
    emg_only_verdict: ModalityVerdict
    fused_verdict: ModalityVerdict
    fusion_classification: str
    mean_freq_mismatch_hz: float
    freq_locked_ratio: float
    mean_imu_emg_peak_corr: float
    mean_emg_lead_ms: float
    mean_coupling_score: float
    imu_analysis_summary: dict[str, Any] = field(default_factory=dict)
    window_classifications: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the fusion session report to a JSON-compatible dictionary."""
        return asdict(self)


def project_imu_principal_axis(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Project signed 3-axis filtered IMU onto its 1st principal axis (SVD/PCA).

    Preserves the oscillation sign (unlike rectified vector magnitude
    ``sqrt(x^2 + y^2 + z^2)``, which doubles frequency) and uses deterministic
    largest-component sign alignment so cross-correlation lag polarity stays
    consistent with the dominant physical axis.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    if not (x_arr.ndim == y_arr.ndim == z_arr.ndim == 1):
        raise ValueError("Expected 1D arrays for x, y, z IMU axes.")
    if not (len(x_arr) == len(y_arr) == len(z_arr)) or len(x_arr) == 0:
        raise ValueError("Expected non-empty equal-length IMU axis arrays.")

    mat = np.column_stack((x_arr, y_arr, z_arr))
    mat_centered = mat - np.mean(mat, axis=0, keepdims=True)
    if float(np.sum(mat_centered**2)) <= 1e-18:
        return np.zeros(len(x_arr), dtype=float)

    _, _, vt = np.linalg.svd(mat_centered, full_matrices=False)
    principal_vec = vt[0].copy()

    # Deterministic sign convention (align with dominant-magnitude coordinate)
    max_idx = int(np.argmax(np.abs(principal_vec)))
    if principal_vec[max_idx] < 0.0:
        principal_vec = -principal_vec

    return np.asarray(mat_centered @ principal_vec, dtype=float)


def fuse_feature_tables(
    imu_features_df: pd.DataFrame,
    emg_features_df: pd.DataFrame,
    *,
    time_tol_ms: float = 1.0,
) -> pd.DataFrame:
    """Synchronize and merge aligned IMU and EMG feature tables without duplicates.

    Verifies strict 1-to-1 window alignment across ``window_index``, ``start_ms``,
    ``end_ms`` (and ``start_time_sec`` / ``end_time_sec`` / ``num_samples``).

    Args:
        imu_features_df: Windowed DataFrame from ``extract_imu_features``.
        emg_features_df: Windowed DataFrame from ``extract_emg_features``.
        time_tol_ms: Maximum tolerated timestamp mismatch in milliseconds.

    Returns:
        Unified ``fused_features_df`` with canonical window metadata columns
        followed by all IMU and EMG feature columns.

    Raises:
        ValueError: If DataFrames are empty or any window index/timestamp bounds
            fail to align 1-to-1.
    """
    if len(imu_features_df) == 0 or len(emg_features_df) == 0:
        raise ValueError("Cannot fuse empty IMU or EMG feature tables.")

    if len(imu_features_df) != len(emg_features_df):
        raise ValueError(
            f"Window count mismatch: imu_features_df has {len(imu_features_df)} "
            f"rows, emg_features_df has {len(emg_features_df)} rows."
        )

    imu = imu_features_df.reset_index(drop=True)
    emg = emg_features_df.reset_index(drop=True)

    for label, df in (("imu_features_df", imu), ("emg_features_df", emg)):
        if "window_index" not in df.columns:
            raise ValueError(f"{label} is missing required 'window_index' column.")

    if not np.array_equal(
        imu["window_index"].to_numpy(dtype=int),
        emg["window_index"].to_numpy(dtype=int),
    ):
        raise ValueError(
            "Window alignment error: 'window_index' values do not match 1-to-1 "
            "between IMU and EMG feature tables."
        )

    if "num_samples" in imu.columns and "num_samples" in emg.columns:
        if not np.array_equal(
            imu["num_samples"].to_numpy(dtype=int),
            emg["num_samples"].to_numpy(dtype=int),
        ):
            raise ValueError(
                "Window alignment error: 'num_samples' differs between IMU and EMG tables."
            )

    # Check direct start_ms / end_ms when both tables provide them
    both_have_ms = (
        {"start_ms", "end_ms"}.issubset(imu.columns)
        and {"start_ms", "end_ms"}.issubset(emg.columns)
    )
    if both_have_ms:
        if not np.allclose(
            imu["start_ms"].to_numpy(dtype=float),
            emg["start_ms"].to_numpy(dtype=float),
            atol=time_tol_ms,
        ):
            raise ValueError(
                "Window alignment error: 'start_ms' timestamps do not match between IMU and EMG."
            )
        if not np.allclose(
            imu["end_ms"].to_numpy(dtype=float),
            emg["end_ms"].to_numpy(dtype=float),
            atol=time_tol_ms,
        ):
            raise ValueError(
                "Window alignment error: 'end_ms' timestamps do not match between IMU and EMG."
            )

    # Check start_time_sec / end_time_sec when both tables provide them
    both_have_sec = (
        {"start_time_sec", "end_time_sec"}.issubset(imu.columns)
        and {"start_time_sec", "end_time_sec"}.issubset(emg.columns)
    )
    if both_have_sec:
        tol_sec = time_tol_ms / 1000.0
        if not np.allclose(
            imu["start_time_sec"].to_numpy(dtype=float),
            emg["start_time_sec"].to_numpy(dtype=float),
            atol=tol_sec,
        ):
            raise ValueError(
                "Window alignment error: 'start_time_sec' values do not match between IMU and EMG."
            )
        if not np.allclose(
            imu["end_time_sec"].to_numpy(dtype=float),
            emg["end_time_sec"].to_numpy(dtype=float),
            atol=tol_sec,
        ):
            raise ValueError(
                "Window alignment error: 'end_time_sec' values do not match between IMU and EMG."
            )

    # Cross-check EMG start_ms/end_ms consistency against IMU start_time_sec/end_time_sec
    if (
        not both_have_ms
        and {"start_ms", "end_ms"}.issubset(emg.columns)
        and {"start_time_sec", "end_time_sec"}.issubset(imu.columns)
    ):
        emg_start_ms = emg["start_ms"].to_numpy(dtype=float)
        emg_end_ms = emg["end_ms"].to_numpy(dtype=float)
        imu_start_ms = imu["start_time_sec"].to_numpy(dtype=float) * 1000.0
        imu_end_ms = imu["end_time_sec"].to_numpy(dtype=float) * 1000.0

        emg_rel_start = emg_start_ms - emg_start_ms[0]
        imu_rel_start = imu_start_ms - imu_start_ms[0]
        if not np.allclose(emg_rel_start, imu_rel_start, atol=time_tol_ms):
            raise ValueError(
                "Window alignment error: 'start_ms' offsets in EMG table do not "
                "match 'start_time_sec' in IMU table."
            )
        if not np.allclose(
            emg_end_ms - emg_start_ms,
            imu_end_ms - imu_start_ms,
            atol=time_tol_ms,
        ):
            raise ValueError(
                "Window alignment error: 'end_ms' durations in EMG table do not "
                "match 'end_time_sec' in IMU table."
            )

    # Assemble canonical metadata without duplicate columns
    meta_data: dict[str, Any] = {
        "window_index": imu["window_index"].to_numpy(dtype=int),
    }
    if "start_ms" in emg.columns:
        meta_data["start_ms"] = emg["start_ms"].to_numpy(dtype=float)
        meta_data["end_ms"] = emg["end_ms"].to_numpy(dtype=float)
    elif "start_ms" in imu.columns:
        meta_data["start_ms"] = imu["start_ms"].to_numpy(dtype=float)
        meta_data["end_ms"] = imu["end_ms"].to_numpy(dtype=float)
    elif "start_time_sec" in imu.columns:
        meta_data["start_ms"] = np.round(
            imu["start_time_sec"].to_numpy(dtype=float) * 1000.0, 4
        )
        meta_data["end_ms"] = np.round(
            imu["end_time_sec"].to_numpy(dtype=float) * 1000.0, 4
        )

    if "start_time_sec" in imu.columns:
        meta_data["start_time_sec"] = imu["start_time_sec"].to_numpy(dtype=float)
        meta_data["end_time_sec"] = imu["end_time_sec"].to_numpy(dtype=float)
    elif "start_time_sec" in emg.columns:
        meta_data["start_time_sec"] = emg["start_time_sec"].to_numpy(dtype=float)
        meta_data["end_time_sec"] = emg["end_time_sec"].to_numpy(dtype=float)

    if "num_samples" in imu.columns:
        meta_data["num_samples"] = imu["num_samples"].to_numpy(dtype=int)
    elif "num_samples" in emg.columns:
        meta_data["num_samples"] = emg["num_samples"].to_numpy(dtype=int)

    meta_set = set(WINDOW_METADATA_COLUMNS)
    imu_feat_cols = [c for c in imu.columns if c not in meta_set]
    emg_feat_cols = [c for c in emg.columns if c not in meta_set]

    overlapping_feats = set(imu_feat_cols).intersection(emg_feat_cols)
    if overlapping_feats:
        raise ValueError(
            f"Duplicate non-metadata feature columns found: {sorted(overlapping_feats)}"
        )

    fused = pd.concat(
        [
            pd.DataFrame(meta_data),
            imu[imu_feat_cols],
            emg[emg_feat_cols],
        ],
        axis=1,
    )
    return fused


def compute_window_coupling(
    imu_signal_1d: np.ndarray,
    emg_mod_1d: np.ndarray,
    fs_hz: float,
    imu_dom_freq_hz: float,
    emg_dom_freq_hz: float,
    imu_power_ratio: float,
    emg_power_ratio: float,
    config: dict[str, Any] | None = None,
) -> dict[str, float | bool]:
    """Compute time-domain and spectral IMU-EMG coupling metrics for one window.

    Lag convention:
        Positive ``emg_lead_ms`` means **EMG bursts precede (lead) IMU motion**,
        matching physiological electromechanical delay (~20-50 ms).

    Args:
        imu_signal_1d: 1D signed filtered IMU signal (e.g., 1st PCA component).
        emg_mod_1d: 1D zero-mean band-pass EMG modulation (``emg_v_tremor_mod``).
        fs_hz: Actual sampling rate in Hz.
        imu_dom_freq_hz: Dominant IMU frequency in this window (Hz).
        emg_dom_freq_hz: Dominant EMG modulation frequency in this window (Hz).
        imu_power_ratio: IMU 3-12 Hz tremor power ratio in [0, 1].
        emg_power_ratio: EMG 3-12 Hz modulation power ratio in [0, 1].
        config: Validated configuration dictionary. Loads default if omitted.

    Returns:
        Dictionary with ``freq_mismatch_hz``, ``freq_locked``,
        ``imu_emg_peak_corr``, ``emg_lead_ms``, and
        ``neuro_mechanical_coupling_score``.
    """
    active_config = config if config is not None else load_config()
    fusion_cfg = active_config["fusion"]
    max_mismatch = float(fusion_cfg["max_freq_mismatch_hz"])
    max_lag_ms = float(fusion_cfg["max_lag_ms"])

    imu_arr = np.asarray(imu_signal_1d, dtype=float)
    emg_arr = np.asarray(emg_mod_1d, dtype=float)
    if len(imu_arr) != len(emg_arr) or len(imu_arr) < 4:
        raise ValueError("Expected equal-length 1D IMU and EMG arrays (>= 4 samples).")
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")

    # 1) Frequency lock metrics
    has_both_freqs = imu_dom_freq_hz > 0.0 and emg_dom_freq_hz > 0.0
    freq_mismatch = (
        abs(float(imu_dom_freq_hz) - float(emg_dom_freq_hz))
        if has_both_freqs
        else 999.0
    )
    freq_locked = bool(has_both_freqs and freq_mismatch <= max_mismatch)

    # 2) Normalized cross-correlation within [-max_lag_ms, +max_lag_ms]
    # correlate(imu, emg)[k] = sum_n imu[n + k] * emg[n], so positive lag k
    # means imu[t + lag] aligns with emg[t] -> EMG leads IMU by +lag!
    imu_c = imu_arr - np.mean(imu_arr)
    emg_c = emg_arr - np.mean(emg_arr)
    denom = float(np.sqrt(np.sum(imu_c**2) * np.sum(emg_c**2)))

    if denom <= 1e-12:
        peak_corr = 0.0
        emg_lead_ms = 0.0
    else:
        corr = sp_signal.correlate(imu_c, emg_c, mode="full") / denom
        lags = sp_signal.correlation_lags(len(imu_c), len(emg_c), mode="full")
        lags_ms = lags * (1000.0 / fs_hz)

        lag_mask = np.abs(lags_ms) <= max_lag_ms + 1e-9
        corr_win = corr[lag_mask]
        lags_win_ms = lags_ms[lag_mask]

        abs_corr = np.abs(corr_win)
        abs_idx = int(np.argmax(abs_corr))
        peak_corr = float(np.clip(abs_corr[abs_idx], 0.0, 1.0))

        # Prefer positive-polarity peak when nearly tied with an inverted trough
        pos_idx = int(np.argmax(corr_win))
        if corr_win[pos_idx] >= 0.95 * peak_corr and corr_win[pos_idx] > 0.0:
            chosen_idx = pos_idx
        else:
            chosen_idx = abs_idx

        emg_lead_ms = float(lags_win_ms[chosen_idx])

    # 3) Transparent composite neuro-mechanical coupling score in [0, 1]
    freq_agreement = (
        max(0.0, 1.0 - freq_mismatch / (2.0 * max_mismatch))
        if has_both_freqs
        else 0.0
    )
    spectral_co_focus = float(
        np.sqrt(
            np.clip(imu_power_ratio, 0.0, 1.0) * np.clip(emg_power_ratio, 0.0, 1.0)
        )
    )
    coupling_score = float(
        np.clip(
            0.40 * peak_corr + 0.35 * freq_agreement + 0.25 * spectral_co_focus,
            0.0,
            1.0,
        )
    )

    return {
        "freq_mismatch_hz": round(float(freq_mismatch), 4),
        "freq_locked": freq_locked,
        "imu_emg_peak_corr": round(peak_corr, 4),
        "emg_lead_ms": round(emg_lead_ms, 2),
        "neuro_mechanical_coupling_score": round(coupling_score, 4),
    }


def add_coupling_features(
    fused_features_df: pd.DataFrame,
    preprocessed_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    reference_modality: str | None = None,
    emg_col: str | None = None,
) -> pd.DataFrame:
    """Enrich a fused feature DataFrame with per-window IMU-EMG coupling metrics.

    Projects the signed filtered 3-axis IMU signals (accelerometer or gyroscope)
    onto their 1st principal axis inside each synchronized window and correlates
    against ``emg_v_tremor_mod``.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    feat_cfg = active_config["features"]
    fusion_cfg = active_config["fusion"]

    ref_mod = reference_modality or str(fusion_cfg["imu_reference_modality"])
    if ref_mod not in VALID_REFERENCE_MODALITIES:
        raise ValueError(
            f"reference_modality must be one of {VALID_REFERENCE_MODALITIES}, got {ref_mod!r}"
        )

    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    if ref_mod == "accel":
        imu_filt_cols = [f"{col}_filt" for col in imu_cols[:3]]
        imu_freq_col = "accel_dom_freq_hz"
        imu_ratio_col = "accel_tremor_power_ratio"
    else:
        imu_filt_cols = [f"{col}_filt" for col in imu_cols[3:6]]
        imu_freq_col = "gyro_dom_freq_hz"
        imu_ratio_col = "gyro_tremor_power_ratio"

    optional_emg = schema.get("optional_emg_columns", [])
    base_emg_col = emg_col or (optional_emg[0] if optional_emg else "emg_v")
    emg_mod_col = f"{base_emg_col}_tremor_mod"

    missing_signal_cols = [
        c for c in (*imu_filt_cols, emg_mod_col) if c not in preprocessed_df.columns
    ]
    if missing_signal_cols:
        raise ValueError(
            f"Missing preprocessed signal columns required for coupling: {missing_signal_cols}"
        )

    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else estimate_sampling_rate_hz(preprocessed_df, timestamp_col=ts_col)
    )

    windows = segment_windows(
        preprocessed_df,
        fs_hz=effective_fs,
        window_sec=float(feat_cfg["window_sec"]),
        overlap_ratio=float(feat_cfg["overlap_ratio"]),
    )
    if len(windows) != len(fused_features_df):
        raise ValueError(
            f"Preprocessed DataFrame produced {len(windows)} windows, but "
            f"fused_features_df has {len(fused_features_df)} rows."
        )

    coupling_rows: list[dict[str, float | bool]] = []
    fused_reset = fused_features_df.reset_index(drop=True)

    for idx, (_, _, win_df) in enumerate(windows):
        imu_1d = project_imu_principal_axis(
            win_df[imu_filt_cols[0]].to_numpy(dtype=float),
            win_df[imu_filt_cols[1]].to_numpy(dtype=float),
            win_df[imu_filt_cols[2]].to_numpy(dtype=float),
        )
        emg_mod = win_df[emg_mod_col].to_numpy(dtype=float)

        feat_row = fused_reset.iloc[idx]
        coupling_rows.append(
            compute_window_coupling(
                imu_signal_1d=imu_1d,
                emg_mod_1d=emg_mod,
                fs_hz=effective_fs,
                imu_dom_freq_hz=float(feat_row[imu_freq_col]),
                emg_dom_freq_hz=float(feat_row["emg_mod_dom_freq_hz"]),
                imu_power_ratio=float(feat_row[imu_ratio_col]),
                emg_power_ratio=float(feat_row["emg_mod_tremor_power_ratio"]),
                config=active_config,
            )
        )

    result = fused_reset.copy()
    coupling_df = pd.DataFrame(coupling_rows)
    for col in coupling_df.columns:
        result[col] = coupling_df[col]

    result.attrs["fusion"] = {
        "reference_modality": ref_mod,
        "fs_hz": round(effective_fs, 4),
        "num_windows": len(result),
    }
    return result


def _classify_fusion_state(
    imu_detected: bool,
    emg_rhythmic: bool,
    emg_tonic: bool,
    is_coupled: bool,
) -> tuple[str, bool, str]:
    """Map IMU, EMG, and coupling gates to one of the 6 engineering fusion states."""
    if imu_detected and emg_rhythmic and is_coupled:
        return (
            "confirmed_neuro_mechanical_tremor",
            True,
            "Confirmed neuro-mechanical tremor (frequency-locked IMU + rhythmic EMG)",
        )
    if imu_detected and emg_rhythmic and not is_coupled:
        return (
            "uncoupled_imu_and_emg_activity",
            False,
            "Uncoupled IMU and EMG rhythms (frequency mismatch / low cross-correlation)",
        )
    if imu_detected and not emg_rhythmic:
        return (
            "mechanical_motion_without_emg_bursts",
            False,
            "Mechanical oscillation without rhythmic EMG bursts (possible external vibration)",
        )
    if not imu_detected and emg_rhythmic:
        return (
            "emg_bursts_without_imu_motion",
            False,
            "Rhythmic EMG bursts without IMU motion (restrained limb / sub-threshold tremor)",
        )
    if emg_tonic:
        return (
            "voluntary_tonic_contraction_no_tremor",
            False,
            "Sustained tonic muscle contraction without rhythmic tremor",
        )
    return (
        "no_tremor_baseline",
        False,
        "Resting baseline (no rhythmic IMU or EMG tremor detected)",
    )


def evaluate_fusion_session(
    imu_features_df: pd.DataFrame,
    emg_features_df: pd.DataFrame,
    preprocessed_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    reference_modality: str | None = None,
    is_simulated: bool | None = None,
) -> tuple[pd.DataFrame, FusionSessionReport]:
    """Run full IMU+EMG feature fusion, coupling, and 3-way modality comparison.

    Compares IMU-only vs. EMG-only vs. Combined Fused verdicts side by side.

    Args:
        imu_features_df: Windowed IMU features from ``extract_imu_features``.
        emg_features_df: Windowed EMG features from ``extract_emg_features``.
        preprocessed_df: Preprocessed DataFrame containing filtered IMU axes and
            ``emg_v_tremor_mod``.
        config: Validated configuration dictionary. Loads default if omitted.
        fs_hz: Optional sampling rate override.
        reference_modality: ``"accel"`` or ``"gyro"`` (defaults to config).
        is_simulated: Optional provenance flag.

    Returns:
        Tuple of ``(fused_coupled_df, FusionSessionReport)``.
    """
    active_config = config if config is not None else load_config()
    fusion_cfg = active_config["fusion"]
    det_cfg = active_config["analysis"]["detection"]

    ref_mod = reference_modality or str(fusion_cfg["imu_reference_modality"])
    min_corr = float(fusion_cfg["min_cross_corr"])
    min_score = float(fusion_cfg["min_coupling_score"])
    min_persist = float(det_cfg["min_session_persistence_ratio"])

    # 1) Synchronize tables & compute window-level coupling
    fused_df = fuse_feature_tables(imu_features_df, emg_features_df)
    fused_coupled_df = add_coupling_features(
        fused_df,
        preprocessed_df,
        config=active_config,
        fs_hz=fs_hz,
        reference_modality=ref_mod,
    )

    # 2) Run Phase 7 tremor analysis to get IMU and per-window EMG pattern verdicts
    analysis_report = analyze_tremor_session(
        imu_features_df,
        active_config,
        emg_features_df=emg_features_df,
        is_simulated=is_simulated,
    )

    num_windows = len(fused_coupled_df)
    window_classes: list[str] = []
    emg_rhythmic_count = 0
    emg_tonic_count = 0
    emg_rhythmic_freqs: list[float] = []

    for idx, win_assess in enumerate(analysis_report.windows):
        c_row = fused_coupled_df.iloc[idx]
        w_imu = win_assess.tremor_detected
        w_emg_rhythmic = win_assess.emg_pattern == "rhythmic_tremor_bursts"
        w_emg_tonic = win_assess.emg_pattern == "sustained_tonic_contraction"
        w_coupled = (
            bool(c_row["freq_locked"])
            and float(c_row["imu_emg_peak_corr"]) >= min_corr
            and float(c_row["neuro_mechanical_coupling_score"]) >= min_score
        )
        if w_emg_rhythmic:
            emg_rhythmic_count += 1
            if win_assess.emg_mod_dom_freq_hz is not None:
                emg_rhythmic_freqs.append(win_assess.emg_mod_dom_freq_hz)
        if w_emg_tonic:
            emg_tonic_count += 1

        w_state, _, _ = _classify_fusion_state(
            w_imu, w_emg_rhythmic, w_emg_tonic, w_coupled
        )
        window_classes.append(w_state)

    fused_coupled_df["window_fusion_state"] = window_classes

    # 3) Modality verdicts
    imu_detected = analysis_report.tremor_detected
    imu_verdict = ModalityVerdict(
        modality="imu_only",
        tremor_like_detected=imu_detected,
        dominant_freq_hz=round(analysis_report.representative_freq_hz, 3),
        persistence_ratio=round(analysis_report.tremor_persistence_ratio, 4),
        summary_label=(
            f"{analysis_report.frequency_band_category} | "
            f"{analysis_report.engineering_intensity_tier}"
        ),
    )

    emg_rhythmic_ratio = emg_rhythmic_count / num_windows
    emg_tonic_ratio = emg_tonic_count / num_windows
    emg_rhythmic_detected = emg_rhythmic_count > 0 and emg_rhythmic_ratio >= min_persist
    emg_tonic_detected = (not emg_rhythmic_detected) and (
        emg_tonic_ratio >= min_persist
        or analysis_report.emg_dominant_pattern == "sustained_tonic_contraction"
    )
    emg_dom_freq = float(np.mean(emg_rhythmic_freqs)) if emg_rhythmic_freqs else 0.0

    if emg_rhythmic_detected:
        emg_label = f"rhythmic_tremor_bursts ({emg_dom_freq:.2f} Hz)"
    elif emg_tonic_detected:
        emg_label = "sustained_tonic_contraction"
    else:
        emg_label = "resting_baseline"

    emg_verdict = ModalityVerdict(
        modality="emg_only",
        tremor_like_detected=emg_rhythmic_detected,
        dominant_freq_hz=round(emg_dom_freq, 3),
        persistence_ratio=round(emg_rhythmic_ratio, 4),
        summary_label=emg_label,
    )

    # 4) Session coupling aggregation & fused classification
    mean_mismatch = float(fused_coupled_df["freq_mismatch_hz"].mean())
    freq_locked_ratio = float(fused_coupled_df["freq_locked"].mean())
    mean_peak_corr = float(fused_coupled_df["imu_emg_peak_corr"].mean())
    mean_lead_ms = float(fused_coupled_df["emg_lead_ms"].mean())
    mean_coupling = float(fused_coupled_df["neuro_mechanical_coupling_score"].mean())

    session_coupled = (
        freq_locked_ratio >= min_persist
        and mean_peak_corr >= min_corr
        and mean_coupling >= min_score
    )
    fusion_state, fused_detected, fused_summary = _classify_fusion_state(
        imu_detected=imu_detected,
        emg_rhythmic=emg_rhythmic_detected,
        emg_tonic=emg_tonic_detected,
        is_coupled=session_coupled,
    )
    confirmed_ratio = (
        sum(1 for s in window_classes if s == "confirmed_neuro_mechanical_tremor")
        / num_windows
    )
    fused_freq = (
        round(0.5 * (imu_verdict.dominant_freq_hz + emg_verdict.dominant_freq_hz), 3)
        if fused_detected
        else 0.0
    )

    fused_verdict = ModalityVerdict(
        modality="fused_imu_emg",
        tremor_like_detected=fused_detected,
        dominant_freq_hz=fused_freq,
        persistence_ratio=round(confirmed_ratio, 4),
        summary_label=fused_summary,
    )

    report = FusionSessionReport(
        disclaimer=ENGINEERING_DISCLAIMER,
        is_simulated=is_simulated,
        reference_modality=ref_mod,
        num_windows=num_windows,
        imu_only_verdict=imu_verdict,
        emg_only_verdict=emg_verdict,
        fused_verdict=fused_verdict,
        fusion_classification=fusion_state,
        mean_freq_mismatch_hz=round(mean_mismatch, 4),
        freq_locked_ratio=round(freq_locked_ratio, 4),
        mean_imu_emg_peak_corr=round(mean_peak_corr, 4),
        mean_emg_lead_ms=round(mean_lead_ms, 2),
        mean_coupling_score=round(mean_coupling, 4),
        imu_analysis_summary={
            "frequency_band_category": analysis_report.frequency_band_category,
            "engineering_intensity_score": analysis_report.engineering_intensity_score,
            "engineering_intensity_tier": analysis_report.engineering_intensity_tier,
            "temporal_trend": analysis_report.temporal_trend.trend_label,
        },
        window_classifications=window_classes,
    )

    logger.info(
        "Fusion evaluation: state=%s | IMU=%s | EMG=%s | Fused=%s | "
        "corr=%.3f, lead=%.1f ms, coupling=%.3f",
        report.fusion_classification,
        imu_verdict.tremor_like_detected,
        emg_verdict.tremor_like_detected,
        fused_verdict.tremor_like_detected,
        report.mean_imu_emg_peak_corr,
        report.mean_emg_lead_ms,
        report.mean_coupling_score,
    )
    return fused_coupled_df, report


def save_fusion_report(
    payload: FusionSessionReport | dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Save a FusionSessionReport or multi-scenario comparison dict to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.to_dict() if isinstance(payload, FusionSessionReport) else payload
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    logger.info("Saved sensor fusion report JSON to %s", path)
    return path


def _inject_emg_with_lead(
    df: pd.DataFrame,
    freq_hz: float,
    emg_lead_ms: float = 30.0,
    baseline_v: float = 0.25,
    burst_amp_v: float = 0.50,
    noise_std_v: float = 0.025,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a simulated MyoWare envelope whose bursts lead IMU by +emg_lead_ms."""
    out = df.copy()
    t_sec = out["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    rng = np.random.default_rng(seed)
    lead_sec = emg_lead_ms / 1000.0
    bursts = (
        burst_amp_v * 0.5 * (1.0 + np.sin(2.0 * np.pi * freq_hz * (t_sec + lead_sec)))
        if freq_hz > 0.0
        else 0.0
    )
    out["emg_v"] = np.clip(
        baseline_v + bursts + rng.normal(0.0, noise_std_v, len(out)),
        0.0,
        3.3,
    )
    return out


if __name__ == "__main__":
    from src.features.emg_features import extract_emg_features
    from src.features.imu_features import extract_imu_features
    from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
    from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
    from src.utils.simulator import generate_synthetic_data

    cfg = load_config()

    def _run_scenario(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, FusionSessionReport]:
        proc = preprocess_imu_dataframe(raw_df, cfg)
        proc, _ = preprocess_emg_dataframe(proc, cfg)
        imu_f = extract_imu_features(proc, cfg)
        emg_f = extract_emg_features(proc, cfg)
        return evaluate_fusion_session(imu_f, emg_f, proc, cfg, is_simulated=True)

    # Scenario 1: 5.0 Hz neuro-mechanical tremor with +30 ms physiological EMG lead
    raw_1 = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=5.0,
        accel_tremor_amp_g=0.16,
        gyro_tremor_amp_dps=26.0,
        include_emg=True,
        seed=42,
    )
    raw_1 = _inject_emg_with_lead(raw_1, freq_hz=5.0, emg_lead_ms=30.0, seed=42)
    fused_1, report_1 = _run_scenario(raw_1)

    # Scenario 2: 5.0 Hz passive external vibration with resting EMG
    raw_2 = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=5.0,
        accel_tremor_amp_g=0.16,
        gyro_tremor_amp_dps=26.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.025,
        seed=43,
    )
    _, report_2 = _run_scenario(raw_2)

    # Scenario 3: Sustained isometric fist (1.5 s rest calibration + 10.5 s hold, no IMU tremor)
    raw_3 = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.02,
        seed=44,
    )
    t_3 = raw_3["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    raw_3["emg_v"] = np.clip(
        raw_3["emg_v"].to_numpy(dtype=float) + np.where(t_3 >= 1.5, 1.0, 0.0),
        0.0,
        3.3,
    )
    _, report_3 = _run_scenario(raw_3)

    # Scenario 4: Restrained limb (5.0 Hz EMG bursts with sub-threshold IMU motion)
    raw_4 = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        include_emg=True,
        seed=45,
    )
    raw_4 = _inject_emg_with_lead(raw_4, freq_hz=5.0, emg_lead_ms=30.0, seed=45)
    _, report_4 = _run_scenario(raw_4)

    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_data_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_csv = processed_dir / "SIM_fused_features_demo.csv"
    fused_1.to_csv(out_csv, index=False)

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    comparison_payload = {
        "disclaimer": ENGINEERING_DISCLAIMER,
        "is_simulated": True,
        "scenarios": {
            "1_5hz_tremor_30ms_emg_lead": report_1.to_dict(),
            "2_5hz_passive_vibration_resting_emg": report_2.to_dict(),
            "3_sustained_isometric_fist_no_tremor": report_3.to_dict(),
            "4_restrained_limb_5hz_emg_weak_imu": report_4.to_dict(),
        },
    }
    out_json = save_fusion_report(
        comparison_payload, reports_dir / "SIM_fusion_comparison_demo.json"
    )

    print("\n--- IMU + EMG Sensor Fusion Benchmark (SIMULATED DATA) ---")
    print(f"Disclaimer: {ENGINEERING_DISCLAIMER}\n")

    rows = [
        ("1: 5 Hz Tremor (+30 ms EMG lead)", report_1),
        ("2: 5 Hz Passive Vibration", report_2),
        ("3: Sustained Isometric Fist", report_3),
        ("4: Restrained Limb (5 Hz EMG)", report_4),
    ]
    print(
        f"  {'Scenario':<33} {'IMU-Only':<9} {'EMG-Only':<9} {'Fused':<7} "
        f"{'Corr':<6} {'Lead(ms)':<9} {'Coupl':<6} {'Fusion Classification'}"
    )
    print("  " + "-" * 130)
    for name, rep in rows:
        print(
            f"  {name:<33} "
            f"{str(rep.imu_only_verdict.tremor_like_detected):<9} "
            f"{str(rep.emg_only_verdict.tremor_like_detected):<9} "
            f"{str(rep.fused_verdict.tremor_like_detected):<7} "
            f"{rep.mean_imu_emg_peak_corr:>5.2f} "
            f"{rep.mean_emg_lead_ms:>+8.1f} "
            f"{rep.mean_coupling_score:>5.2f}  "
            f"{rep.fusion_classification}"
        )

    print(f"\nSaved Scenario 1 Fused Features CSV: {out_csv}")
    print(f"Saved 4-Scenario Fusion Report JSON: {out_json}")
