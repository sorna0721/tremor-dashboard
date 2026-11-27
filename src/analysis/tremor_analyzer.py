"""
Engineering tremor detection, characterization, frequency-band categorization,
and temporal trend analysis module.

IMPORTANT SCOPE NOTICE:
This module is an engineering signal-analysis prototype. It does NOT diagnose
Parkinson's disease or any medical condition, and its intensity tiers are
relative engineering RMS scales rather than clinical UPDRS/TETRAS ratings.

Supports both IMU-only sessions (``emg_features_df=None``) and combined
IMU + MyoWare EMG envelope sessions, classifying per-window muscle patterns
into ``rhythmic_tremor_bursts``, ``sustained_tonic_contraction``, or
``resting_baseline``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

ENGINEERING_DISCLAIMER = (
    "ENGINEERING PROTOTYPE ONLY — NOT A MEDICAL OR DIAGNOSTIC DEVICE. "
    "All detection flags, frequency-band categories, and intensity tiers are "
    "engineering signal-processing metrics and do NOT diagnose Parkinson's "
    "disease or any neurological condition."
)

INTENSITY_SCALE_NOTE = (
    "Relative engineering intensity score derived from normalized 3D "
    "accelerometer and gyroscope RMS (not a clinical UPDRS/TETRAS scale)."
)

REQUIRED_IMU_FEATURE_COLUMNS = (
    "window_index",
    "start_time_sec",
    "end_time_sec",
    "accel_rms_g",
    "gyro_rms_dps",
    "accel_dom_freq_hz",
    "gyro_dom_freq_hz",
    "accel_tremor_power_ratio",
    "gyro_tremor_power_ratio",
    "accel_spectral_entropy",
    "gyro_spectral_entropy",
)

REQUIRED_EMG_FEATURE_COLUMNS = (
    "emg_mav_v",
    "emg_var_v2",
    "emg_mod_dom_freq_hz",
    "emg_mod_tremor_power_ratio",
    "emg_mod_spectral_entropy",
)


@dataclass
class WindowTremorAssessment:
    """Per-window tremor detection, characterization, band, and intensity result."""

    window_index: int
    start_time_sec: float
    end_time_sec: float
    # 1) Detection
    tremor_detected: bool
    accel_tremor_detected: bool
    gyro_tremor_detected: bool
    # 2) Characterization
    accel_dom_freq_hz: float
    gyro_dom_freq_hz: float
    representative_freq_hz: float
    accel_rms_g: float
    gyro_rms_dps: float
    accel_tremor_power_ratio: float
    gyro_tremor_power_ratio: float
    accel_spectral_entropy: float
    gyro_spectral_entropy: float
    emg_pattern: str | None = None
    emg_mav_v: float | None = None
    emg_var_v2: float | None = None
    emg_mod_dom_freq_hz: float | None = None
    emg_mod_tremor_power_ratio: float | None = None
    # 3) Engineering frequency-band categorization
    frequency_band_category: str = "No Rhythmic Tremor Detected"
    # 4) Engineering intensity estimation
    intensity_score: float = 0.0
    intensity_tier: str = "None"


@dataclass
class TemporalTrendMetrics:
    """Temporal evolution of tremor amplitude across session windows."""

    accel_rms_slope_g_per_sec: float
    gyro_rms_slope_dps_per_sec: float
    accel_rms_cv: float
    gyro_rms_cv: float
    trend_label: str


@dataclass
class SessionTremorReport:
    """Structured session-level engineering tremor analysis report."""

    disclaimer: str
    analysis_mode: str
    is_simulated: bool | None
    num_windows: int
    detected_windows: int
    # 1) Detection
    tremor_detected: bool
    tremor_persistence_ratio: float
    # 2) Characterization
    dominant_accel_freq_hz: float
    dominant_gyro_freq_hz: float
    representative_freq_hz: float
    accel_freq_stability_std_hz: float
    gyro_freq_stability_std_hz: float
    mean_accel_rms_g: float
    mean_gyro_rms_dps: float
    mean_accel_tremor_power_ratio: float
    mean_gyro_tremor_power_ratio: float
    mean_accel_spectral_entropy: float
    mean_gyro_spectral_entropy: float
    temporal_trend: TemporalTrendMetrics
    emg_dominant_pattern: str | None
    emg_pattern_counts: dict[str, int]
    # 3) Engineering frequency-band categorization
    frequency_band_category: str
    # 4) Engineering intensity estimation
    engineering_intensity_score: float
    engineering_intensity_tier: str
    intensity_scale_note: str
    # Window breakdown
    windows: list[WindowTremorAssessment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a plain JSON-compatible dictionary."""
        return asdict(self)


def categorize_frequency_band(
    freq_hz: float,
    tremor_detected: bool,
    config: dict[str, Any],
    *,
    secondary_freq_hz: float | None = None,
) -> str:
    """Map a detected tremor frequency into an engineering frequency sub-band.

    Returns:
        One of:
        - ``"No Rhythmic Tremor Detected"``
        - ``"3-6 Hz (Low-Frequency Band)"``
        - ``"6-12 Hz (High-Frequency Band)"``
        - ``"Out-of-Band / Mixed"``
    """
    if not tremor_detected:
        return "No Rhythmic Tremor Detected"

    bands = config["analysis"]["frequency_bands"]
    low_lo, low_hi = float(bands["low_freq_band_hz"][0]), float(bands["low_freq_band_hz"][1])
    high_lo, high_hi = float(bands["high_freq_band_hz"][0]), float(bands["high_freq_band_hz"][1])

    def _band_for(f: float) -> str:
        if low_lo <= f <= low_hi:
            return f"{low_lo:g}-{low_hi:g} Hz (Low-Frequency Band)"
        if high_lo < f <= high_hi:
            return f"{high_lo:g}-{high_hi:g} Hz (High-Frequency Band)"
        return "Out-of-Band / Mixed"

    primary_cat = _band_for(freq_hz)
    if secondary_freq_hz is not None and abs(freq_hz - secondary_freq_hz) > 1.5:
        secondary_cat = _band_for(secondary_freq_hz)
        if primary_cat != secondary_cat:
            return "Out-of-Band / Mixed"

    return primary_cat


def compute_engineering_intensity(
    accel_rms_g: float,
    gyro_rms_dps: float,
    tremor_detected: bool,
    config: dict[str, Any],
) -> tuple[float, str]:
    """Compute a continuous engineering RMS intensity score and relative tier.

    The continuous score is strictly monotonic with respect to both
    ``accel_rms_g`` and ``gyro_rms_dps``:
        ``score = 0.5 * (accel_rms_g / accel_ref + gyro_rms_dps / gyro_ref)``

    When ``tremor_detected`` is False, the tier is always ``"None"`` (while the
    raw score is still returned for transparency).
    """
    inten = config["analysis"]["intensity"]
    acc_ref = float(inten["accel_reference_g"])
    gyro_ref = float(inten["gyro_reference_dps"])
    mod_t = float(inten["moderate_threshold"])
    high_t = float(inten["high_threshold"])

    score = 0.5 * (max(0.0, accel_rms_g) / acc_ref + max(0.0, gyro_rms_dps) / gyro_ref)

    if not tremor_detected:
        tier = "None"
    elif score >= high_t:
        tier = "High"
    elif score >= mod_t:
        tier = "Moderate"
    else:
        tier = "Mild"

    return round(float(score), 4), tier


def classify_emg_window_pattern(
    emg_mav_v: float,
    emg_var_v2: float,
    emg_mod_dom_freq_hz: float,
    emg_mod_tremor_power_ratio: float,
    emg_mod_spectral_entropy: float,
    config: dict[str, Any],
) -> str:
    """Classify one window's MyoWare EMG envelope pattern.

    Distinguishes rhythmic 3-12 Hz tremor bursting from a steady sustained
    isometric contraction (high MAV, near-zero variance/AC modulation) and
    quiet resting baseline.
    """
    det = config["analysis"]["detection"]
    feat_cfg = config["features"]

    min_mav = float(det["min_emg_mav_v"])
    min_var = float(det["min_emg_var_v2"])
    min_mod_ratio = float(det["min_emg_mod_power_ratio"])
    max_ent = float(det["max_spectral_entropy"])
    tr_low = float(feat_cfg["tremor_band_low_hz"])
    tr_high = float(feat_cfg["tremor_band_high_hz"])

    if emg_mav_v < min_mav:
        return "resting_baseline"

    is_rhythmic_burst = (
        emg_var_v2 >= min_var
        and tr_low <= emg_mod_dom_freq_hz <= tr_high
        and emg_mod_tremor_power_ratio >= min_mod_ratio
        and emg_mod_spectral_entropy <= max_ent
    )
    if is_rhythmic_burst:
        return "rhythmic_tremor_bursts"

    return "sustained_tonic_contraction"


def compute_temporal_trend(
    imu_features_df: pd.DataFrame,
    session_tremor_detected: bool,
) -> TemporalTrendMetrics:
    """Quantify temporal drift (linear slope) and variability (CV) across windows."""
    n = len(imu_features_df)
    accel_rms = imu_features_df["accel_rms_g"].to_numpy(dtype=float)
    gyro_rms = imu_features_df["gyro_rms_dps"].to_numpy(dtype=float)

    acc_mean = float(np.mean(accel_rms))
    gyro_mean = float(np.mean(gyro_rms))
    acc_cv = float(np.std(accel_rms, ddof=0) / acc_mean) if acc_mean > 1e-12 else 0.0
    gyro_cv = float(np.std(gyro_rms, ddof=0) / gyro_mean) if gyro_mean > 1e-12 else 0.0

    if n < 2:
        return TemporalTrendMetrics(
            accel_rms_slope_g_per_sec=0.0,
            gyro_rms_slope_dps_per_sec=0.0,
            accel_rms_cv=round(acc_cv, 4),
            gyro_rms_cv=round(gyro_cv, 4),
            trend_label="insufficient_windows",
        )

    mid_times = 0.5 * (
        imu_features_df["start_time_sec"].to_numpy(dtype=float)
        + imu_features_df["end_time_sec"].to_numpy(dtype=float)
    )
    time_span = float(mid_times[-1] - mid_times[0])
    if time_span <= 1e-9:
        acc_slope = 0.0
        gyro_slope = 0.0
    else:
        acc_slope = float(np.polyfit(mid_times, accel_rms, 1)[0])
        gyro_slope = float(np.polyfit(mid_times, gyro_rms, 1)[0])

    if not session_tremor_detected:
        trend_label = "no_tremor_baseline"
    else:
        rel_change = (acc_slope * time_span / acc_mean) if acc_mean > 1e-12 else 0.0
        if rel_change >= 0.25:
            trend_label = "increasing"
        elif rel_change <= -0.25:
            trend_label = "decreasing"
        elif acc_cv >= 0.25:
            trend_label = "waxing_and_waning"
        else:
            trend_label = "stable"

    return TemporalTrendMetrics(
        accel_rms_slope_g_per_sec=round(acc_slope, 6),
        gyro_rms_slope_dps_per_sec=round(gyro_slope, 4),
        accel_rms_cv=round(acc_cv, 4),
        gyro_rms_cv=round(gyro_cv, 4),
        trend_label=trend_label,
    )


def analyze_window(
    imu_row: pd.Series,
    config: dict[str, Any],
    emg_row: pd.Series | None = None,
) -> WindowTremorAssessment:
    """Perform detection, characterization, band labeling, and intensity scoring for one window."""
    det = config["analysis"]["detection"]
    feat_cfg = config["features"]

    min_acc = float(det["min_accel_rms_g"])
    min_gyro = float(det["min_gyro_rms_dps"])
    min_ratio = float(det["min_tremor_power_ratio"])
    max_ent = float(det["max_spectral_entropy"])
    tr_low = float(feat_cfg["tremor_band_low_hz"])
    tr_high = float(feat_cfg["tremor_band_high_hz"])

    acc_rms = float(imu_row["accel_rms_g"])
    gyro_rms = float(imu_row["gyro_rms_dps"])
    acc_freq = float(imu_row["accel_dom_freq_hz"])
    gyro_freq = float(imu_row["gyro_dom_freq_hz"])
    acc_ratio = float(imu_row["accel_tremor_power_ratio"])
    gyro_ratio = float(imu_row["gyro_tremor_power_ratio"])
    acc_ent = float(imu_row["accel_spectral_entropy"])
    gyro_ent = float(imu_row["gyro_spectral_entropy"])

    # 1) Tremor Detection (requires BOTH amplitude above floor AND rhythmic spectral focus)
    accel_detected = (
        acc_rms >= min_acc
        and tr_low <= acc_freq <= tr_high
        and acc_ratio >= min_ratio
        and acc_ent <= max_ent
    )
    gyro_detected = (
        gyro_rms >= min_gyro
        and tr_low <= gyro_freq <= tr_high
        and gyro_ratio >= min_ratio
        and gyro_ent <= max_ent
    )
    tremor_detected = accel_detected or gyro_detected

    # 2) Representative frequency and optional EMG pattern characterization
    if accel_detected and gyro_detected:
        rep_freq = 0.5 * (acc_freq + gyro_freq)
        sec_freq: float | None = gyro_freq
    elif accel_detected:
        rep_freq = acc_freq
        sec_freq = None
    elif gyro_detected:
        rep_freq = gyro_freq
        sec_freq = None
    else:
        rep_freq = 0.0
        sec_freq = None

    emg_pattern: str | None = None
    emg_mav: float | None = None
    emg_var: float | None = None
    emg_mod_freq: float | None = None
    emg_mod_ratio: float | None = None

    if emg_row is not None:
        emg_mav = float(emg_row["emg_mav_v"])
        emg_var = float(emg_row["emg_var_v2"])
        emg_mod_freq = float(emg_row["emg_mod_dom_freq_hz"])
        emg_mod_ratio = float(emg_row["emg_mod_tremor_power_ratio"])
        emg_mod_ent = float(emg_row["emg_mod_spectral_entropy"])
        emg_pattern = classify_emg_window_pattern(
            emg_mav_v=emg_mav,
            emg_var_v2=emg_var,
            emg_mod_dom_freq_hz=emg_mod_freq,
            emg_mod_tremor_power_ratio=emg_mod_ratio,
            emg_mod_spectral_entropy=emg_mod_ent,
            config=config,
        )

    # 3) Engineering frequency-band categorization
    band_cat = categorize_frequency_band(
        freq_hz=acc_freq if (accel_detected and gyro_detected) else rep_freq,
        tremor_detected=tremor_detected,
        config=config,
        secondary_freq_hz=sec_freq,
    )

    # 4) Engineering intensity estimation
    score, tier = compute_engineering_intensity(
        accel_rms_g=acc_rms,
        gyro_rms_dps=gyro_rms,
        tremor_detected=tremor_detected,
        config=config,
    )

    return WindowTremorAssessment(
        window_index=int(imu_row["window_index"]),
        start_time_sec=float(imu_row["start_time_sec"]),
        end_time_sec=float(imu_row["end_time_sec"]),
        tremor_detected=tremor_detected,
        accel_tremor_detected=accel_detected,
        gyro_tremor_detected=gyro_detected,
        accel_dom_freq_hz=round(acc_freq, 3),
        gyro_dom_freq_hz=round(gyro_freq, 3),
        representative_freq_hz=round(rep_freq, 3),
        accel_rms_g=round(acc_rms, 5),
        gyro_rms_dps=round(gyro_rms, 3),
        accel_tremor_power_ratio=round(acc_ratio, 4),
        gyro_tremor_power_ratio=round(gyro_ratio, 4),
        accel_spectral_entropy=round(acc_ent, 4),
        gyro_spectral_entropy=round(gyro_ent, 4),
        emg_pattern=emg_pattern,
        emg_mav_v=round(emg_mav, 5) if emg_mav is not None else None,
        emg_var_v2=round(emg_var, 6) if emg_var is not None else None,
        emg_mod_dom_freq_hz=round(emg_mod_freq, 3) if emg_mod_freq is not None else None,
        emg_mod_tremor_power_ratio=round(emg_mod_ratio, 4) if emg_mod_ratio is not None else None,
        frequency_band_category=band_cat,
        intensity_score=score,
        intensity_tier=tier,
    )


def analyze_tremor_session(
    imu_features_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    emg_features_df: pd.DataFrame | None = None,
    is_simulated: bool | None = None,
) -> SessionTremorReport:
    """Analyze a full session of windowed IMU (and optional EMG) features.

    Works cleanly in IMU-only mode (``emg_features_df=None``) and adds
    per-window and session-level EMG burst-pattern characterization when
    aligned ``emg_features_df`` is supplied.

    Args:
        imu_features_df: Non-empty DataFrame produced by ``extract_imu_features``.
        config: Validated configuration dictionary. Loads default if omitted.
        emg_features_df: Optional aligned DataFrame from ``extract_emg_features``.
        is_simulated: Optional provenance flag recorded in the report.

    Returns:
        Structured ``SessionTremorReport`` containing explicit engineering
        disclaimer, detection results, characterization, band category,
        engineering intensity tier, temporal trends, and window breakdown.

    Raises:
        ValueError: If DataFrames are empty, missing required columns, or have
            mismatched window counts.
    """
    active_config = config if config is not None else load_config()

    if len(imu_features_df) == 0:
        raise ValueError("Cannot analyze an empty imu_features_df.")

    missing_imu = [
        col for col in REQUIRED_IMU_FEATURE_COLUMNS if col not in imu_features_df.columns
    ]
    if missing_imu:
        raise ValueError(
            f"Missing required IMU feature columns for tremor analysis: {missing_imu}"
        )

    use_emg = emg_features_df is not None
    if use_emg:
        if len(emg_features_df) != len(imu_features_df):
            raise ValueError(
                f"Window count mismatch: imu_features_df has {len(imu_features_df)} "
                f"windows, but emg_features_df has {len(emg_features_df)} windows."
            )
        missing_emg = [
            col for col in REQUIRED_EMG_FEATURE_COLUMNS if col not in emg_features_df.columns
        ]
        if missing_emg:
            raise ValueError(
                f"Missing required EMG feature columns for tremor analysis: {missing_emg}"
            )

    imu_reset = imu_features_df.reset_index(drop=True)
    emg_reset = emg_features_df.reset_index(drop=True) if emg_features_df is not None else None

    assessments: list[WindowTremorAssessment] = []
    for idx in range(len(imu_reset)):
        emg_row = emg_reset.iloc[idx] if emg_reset is not None else None
        assessments.append(analyze_window(imu_reset.iloc[idx], active_config, emg_row=emg_row))

    num_windows = len(assessments)
    detected_list = [w for w in assessments if w.tremor_detected]
    detected_count = len(detected_list)
    persistence_ratio = detected_count / num_windows

    min_persist = float(active_config["analysis"]["detection"]["min_session_persistence_ratio"])
    session_detected = detected_count > 0 and persistence_ratio >= min_persist

    # Use detected windows for spectral characterization when tremor is present
    active_set = detected_list if detected_list else assessments
    dom_acc_freq = float(np.mean([w.accel_dom_freq_hz for w in active_set]))
    dom_gyro_freq = float(np.mean([w.gyro_dom_freq_hz for w in active_set]))
    rep_freq = (
        float(np.mean([w.representative_freq_hz for w in detected_list]))
        if session_detected
        else 0.0
    )
    acc_freq_std = float(np.std([w.accel_dom_freq_hz for w in active_set], ddof=0))
    gyro_freq_std = float(np.std([w.gyro_dom_freq_hz for w in active_set], ddof=0))

    mean_acc_rms = float(np.mean([w.accel_rms_g for w in assessments]))
    mean_gyro_rms = float(np.mean([w.gyro_rms_dps for w in assessments]))
    mean_acc_ratio = float(np.mean([w.accel_tremor_power_ratio for w in assessments]))
    mean_gyro_ratio = float(np.mean([w.gyro_tremor_power_ratio for w in assessments]))
    mean_acc_ent = float(np.mean([w.accel_spectral_entropy for w in assessments]))
    mean_gyro_ent = float(np.mean([w.gyro_spectral_entropy for w in assessments]))

    temporal_trend = compute_temporal_trend(imu_reset, session_tremor_detected=session_detected)

    # EMG pattern aggregation when EMG is available
    emg_pattern_counts: dict[str, int] = {}
    emg_dominant_pattern: str | None = None
    if use_emg:
        counts = Counter(w.emg_pattern for w in assessments if w.emg_pattern is not None)
        emg_pattern_counts = dict(counts)
        if counts:
            emg_dominant_pattern = counts.most_common(1)[0][0]

    # Session frequency-band categorization
    session_band = categorize_frequency_band(
        freq_hz=rep_freq,
        tremor_detected=session_detected,
        config=active_config,
    )

    # Session engineering intensity (computed from detected windows if present, else session means)
    inten_acc = float(np.mean([w.accel_rms_g for w in active_set]))
    inten_gyro = float(np.mean([w.gyro_rms_dps for w in active_set]))
    session_score, session_tier = compute_engineering_intensity(
        accel_rms_g=inten_acc,
        gyro_rms_dps=inten_gyro,
        tremor_detected=session_detected,
        config=active_config,
    )

    report = SessionTremorReport(
        disclaimer=ENGINEERING_DISCLAIMER,
        analysis_mode="imu_and_emg" if use_emg else "imu_only",
        is_simulated=is_simulated,
        num_windows=num_windows,
        detected_windows=detected_count,
        tremor_detected=session_detected,
        tremor_persistence_ratio=round(persistence_ratio, 4),
        dominant_accel_freq_hz=round(dom_acc_freq, 3),
        dominant_gyro_freq_hz=round(dom_gyro_freq, 3),
        representative_freq_hz=round(rep_freq, 3),
        accel_freq_stability_std_hz=round(acc_freq_std, 4),
        gyro_freq_stability_std_hz=round(gyro_freq_std, 4),
        mean_accel_rms_g=round(mean_acc_rms, 5),
        mean_gyro_rms_dps=round(mean_gyro_rms, 3),
        mean_accel_tremor_power_ratio=round(mean_acc_ratio, 4),
        mean_gyro_tremor_power_ratio=round(mean_gyro_ratio, 4),
        mean_accel_spectral_entropy=round(mean_acc_ent, 4),
        mean_gyro_spectral_entropy=round(mean_gyro_ent, 4),
        temporal_trend=temporal_trend,
        emg_dominant_pattern=emg_dominant_pattern,
        emg_pattern_counts=emg_pattern_counts,
        frequency_band_category=session_band,
        engineering_intensity_score=session_score,
        engineering_intensity_tier=session_tier,
        intensity_scale_note=INTENSITY_SCALE_NOTE,
        windows=assessments,
    )

    logger.info(
        "Tremor analysis (%s): detected=%s (%.0f%%), freq=%.2f Hz, band='%s', "
        "intensity=%s (%.3f), trend=%s, emg=%s",
        report.analysis_mode,
        report.tremor_detected,
        report.tremor_persistence_ratio * 100.0,
        report.representative_freq_hz,
        report.frequency_band_category,
        report.engineering_intensity_tier,
        report.engineering_intensity_score,
        report.temporal_trend.trend_label,
        report.emg_dominant_pattern,
    )
    return report


def save_analysis_report(
    report: SessionTremorReport,
    output_path: Path | str,
) -> Path:
    """Write a SessionTremorReport to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, indent=2)
    logger.info("Saved tremor analysis report JSON to %s", path)
    return path


if __name__ == "__main__":
    from src.features.emg_features import extract_emg_features
    from src.features.imu_features import extract_imu_features
    from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
    from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
    from src.utils.simulator import generate_synthetic_data

    cfg = load_config()

    # Scenario A: 5.0 Hz moderate tremor (IMU + rhythmic EMG bursts)
    raw_a = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=5.0,
        accel_tremor_amp_g=0.16,
        gyro_tremor_amp_dps=26.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.50,
        emg_noise_std_v=0.03,
        seed=42,
    )
    proc_a = preprocess_imu_dataframe(raw_a, cfg)
    proc_a, _ = preprocess_emg_dataframe(proc_a, cfg)
    report_a = analyze_tremor_session(
        extract_imu_features(proc_a, cfg),
        cfg,
        emg_features_df=extract_emg_features(proc_a, cfg),
        is_simulated=True,
    )

    # Scenario B: 8.5 Hz mild tremor (IMU-only)
    raw_b = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=8.5,
        accel_tremor_amp_g=0.06,
        gyro_tremor_amp_dps=10.0,
        include_emg=False,
        seed=42,
    )
    proc_b = preprocess_imu_dataframe(raw_b, cfg)
    report_b = analyze_tremor_session(
        extract_imu_features(proc_b, cfg),
        cfg,
        emg_features_df=None,
        is_simulated=True,
    )

    # Scenario C: No-tremor baseline + sustained isometric EMG fist contraction
    # Start relaxed for 1.5 s (0.25 V) so the 10th-percentile baseline captures resting tone,
    # then hold a steady isometric contraction (+1.0 V) for the remaining 10.5 s.
    raw_c = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.02,
        seed=42,
    )
    t_c_sec = raw_c["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    isometric_step = np.where(t_c_sec >= 1.5, 1.0, 0.0)
    raw_c["emg_v"] = np.clip(raw_c["emg_v"].to_numpy(dtype=float) + isometric_step, 0.0, 3.3)

    proc_c = preprocess_imu_dataframe(raw_c, cfg)
    proc_c, _ = preprocess_emg_dataframe(proc_c, cfg)
    report_c = analyze_tremor_session(
        extract_imu_features(proc_c, cfg),
        cfg,
        emg_features_df=extract_emg_features(proc_c, cfg),
        is_simulated=True,
    )

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    out_json = save_analysis_report(report_a, reports_dir / "SIM_tremor_analysis_demo.json")

    print("\n--- Tremor Analysis Self-Check (SIMULATED DATA) ---")
    print(f"Disclaimer: {ENGINEERING_DISCLAIMER}\n")

    scenarios = [
        ("A: 5.0 Hz Moderate (IMU+EMG)", report_a),
        ("B: 8.5 Hz Mild (IMU-only)", report_b),
        ("C: No-Tremor + Isometric Fist", report_c),
    ]
    print(
        f"  {'Scenario':<30} {'Detected':<9} {'Persist':<8} {'Freq (Hz)':<10} "
        f"{'Band Category':<29} {'Tier (Score)':<16} {'Trend':<19} {'EMG Pattern'}"
    )
    print("  " + "-" * 145)
    for label, rep in scenarios:
        tier_str = f"{rep.engineering_intensity_tier} ({rep.engineering_intensity_score:.2f})"
        emg_str = rep.emg_dominant_pattern or "N/A (IMU-only)"
        print(
            f"  {label:<30} {str(rep.tremor_detected):<9} "
            f"{rep.tremor_persistence_ratio * 100:>5.0f}%   "
            f"{rep.representative_freq_hz:>6.2f}    "
            f"{rep.frequency_band_category:<29} {tier_str:<16} "
            f"{rep.temporal_trend.trend_label:<19} {emg_str}"
        )

    print(f"\nSaved Scenario A JSON Report: {out_json}")
