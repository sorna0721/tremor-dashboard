"""
Sliding-window IMU time-domain and frequency-domain feature extraction.

Extracts orientation-invariant 3D time-domain metrics and Summed 3D Welch PSD
spectral features from preprocessed 6-axis IMU DataFrames (accelerometer and
gyroscope). Explicitly sums per-axis Welch PSDs on signed, zero-mean filtered
axes (P_total = P_x + P_y + P_z) rather than running FFT on rectified 3D vector
magnitudes, avoiding 2x frequency-doubling artifacts.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from src.preprocessing.imu_preprocessor import (
    compute_vector_magnitude,
    estimate_sampling_rate_hz,
    preprocess_imu_dataframe,
)
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def segment_windows(
    df: pd.DataFrame,
    fs_hz: float,
    window_sec: float = 4.0,
    overlap_ratio: float = 0.5,
) -> list[tuple[int, int, pd.DataFrame]]:
    """Slice a sensor DataFrame into fixed-length overlapping sliding windows.

    Args:
        df: Preprocessed sensor DataFrame.
        fs_hz: Actual sampling rate in Hz (derived from timestamps).
        window_sec: Duration of each window in seconds.
        overlap_ratio: Fractional overlap in [0.0, 1.0).

    Returns:
        List of ``(start_idx, end_idx, window_df)`` tuples.

    Raises:
        ValueError: If parameters are invalid or the DataFrame is shorter than
            a single window.
    """
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    if window_sec <= 0:
        raise ValueError(f"window_sec must be positive, got {window_sec}")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(
            f"overlap_ratio must satisfy 0.0 <= overlap_ratio < 1.0, got {overlap_ratio}"
        )

    window_samples = int(round(window_sec * fs_hz))
    if window_samples < 4:
        raise ValueError(
            f"Window length ({window_samples} samples) is too short for spectral analysis."
        )
    if len(df) < window_samples:
        raise ValueError(
            f"Recording length ({len(df)} samples) is shorter than one "
            f"{window_sec:.2f}s window ({window_samples} samples at {fs_hz:.2f} Hz)."
        )

    step_samples = max(1, int(round(window_samples * (1.0 - overlap_ratio))))
    windows: list[tuple[int, int, pd.DataFrame]] = []
    for start in range(0, len(df) - window_samples + 1, step_samples):
        end = start + window_samples
        windows.append((start, end, df.iloc[start:end]))

    return windows


def compute_summed_3d_psd(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    fs_hz: float,
    nperseg: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute orientation-invariant 3D Welch PSD: P_total(f) = Px(f) + Py(f) + Pz(f).

    Summing per-axis PSDs of signed, zero-mean filtered channels preserves total
    spectral power under arbitrary 3D sensor rotations without introducing the
    2x frequency-doubling artifact caused by full-wave rectification in
    ``sqrt(x^2 + y^2 + z^2)``.

    Args:
        x: Filtered X-axis array.
        y: Filtered Y-axis array.
        z: Filtered Z-axis array.
        fs_hz: Actual sampling rate in Hz.
        nperseg: Optional Welch segment length in samples. Defaults to half the
            window length (giving 3 overlapping Hann segments per window for
            variance reduction while keeping 0.5 Hz resolution on 4 s windows).

    Returns:
        Tuple of ``(freqs_hz, psd_total)`` one-sided arrays.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    n = len(x_arr)
    if not (n == len(y_arr) == len(z_arr)) or n < 4:
        raise ValueError(
            f"Expected equal-length 1D arrays with >= 4 samples, got "
            f"({len(x_arr)}, {len(y_arr)}, {len(z_arr)})."
        )
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")

    if nperseg is None:
        seg_len = min(n, max(64, n // 2)) if n >= 128 else n
    else:
        seg_len = min(n, int(nperseg))
        if seg_len < 4:
            raise ValueError(f"nperseg must be >= 4, got {nperseg}")

    noverlap = seg_len // 2
    freqs, px = sp_signal.welch(
        x_arr, fs=fs_hz, window="hann", nperseg=seg_len, noverlap=noverlap, detrend="constant"
    )
    _, py = sp_signal.welch(
        y_arr, fs=fs_hz, window="hann", nperseg=seg_len, noverlap=noverlap, detrend="constant"
    )
    _, pz = sp_signal.welch(
        z_arr, fs=fs_hz, window="hann", nperseg=seg_len, noverlap=noverlap, detrend="constant"
    )

    psd_total = np.asarray(px + py + pz, dtype=float)
    return np.asarray(freqs, dtype=float), psd_total


def _extract_modality_window_features(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    fs_hz: float,
    prefix: str,
    unit: str,
    tremor_band: tuple[float, float],
    analysis_band: tuple[float, float],
    nperseg: int | None = None,
) -> dict[str, float]:
    """Compute time-domain and Summed-3D Welch PSD features for one 3-axis modality."""
    # Time-domain features
    sq_sum = x**2 + y**2 + z**2
    mag = compute_vector_magnitude(x, y, z)

    energy_3d = float(np.mean(sq_sum))
    rms_3d = float(np.sqrt(energy_3d))
    peak_3d = float(np.max(mag))
    p2p_max_axis = float(
        max(
            np.max(x) - np.min(x),
            np.max(y) - np.min(y),
            np.max(z) - np.min(z),
        )
    )
    mag_std = float(np.std(mag))
    sma = float(np.mean(np.abs(x) + np.abs(y) + np.abs(z)))

    # Frequency-domain features from orientation-invariant Summed 3D Welch PSD
    freqs, psd_total = compute_summed_3d_psd(x, y, z, fs_hz=fs_hz, nperseg=nperseg)

    an_low, an_high = analysis_band
    tr_low, tr_high = tremor_band
    an_mask = (freqs >= an_low) & (freqs <= an_high)
    tr_mask = (freqs >= tr_low) & (freqs <= tr_high)

    an_freqs = freqs[an_mask]
    an_psd = psd_total[an_mask]
    tr_freqs = freqs[tr_mask]
    tr_psd = psd_total[tr_mask]

    if len(an_psd) == 0 or float(np.sum(an_psd)) <= 1e-15:
        dom_freq_hz = 0.0
        tremor_power = 0.0
        tremor_power_ratio = 0.0
        spectral_entropy = 0.0
    else:
        dom_freq_hz = float(an_freqs[int(np.argmax(an_psd))])
        analysis_power = float(np.trapezoid(an_psd, an_freqs))
        tremor_power = (
            float(np.trapezoid(tr_psd, tr_freqs)) if len(tr_psd) >= 2 else 0.0
        )
        tremor_power_ratio = (
            float(np.clip(tremor_power / analysis_power, 0.0, 1.0))
            if analysis_power > 1e-15
            else 0.0
        )

        # Normalized Shannon spectral entropy in [0, 1] over the analysis band
        psd_sum = float(np.sum(an_psd))
        if len(an_psd) > 1 and psd_sum > 1e-15:
            probs = an_psd / psd_sum
            positive = probs[probs > 0.0]
            entropy = -float(np.sum(positive * np.log(positive)))
            spectral_entropy = float(
                np.clip(entropy / np.log(len(an_psd)), 0.0, 1.0)
            )
        else:
            spectral_entropy = 0.0

    return {
        f"{prefix}_rms_{unit}": rms_3d,
        f"{prefix}_peak_{unit}": peak_3d,
        f"{prefix}_p2p_max_axis_{unit}": p2p_max_axis,
        f"{prefix}_mag_std_{unit}": mag_std,
        f"{prefix}_energy_{unit}2": energy_3d,
        f"{prefix}_sma_{unit}": sma,
        f"{prefix}_dom_freq_hz": dom_freq_hz,
        f"{prefix}_tremor_power_{unit}2": tremor_power,
        f"{prefix}_tremor_power_ratio": tremor_power_ratio,
        f"{prefix}_spectral_entropy": spectral_entropy,
    }


def extract_imu_features(
    processed_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    window_sec: float | None = None,
    overlap_ratio: float | None = None,
    nperseg: int | None = None,
) -> pd.DataFrame:
    """Extract windowed time-domain and spectral features from preprocessed IMU data.

    Requires filtered 6-axis columns produced by ``preprocess_imu_dataframe``
    (e.g., ``ax_g_filt`` through ``gz_dps_filt``).

    Args:
        processed_df: DataFrame output from ``preprocess_imu_dataframe``.
        config: Validated configuration dict. Loads default YAML if omitted.
        fs_hz: Optional sampling rate override. Prefers ``processed_df.attrs`` or
            derives from ``timestamp_ms`` via ``estimate_sampling_rate_hz``.
        window_sec: Optional window duration override in seconds.
        overlap_ratio: Optional fractional overlap override in [0.0, 1.0).
        nperseg: Optional Welch segment length override in samples.

    Returns:
        DataFrame with one row per sliding window and 20 accelerometer/gyroscope
        features plus window timing metadata.

    Raises:
        ValueError: If required filtered IMU columns are missing or the recording
            is shorter than one window.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    feat_cfg = active_config["features"]

    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    filt_cols = [f"{col}_filt" for col in imu_cols]

    missing_filt = [col for col in filt_cols if col not in processed_df.columns]
    if missing_filt:
        raise ValueError(
            f"Missing required filtered IMU columns: {missing_filt}. "
            "Run preprocess_imu_dataframe() before extract_imu_features()."
        )

    if fs_hz is not None:
        effective_fs = float(fs_hz)
    elif ts_col in processed_df.columns:
        effective_fs = estimate_sampling_rate_hz(processed_df, timestamp_col=ts_col)
    elif "imu_preprocessing" in processed_df.attrs:
        effective_fs = float(processed_df.attrs["imu_preprocessing"]["fs_hz"])
    else:
        raise ValueError(
            f"Cannot determine sampling rate: '{ts_col}' column missing and fs_hz not provided."
        )

    effective_window_sec = (
        float(window_sec) if window_sec is not None else float(feat_cfg["window_sec"])
    )
    effective_overlap = (
        float(overlap_ratio)
        if overlap_ratio is not None
        else float(feat_cfg["overlap_ratio"])
    )
    tremor_band = (
        float(feat_cfg["tremor_band_low_hz"]),
        float(feat_cfg["tremor_band_high_hz"]),
    )
    analysis_band = (
        float(feat_cfg["analysis_band_low_hz"]),
        float(feat_cfg["analysis_band_high_hz"]),
    )

    windows = segment_windows(
        processed_df,
        fs_hz=effective_fs,
        window_sec=effective_window_sec,
        overlap_ratio=effective_overlap,
    )

    ax_f, ay_f, az_f, gx_f, gy_f, gz_f = filt_cols
    t0_ms = (
        float(processed_df[ts_col].iloc[0])
        if ts_col in processed_df.columns
        else 0.0
    )

    rows: list[dict[str, float | int]] = []
    for win_idx, (start_idx, end_idx, win_df) in enumerate(windows):
        if ts_col in win_df.columns:
            start_sec = (float(win_df[ts_col].iloc[0]) - t0_ms) / 1000.0
            end_sec = (float(win_df[ts_col].iloc[-1]) - t0_ms) / 1000.0
        else:
            start_sec = start_idx / effective_fs
            end_sec = (end_idx - 1) / effective_fs

        row: dict[str, float | int] = {
            "window_index": win_idx,
            "start_time_sec": round(start_sec, 4),
            "end_time_sec": round(end_sec, 4),
            "num_samples": len(win_df),
        }

        row.update(
            _extract_modality_window_features(
                x=win_df[ax_f].to_numpy(dtype=float),
                y=win_df[ay_f].to_numpy(dtype=float),
                z=win_df[az_f].to_numpy(dtype=float),
                fs_hz=effective_fs,
                prefix="accel",
                unit="g",
                tremor_band=tremor_band,
                analysis_band=analysis_band,
                nperseg=nperseg,
            )
        )
        row.update(
            _extract_modality_window_features(
                x=win_df[gx_f].to_numpy(dtype=float),
                y=win_df[gy_f].to_numpy(dtype=float),
                z=win_df[gz_f].to_numpy(dtype=float),
                fs_hz=effective_fs,
                prefix="gyro",
                unit="dps",
                tremor_band=tremor_band,
                analysis_band=analysis_band,
                nperseg=nperseg,
            )
        )
        rows.append(row)

    features_df = pd.DataFrame(rows)
    features_df.attrs["imu_features"] = {
        "fs_hz": round(effective_fs, 4),
        "window_sec": effective_window_sec,
        "overlap_ratio": effective_overlap,
        "tremor_band_hz": tremor_band,
        "analysis_band_hz": analysis_band,
        "num_windows": len(features_df),
    }

    logger.info(
        "Extracted IMU features across %d windows (%.1fs @ %.1f%% overlap, fs=%.2f Hz)",
        len(features_df),
        effective_window_sec,
        effective_overlap * 100.0,
        effective_fs,
    )
    return features_df


def summarize_imu_features(features_df: pd.DataFrame) -> dict[str, float | int]:
    """Aggregate windowed IMU features into session-level averages & frequency stability.

    Args:
        features_df: Non-empty DataFrame returned by ``extract_imu_features``.

    Returns:
        Dictionary containing ``num_windows``, ``mean_<feature>`` for every
        feature metric, and ``accel_freq_stability_std_hz`` /
        ``gyro_freq_stability_std_hz`` (population std of dominant frequency
        across windows; lower means a more temporally stable tremor rhythm).
    """
    if len(features_df) == 0:
        raise ValueError("Cannot summarize an empty IMU features DataFrame.")

    meta_cols = {"window_index", "start_time_sec", "end_time_sec", "num_samples"}
    feature_cols = [col for col in features_df.columns if col not in meta_cols]

    summary: dict[str, float | int] = {"num_windows": int(len(features_df))}
    for col in feature_cols:
        summary[f"mean_{col}"] = float(features_df[col].mean())

    if "accel_dom_freq_hz" in features_df.columns:
        summary["accel_freq_stability_std_hz"] = float(
            features_df["accel_dom_freq_hz"].std(ddof=0)
        )
    if "gyro_dom_freq_hz" in features_df.columns:
        summary["gyro_freq_stability_std_hz"] = float(
            features_df["gyro_dom_freq_hz"].std(ddof=0)
        )

    return summary


if __name__ == "__main__":
    from src.utils.simulator import generate_synthetic_data

    cfg = load_config()

    # Compare a 12 s simulated 6.0 Hz tremor vs. a 12 s no-tremor resting baseline
    tremor_raw = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        accel_tremor_amp_g=0.18,
        gyro_tremor_amp_dps=28.0,
        seed=42,
    )
    baseline_raw = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        seed=42,
    )

    tremor_proc = preprocess_imu_dataframe(tremor_raw, cfg)
    baseline_proc = preprocess_imu_dataframe(baseline_raw, cfg)

    tremor_feats = extract_imu_features(tremor_proc, cfg)
    baseline_feats = extract_imu_features(baseline_proc, cfg)

    tremor_summary = summarize_imu_features(tremor_feats)
    baseline_summary = summarize_imu_features(baseline_feats)

    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_data_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_csv = processed_dir / "SIM_imu_features_6hz_demo.csv"
    tremor_feats.to_csv(out_csv, index=False)

    print("\n--- IMU Feature Extraction Self-Check (SIMULATED DATA) ---")
    print("Per-Window Features — Simulated 6.0 Hz Tremor:")
    display_cols = [
        "window_index",
        "start_time_sec",
        "end_time_sec",
        "accel_rms_g",
        "accel_dom_freq_hz",
        "accel_tremor_power_ratio",
        "accel_spectral_entropy",
        "gyro_rms_dps",
        "gyro_dom_freq_hz",
    ]
    print(tremor_feats[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nSession Summary Comparison (6.0 Hz Tremor vs. Resting No-Tremor Baseline):")
    comparison_keys = [
        ("num_windows", "Windows"),
        ("mean_accel_rms_g", "Accel 3D RMS (g)"),
        ("mean_accel_dom_freq_hz", "Accel Dominant Freq (Hz)"),
        ("accel_freq_stability_std_hz", "Accel Freq Stability Std (Hz)"),
        ("mean_accel_tremor_power_g2", "Accel Tremor Power (g^2)"),
        ("mean_accel_tremor_power_ratio", "Accel Tremor Power Ratio"),
        ("mean_accel_spectral_entropy", "Accel Spectral Entropy"),
        ("mean_gyro_rms_dps", "Gyro 3D RMS (deg/s)"),
        ("mean_gyro_dom_freq_hz", "Gyro Dominant Freq (Hz)"),
        ("gyro_freq_stability_std_hz", "Gyro Freq Stability Std (Hz)"),
        ("mean_gyro_tremor_power_ratio", "Gyro Tremor Power Ratio"),
        ("mean_gyro_spectral_entropy", "Gyro Spectral Entropy"),
    ]
    print(f"  {'Metric':<32} {'6.0 Hz Tremor':>15} {'No-Tremor Base':>15}")
    for key, label in comparison_keys:
        print(f"  {label:<32} {tremor_summary[key]:>15.4f} {baseline_summary[key]:>15.4f}")

    print(f"\nSaved Simulated Feature CSV: {out_csv}")
