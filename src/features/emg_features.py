"""
Sliding-window MyoWare EMG envelope time-domain and modulation feature extraction.

IMPORTANT SIGNAL GROUND TRUTH:
MyoWare 1.0/2.0 outputs a hardware-rectified analog envelope (0.0-3.3 V), NOT
raw bipolar 20-450 Hz surface EMG. Consequently, this module extracts ONLY
envelope-valid activation intensity metrics (MAV, RMS, VAR, peak, iEMG, WL)
and low-frequency burst-modulation spectral features (1.5-20 Hz Welch PSD,
3-12 Hz tremor band). Raw-EMG metrics such as Zero Crossings (ZC), Slope Sign
Changes (SSC), and 20-450 Hz fatigue median frequency are intentionally excluded
because they are physically meaningless on a pre-rectified hardware envelope.

Window slicing reuses ``segment_windows`` from ``src.features.imu_features`` so
EMG feature windows align 1-to-1 with IMU feature windows for Phase 8 fusion.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from src.features.imu_features import segment_windows
from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
from src.preprocessing.imu_preprocessor import estimate_sampling_rate_hz
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def compute_emg_modulation_psd(
    emg_mod: np.ndarray,
    fs_hz: float,
    nperseg: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided Welch PSD of zero-mean EMG tremor modulation.

    Uses the same Welch windowing parameterization as ``compute_summed_3d_psd``
    in ``imu_features.py`` so IMU and EMG spectra share identical frequency bins
    for downstream Phase 8 cross-modal analysis.

    Args:
        emg_mod: 1D array of band-pass filtered EMG modulation (``emg_v_tremor_mod``).
        fs_hz: Actual sampling rate in Hz.
        nperseg: Optional Welch segment length in samples.

    Returns:
        Tuple of ``(freqs_hz, psd_v2_per_hz)``.
    """
    arr = np.asarray(emg_mod, dtype=float)
    n = len(arr)
    if arr.ndim != 1 or n < 4:
        raise ValueError(
            f"Expected a 1D array with >= 4 samples for Welch PSD, got shape {arr.shape}."
        )
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")

    if nperseg is None:
        seg_len = min(n, max(64, n // 2)) if n >= 128 else n
    else:
        seg_len = min(n, int(nperseg))
        if seg_len < 4:
            raise ValueError(f"nperseg must be >= 4, got {nperseg}")

    freqs, psd = sp_signal.welch(
        arr,
        fs=fs_hz,
        window="hann",
        nperseg=seg_len,
        noverlap=seg_len // 2,
        detrend="constant",
    )
    return np.asarray(freqs, dtype=float), np.asarray(psd, dtype=float)


def extract_emg_time_features(
    emg_activation: np.ndarray,
    fs_hz: float,
) -> dict[str, float]:
    """Extract envelope-valid time-domain activation features from one window.

    Operates on baseline-corrected non-negative activation
    (``emg_v_baseline_corrected``).

    Args:
        emg_activation: 1D array of baseline-corrected EMG envelope values (V).
        fs_hz: Actual sampling rate in Hz.

    Returns:
        Dictionary with ``emg_mav_v``, ``emg_rms_v``, ``emg_var_v2``,
        ``emg_peak_v``, ``emg_iemg_vs``, and ``emg_wl_v``.
    """
    arr = np.asarray(emg_activation, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(
            f"Expected a non-empty 1D array, got shape {arr.shape}."
        )
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")

    abs_arr = np.abs(arr)
    mav = float(np.mean(abs_arr))
    rms = float(np.sqrt(np.mean(arr**2)))
    var = float(np.var(arr))
    peak = float(np.max(arr))
    iemg = float(np.trapezoid(abs_arr, dx=1.0 / fs_hz)) if len(arr) >= 2 else 0.0
    wl = float(np.sum(np.abs(np.diff(arr)))) if len(arr) >= 2 else 0.0

    return {
        "emg_mav_v": mav,
        "emg_rms_v": rms,
        "emg_var_v2": var,
        "emg_peak_v": peak,
        "emg_iemg_vs": iemg,
        "emg_wl_v": wl,
    }


def extract_emg_modulation_features(
    emg_mod: np.ndarray,
    fs_hz: float,
    tremor_band: tuple[float, float] = (3.0, 12.0),
    analysis_band: tuple[float, float] = (1.5, 20.0),
    nperseg: int | None = None,
) -> dict[str, float]:
    """Extract burst-modulation spectral features from zero-mean ``emg_v_tremor_mod``.

    Safely returns 0.0 for all spectral features on silent/flatline windows
    (avoiding divide-by-zero and NaN values).
    """
    freqs, psd = compute_emg_modulation_psd(emg_mod, fs_hz=fs_hz, nperseg=nperseg)

    an_low, an_high = analysis_band
    tr_low, tr_high = tremor_band
    an_mask = (freqs >= an_low) & (freqs <= an_high)
    tr_mask = (freqs >= tr_low) & (freqs <= tr_high)

    an_freqs = freqs[an_mask]
    an_psd = psd[an_mask]
    tr_freqs = freqs[tr_mask]
    tr_psd = psd[tr_mask]

    if len(an_psd) == 0 or float(np.sum(an_psd)) <= 1e-15:
        return {
            "emg_mod_dom_freq_hz": 0.0,
            "emg_mod_mean_freq_hz": 0.0,
            "emg_mod_median_freq_hz": 0.0,
            "emg_mod_tremor_power_v2": 0.0,
            "emg_mod_tremor_power_ratio": 0.0,
            "emg_mod_spectral_entropy": 0.0,
        }

    dom_freq_hz = float(an_freqs[int(np.argmax(an_psd))])

    analysis_power = (
        float(np.trapezoid(an_psd, an_freqs)) if len(an_psd) >= 2 else float(an_psd[0])
    )
    tremor_power = (
        float(np.trapezoid(tr_psd, tr_freqs)) if len(tr_psd) >= 2 else 0.0
    )

    if analysis_power <= 1e-15:
        mean_freq_hz = 0.0
        median_freq_hz = 0.0
        tremor_power_ratio = 0.0
    else:
        if len(an_psd) >= 2:
            mean_freq_hz = float(
                np.trapezoid(an_freqs * an_psd, an_freqs) / analysis_power
            )
            seg_areas = 0.5 * (an_psd[:-1] + an_psd[1:]) * np.diff(an_freqs)
            cum_power = np.concatenate(([0.0], np.cumsum(seg_areas)))
            median_freq_hz = float(
                np.interp(0.5 * cum_power[-1], cum_power, an_freqs)
            )
        else:
            mean_freq_hz = float(an_freqs[0])
            median_freq_hz = float(an_freqs[0])

        tremor_power_ratio = float(np.clip(tremor_power / analysis_power, 0.0, 1.0))

    # Normalized Shannon spectral entropy in [0, 1] over the analysis band
    psd_sum = float(np.sum(an_psd))
    if len(an_psd) > 1 and psd_sum > 1e-15:
        probs = an_psd / psd_sum
        positive = probs[probs > 0.0]
        entropy = -float(np.sum(positive * np.log(positive)))
        spectral_entropy = float(np.clip(entropy / np.log(len(an_psd)), 0.0, 1.0))
    else:
        spectral_entropy = 0.0

    return {
        "emg_mod_dom_freq_hz": dom_freq_hz,
        "emg_mod_mean_freq_hz": mean_freq_hz,
        "emg_mod_median_freq_hz": median_freq_hz,
        "emg_mod_tremor_power_v2": tremor_power,
        "emg_mod_tremor_power_ratio": tremor_power_ratio,
        "emg_mod_spectral_entropy": spectral_entropy,
    }


def extract_emg_features(
    processed_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    emg_col: str | None = None,
    window_sec: float | None = None,
    overlap_ratio: float | None = None,
    nperseg: int | None = None,
) -> pd.DataFrame:
    """Extract sliding-window MyoWare EMG envelope features aligned with IMU windows.

    Requires ``<emg_col>_baseline_corrected`` and ``<emg_col>_tremor_mod`` from
    ``preprocess_emg_dataframe()``. When ``<emg_col>_smooth`` is also present,
    records a per-window tonic baseline reference (``emg_tonic_baseline_v``).

    Args:
        processed_df: DataFrame output from ``preprocess_emg_dataframe``.
        config: Validated configuration dict. Loads default YAML if omitted.
        fs_hz: Optional sampling rate override. Derived from ``timestamp_ms``
            when omitted.
        emg_col: Optional EMG base column name override (defaults to config schema).
        window_sec: Optional window duration override in seconds.
        overlap_ratio: Optional fractional overlap override in [0.0, 1.0).
        nperseg: Optional Welch segment length override in samples.

    Returns:
        DataFrame with one row per sliding window, aligned 1-to-1 with
        ``extract_imu_features`` (``window_index``, ``start_ms``, ``end_ms``,
        ``start_time_sec``, ``end_time_sec``, ``num_samples``), plus 12 EMG
        envelope features (and optional ``emg_tonic_baseline_v``).

    Raises:
        ValueError: If required preprocessed EMG columns are missing or the
            recording is shorter than one window.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    feat_cfg = active_config["features"]
    emg_pre_cfg = active_config["preprocessing"]["emg"]

    ts_col = schema["timestamp_column"]
    optional_emg = schema.get("optional_emg_columns", [])
    base_emg_col = emg_col or (optional_emg[0] if optional_emg else "emg_v")

    act_col = f"{base_emg_col}_baseline_corrected"
    mod_col = f"{base_emg_col}_tremor_mod"
    smooth_col = f"{base_emg_col}_smooth"

    missing = [col for col in (act_col, mod_col) if col not in processed_df.columns]
    if missing:
        raise ValueError(
            f"Missing required preprocessed EMG columns: {missing}. "
            "Run preprocess_emg_dataframe() before extract_emg_features()."
        )

    if fs_hz is not None:
        effective_fs = float(fs_hz)
    elif ts_col in processed_df.columns:
        effective_fs = estimate_sampling_rate_hz(processed_df, timestamp_col=ts_col)
    elif "emg_preprocessing" in processed_df.attrs:
        effective_fs = float(processed_df.attrs["emg_preprocessing"]["fs_hz"])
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
    baseline_pct = float(emg_pre_cfg["baseline_percentile"])
    has_smooth = smooth_col in processed_df.columns

    windows = segment_windows(
        processed_df,
        fs_hz=effective_fs,
        window_sec=effective_window_sec,
        overlap_ratio=effective_overlap,
    )

    t0_ms = (
        float(processed_df[ts_col].iloc[0])
        if ts_col in processed_df.columns
        else 0.0
    )

    rows: list[dict[str, float | int]] = []
    for win_idx, (start_idx, end_idx, win_df) in enumerate(windows):
        if ts_col in win_df.columns:
            start_ms = float(win_df[ts_col].iloc[0])
            end_ms = float(win_df[ts_col].iloc[-1])
            start_sec = (start_ms - t0_ms) / 1000.0
            end_sec = (end_ms - t0_ms) / 1000.0
        else:
            start_sec = start_idx / effective_fs
            end_sec = (end_idx - 1) / effective_fs
            start_ms = start_sec * 1000.0
            end_ms = end_sec * 1000.0

        row: dict[str, float | int] = {
            "window_index": win_idx,
            "start_ms": round(start_ms, 4),
            "end_ms": round(end_ms, 4),
            "start_time_sec": round(start_sec, 4),
            "end_time_sec": round(end_sec, 4),
            "num_samples": len(win_df),
        }

        if has_smooth:
            row["emg_tonic_baseline_v"] = float(
                np.percentile(win_df[smooth_col].to_numpy(dtype=float), baseline_pct)
            )

        row.update(
            extract_emg_time_features(
                win_df[act_col].to_numpy(dtype=float),
                fs_hz=effective_fs,
            )
        )
        row.update(
            extract_emg_modulation_features(
                win_df[mod_col].to_numpy(dtype=float),
                fs_hz=effective_fs,
                tremor_band=tremor_band,
                analysis_band=analysis_band,
                nperseg=nperseg,
            )
        )
        rows.append(row)

    features_df = pd.DataFrame(rows)
    features_df.attrs["emg_features"] = {
        "emg_column": base_emg_col,
        "fs_hz": round(effective_fs, 4),
        "window_sec": effective_window_sec,
        "overlap_ratio": effective_overlap,
        "tremor_band_hz": tremor_band,
        "analysis_band_hz": analysis_band,
        "num_windows": len(features_df),
    }

    logger.info(
        "Extracted EMG envelope features across %d windows (%.1fs @ %.1f%% overlap, fs=%.2f Hz)",
        len(features_df),
        effective_window_sec,
        effective_overlap * 100.0,
        effective_fs,
    )
    return features_df


def summarize_emg_features(features_df: pd.DataFrame) -> dict[str, float | int]:
    """Aggregate windowed EMG envelope features into session means & rhythm stability.

    Args:
        features_df: Non-empty DataFrame returned by ``extract_emg_features``.

    Returns:
        Dictionary containing ``num_windows``, ``mean_<feature>`` for every
        EMG feature column, and ``emg_mod_freq_stability_std_hz`` (population
        std of dominant modulation frequency across windows).
    """
    if len(features_df) == 0:
        raise ValueError("Cannot summarize an empty EMG features DataFrame.")

    meta_cols = {
        "window_index",
        "start_ms",
        "end_ms",
        "start_time_sec",
        "end_time_sec",
        "num_samples",
    }
    feature_cols = [col for col in features_df.columns if col not in meta_cols]

    summary: dict[str, float | int] = {"num_windows": int(len(features_df))}
    for col in feature_cols:
        summary[f"mean_{col}"] = float(features_df[col].mean())

    if "emg_mod_dom_freq_hz" in features_df.columns:
        summary["emg_mod_freq_stability_std_hz"] = float(
            features_df["emg_mod_dom_freq_hz"].std(ddof=0)
        )

    return summary


if __name__ == "__main__":
    from src.utils.simulator import generate_synthetic_data

    cfg = load_config()

    tremor_raw = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.50,
        emg_noise_std_v=0.03,
        seed=42,
    )
    baseline_raw = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.03,
        seed=42,
    )

    tremor_proc, tremor_q = preprocess_emg_dataframe(tremor_raw, cfg)
    baseline_proc, baseline_q = preprocess_emg_dataframe(baseline_raw, cfg)

    tremor_feats = extract_emg_features(tremor_proc, cfg)
    baseline_feats = extract_emg_features(baseline_proc, cfg)

    tremor_summary = summarize_emg_features(tremor_feats)
    baseline_summary = summarize_emg_features(baseline_feats)

    processed_dir = PROJECT_ROOT / cfg["paths"]["processed_data_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_csv = processed_dir / "SIM_emg_features_6hz_demo.csv"
    tremor_feats.to_csv(out_csv, index=False)

    print("\n--- MyoWare EMG Envelope Feature Extraction Check (SIMULATED DATA) ---")
    print(
        f"EMG Quality -> 6.0 Hz Tremor usable={tremor_q.is_usable} "
        f"(baseline={tremor_q.estimated_baseline_v:.3f} V) | "
        f"Resting Baseline usable={baseline_q.is_usable} "
        f"(baseline={baseline_q.estimated_baseline_v:.3f} V)"
    )

    display_cols = [
        "window_index",
        "start_ms",
        "end_ms",
        "emg_mav_v",
        "emg_rms_v",
        "emg_iemg_vs",
        "emg_mod_dom_freq_hz",
        "emg_mod_tremor_power_ratio",
        "emg_mod_spectral_entropy",
    ]
    print("\nPer-Window Features — Simulated 6.0 Hz EMG Envelope:")
    print(
        tremor_feats[display_cols].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSession Summary Comparison (6.0 Hz Bursts vs. Resting No-Tremor Baseline):")
    comparison_keys = [
        ("num_windows", "Windows"),
        ("mean_emg_tonic_baseline_v", "Tonic Baseline (V)"),
        ("mean_emg_mav_v", "MAV Above Baseline (V)"),
        ("mean_emg_rms_v", "RMS Activation (V)"),
        ("mean_emg_var_v2", "Activation Variance (V^2)"),
        ("mean_emg_peak_v", "Peak Activation (V)"),
        ("mean_emg_iemg_vs", "Integrated EMG (V*s)"),
        ("mean_emg_wl_v", "Waveform Length (V)"),
        ("mean_emg_mod_dom_freq_hz", "Mod Dominant Freq (Hz)"),
        ("emg_mod_freq_stability_std_hz", "Mod Freq Stability Std (Hz)"),
        ("mean_emg_mod_mean_freq_hz", "Mod Mean Freq (Hz)"),
        ("mean_emg_mod_median_freq_hz", "Mod Median Freq (Hz)"),
        ("mean_emg_mod_tremor_power_v2", "Mod Tremor Power (V^2)"),
        ("mean_emg_mod_tremor_power_ratio", "Mod Tremor Power Ratio"),
        ("mean_emg_mod_spectral_entropy", "Mod Spectral Entropy"),
    ]
    print(f"  {'Metric':<32} {'6.0 Hz Bursts':>15} {'No-Tremor Base':>15}")
    for key, label in comparison_keys:
        print(
            f"  {label:<32} {tremor_summary[key]:>15.4f} {baseline_summary[key]:>15.4f}"
        )

    print(f"\nSaved Simulated Feature CSV: {out_csv}")
