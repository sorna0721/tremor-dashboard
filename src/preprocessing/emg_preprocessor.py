"""
MyoWare EMG envelope preprocessing pipeline for the Tremor Monitoring System.

IMPORTANT SIGNAL GROUND TRUTH:
MyoWare 1.0/2.0 outputs a hardware-rectified analog envelope (0.0-3.3 V on the
ESP32 ADC), NOT raw bipolar 20-450 Hz surface EMG. Accordingly, this pipeline
NEVER applies 20-450 Hz raw-EMG band-pass filtering or software rectification
(which would destroy 3-12 Hz tremor burst modulation).

Instead, it provides:
1. Signal quality auditing (ADC rail saturation, flatline/detached electrode,
   robust tonic baseline estimation).
2. Zero-phase Butterworth SOS low-pass smoothing for clean activation intensity.
3. Baseline removal and robust percentile normalization (safe on flatlines).
4. Zero-phase Butterworth SOS band-pass modulation extraction (1.5-20 Hz) for
   spectral analysis and future IMU-EMG phase/coherence alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing.imu_preprocessor import (
    apply_zero_phase_bandpass,
    estimate_sampling_rate_hz,
    measure_frequency_amplitude,
)
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


@dataclass
class EmgQualityReport:
    """Structured hardware signal-quality report for a MyoWare EMG envelope."""

    is_usable: bool
    num_samples: int
    min_v: float
    max_v: float
    mean_v: float
    std_v: float
    estimated_baseline_v: float
    high_rail_saturation_pct: float
    low_rail_pct: float
    is_saturated: bool
    is_flatline: bool
    warnings: list[str] = field(default_factory=list)


def assess_emg_quality(
    emg_signal: np.ndarray | pd.Series,
    config: dict[str, Any] | None = None,
) -> EmgQualityReport:
    """Audit MyoWare EMG envelope signal health (saturation, flatline, baseline).

    Args:
        emg_signal: 1D array or Series of MyoWare envelope voltages (in V).
        config: Validated project configuration dictionary. Loads default if omitted.

    Returns:
        EmgQualityReport summarizing voltage range, saturation, flatline status,
        estimated resting tonic baseline, and actionable hardware warnings.

    Raises:
        ValueError: If input is not 1D, empty, or contains NaN/infinite values.
    """
    active_config = config if config is not None else load_config()
    emg_cfg = active_config["preprocessing"]["emg"]

    arr = np.asarray(emg_signal, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(
            f"Expected a non-empty 1D EMG array, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("EMG signal contains NaN or infinite values.")

    adc_min = float(emg_cfg["adc_min_v"])
    adc_max = float(emg_cfg["adc_max_v"])
    margin = float(emg_cfg["saturation_margin_v"])
    baseline_pct = float(emg_cfg["baseline_percentile"])
    flatline_std_thresh = float(emg_cfg["flatline_std_threshold_v"])

    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    baseline_v = float(np.percentile(arr, baseline_pct))

    high_rail_thresh = adc_max - margin
    low_rail_thresh = adc_min + margin

    high_rail_pct = float(np.mean(arr >= high_rail_thresh) * 100.0)
    low_rail_pct = float(np.mean(arr <= low_rail_thresh) * 100.0)

    is_saturated = high_rail_pct >= 1.0
    is_flatline = std_v < flatline_std_thresh

    warnings: list[str] = []
    if min_v < adc_min - 1e-6 or max_v > adc_max + 1e-6:
        warnings.append(
            f"EMG values ({min_v:.3f} to {max_v:.3f} V) exceed configured ADC "
            f"bounds [{adc_min:.2f}, {adc_max:.2f}] V."
        )

    if is_saturated:
        warnings.append(
            f"High-rail ADC saturation detected: {high_rail_pct:.1f}% of samples "
            f"are >= {high_rail_thresh:.2f} V (lower MyoWare gain potentiometer)."
        )

    if is_flatline:
        warnings.append(
            f"Flatline / low-variance EMG detected (std={std_v:.5f} V < "
            f"{flatline_std_thresh:.4f} V); check electrode adhesion, skin prep, "
            "or MyoWare power."
        )
    elif low_rail_pct >= 90.0:
        warnings.append(
            f"{low_rail_pct:.1f}% of samples sit near 0 V (<= {low_rail_thresh:.2f} V); "
            "sensor may be unpowered or electrodes poorly seated."
        )

    # Heavy clipping (>= 5% saturated) or a flatline renders the trace unusable
    is_usable = (not is_flatline) and (high_rail_pct < 5.0)

    return EmgQualityReport(
        is_usable=is_usable,
        num_samples=len(arr),
        min_v=round(min_v, 5),
        max_v=round(max_v, 5),
        mean_v=round(mean_v, 5),
        std_v=round(std_v, 5),
        estimated_baseline_v=round(baseline_v, 5),
        high_rail_saturation_pct=round(high_rail_pct, 2),
        low_rail_pct=round(low_rail_pct, 2),
        is_saturated=is_saturated,
        is_flatline=is_flatline,
        warnings=warnings,
    )


def design_butterworth_lowpass_sos(
    cutoff_hz: float,
    fs_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Design a Butterworth low-pass filter in second-order sections (SOS) form.

    Args:
        cutoff_hz: Low-pass -3 dB cutoff frequency in Hz.
        fs_hz: Actual sampling rate in Hz.
        order: Butterworth filter order per pass.

    Returns:
        SOS filter array compatible with ``scipy.signal.sosfiltfilt``.

    Raises:
        ValueError: If parameters violate positive/Nyquist constraints.
    """
    if isinstance(fs_hz, bool) or not isinstance(fs_hz, (int, float)) or fs_hz <= 0:
        raise ValueError(f"fs_hz must be a positive number, got {fs_hz!r}")
    if isinstance(order, bool) or not isinstance(order, int) or not (1 <= order <= 10):
        raise ValueError(
            f"filter_order must be an integer between 1 and 10, got {order!r}"
        )
    if isinstance(cutoff_hz, bool) or not isinstance(cutoff_hz, (int, float)):
        raise ValueError(f"cutoff_hz must be a number, got {cutoff_hz!r}")

    nyquist_hz = float(fs_hz) / 2.0
    if cutoff_hz <= 0 or cutoff_hz >= nyquist_hz:
        raise ValueError(
            f"cutoff_hz ({cutoff_hz} Hz) must satisfy 0 < cutoff_hz < Nyquist "
            f"({nyquist_hz} Hz for fs={fs_hz} Hz)."
        )

    return sp_signal.butter(
        N=order,
        Wn=float(cutoff_hz),
        btype="lowpass",
        fs=float(fs_hz),
        output="sos",
    )


def smooth_emg_envelope(
    emg_signal: np.ndarray | pd.Series,
    fs_hz: float,
    cutoff_hz: float = 15.0,
    order: int = 4,
    adc_min_v: float = 0.0,
    adc_max_v: float | None = None,
) -> np.ndarray:
    """Apply zero-phase SOS low-pass smoothing to a MyoWare envelope signal.

    Preserves DC tonic muscle tone and 3-12 Hz tremor bursts while stripping
    high-frequency ADC/EMI noise, then clamps to non-negative voltage bounds.
    """
    arr = np.asarray(emg_signal, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("EMG signal contains NaN or infinite values.")

    sos = design_butterworth_lowpass_sos(
        cutoff_hz=cutoff_hz, fs_hz=fs_hz, order=order
    )
    min_required = 3 * (2 * sos.shape[0] + 1) + 1
    if len(arr) < min_required:
        raise ValueError(
            f"Signal length ({len(arr)} samples) is too short for zero-phase "
            f"order-{order} low-pass filter (requires at least {min_required} samples)."
        )

    smoothed = sp_signal.sosfiltfilt(sos, arr)
    return np.asarray(np.clip(smoothed, adc_min_v, adc_max_v), dtype=float)


def remove_emg_baseline(
    emg_smooth: np.ndarray | pd.Series,
    baseline_percentile: float = 10.0,
    baseline_v: float | None = None,
) -> np.ndarray:
    """Subtract resting tonic baseline from smoothed EMG envelope, clipped >= 0."""
    arr = np.asarray(emg_smooth, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"Expected a non-empty 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("EMG signal contains NaN or infinite values.")
    if not (0.0 <= baseline_percentile < 100.0):
        raise ValueError(
            f"baseline_percentile must be in [0, 100), got {baseline_percentile}"
        )

    resting_level = (
        float(baseline_v)
        if baseline_v is not None
        else float(np.percentile(arr, baseline_percentile))
    )
    return np.asarray(np.clip(arr - resting_level, 0.0, None), dtype=float)


def normalize_emg_envelope(
    emg_baseline_corrected: np.ndarray | pd.Series,
    percentile: float = 95.0,
    flatline_eps: float = 1e-6,
) -> np.ndarray:
    """Normalize baseline-corrected EMG activation to [0.0, 1.0] robustly.

    Uses the configured high percentile (default 95th) rather than raw peak
    so isolated motion spikes do not crush normal bursts, while safely returning
    all zeros on flatlined/silent traces.
    """
    arr = np.asarray(emg_baseline_corrected, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"Expected a non-empty 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("EMG signal contains NaN or infinite values.")
    if not (0.0 < percentile <= 100.0):
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")

    scale = float(np.percentile(arr, percentile))
    if scale <= flatline_eps:
        scale = float(np.max(arr))
    if scale <= flatline_eps:
        return np.zeros_like(arr, dtype=float)

    return np.asarray(np.clip(arr / scale, 0.0, 1.0), dtype=float)


def extract_emg_tremor_modulation(
    emg_signal: np.ndarray | pd.Series,
    fs_hz: float,
    lowcut_hz: float = 1.5,
    highcut_hz: float = 20.0,
    order: int = 4,
    detrend: bool = True,
) -> np.ndarray:
    """Isolate zero-mean 1.5-20 Hz rhythmic tremor bursts from MyoWare envelope.

    Reuses the zero-phase Butterworth SOS band-pass filter from imu_preprocessor
    so EMG modulation shares identical zero-phase timing characteristics with
    filtered IMU channels for spectral analysis and IMU-EMG cross-correlation.
    """
    return apply_zero_phase_bandpass(
        np.asarray(emg_signal, dtype=float),
        fs_hz=fs_hz,
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        order=order,
        detrend=detrend,
    )


def preprocess_emg_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    emg_col: str | None = None,
    smooth_cutoff_hz: float | None = None,
    tremor_low_hz: float | None = None,
    tremor_high_hz: float | None = None,
    filter_order: int | None = None,
) -> tuple[pd.DataFrame, EmgQualityReport]:
    """Run the complete MyoWare EMG envelope preprocessing pipeline.

    Adds four derived columns without mutating the input DataFrame:
    - ``<emg_col>_smooth``: Zero-phase low-pass smoothed envelope (>= 0 V).
    - ``<emg_col>_baseline_corrected``: Tonic baseline removed (>= 0 V).
    - ``<emg_col>_norm``: Robustly normalized activation in [0.0, 1.0].
    - ``<emg_col>_tremor_mod``: Zero-phase 1.5-20 Hz AC tremor burst modulation.

    Args:
        df: Input DataFrame containing timestamp and MyoWare EMG envelope column.
        config: Validated configuration dictionary. Loads default if omitted.
        fs_hz: Optional sampling rate override. Derived from ``timestamp_ms``
            via ``estimate_sampling_rate_hz`` when omitted.
        emg_col: Optional EMG column name override (defaults to config schema).
        smooth_cutoff_hz: Optional low-pass cutoff override (Hz).
        tremor_low_hz: Optional band-pass low cutoff override (Hz).
        tremor_high_hz: Optional band-pass high cutoff override (Hz).
        filter_order: Optional Butterworth order override.

    Returns:
        Tuple of ``(processed_df, EmgQualityReport)``.

    Raises:
        ValueError: If EMG column is missing or filter parameters are invalid.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    emg_cfg = active_config["preprocessing"]["emg"]

    ts_col = schema["timestamp_column"]
    optional_emg = schema.get("optional_emg_columns", [])
    target_emg_col = emg_col or (optional_emg[0] if optional_emg else "emg_v")

    if target_emg_col not in df.columns:
        raise ValueError(
            f"EMG column '{target_emg_col}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else estimate_sampling_rate_hz(df, timestamp_col=ts_col)
    )
    effective_smooth = (
        float(smooth_cutoff_hz)
        if smooth_cutoff_hz is not None
        else float(emg_cfg["envelope_smooth_cutoff_hz"])
    )
    effective_mod_low = (
        float(tremor_low_hz)
        if tremor_low_hz is not None
        else float(emg_cfg["tremor_mod_low_hz"])
    )
    effective_mod_high = (
        float(tremor_high_hz)
        if tremor_high_hz is not None
        else float(emg_cfg["tremor_mod_high_hz"])
    )
    effective_order = (
        int(filter_order)
        if filter_order is not None
        else int(emg_cfg["filter_order"])
    )
    baseline_pct = float(emg_cfg["baseline_percentile"])
    norm_pct = float(emg_cfg.get("normalization_percentile", 95.0))
    adc_min = float(emg_cfg["adc_min_v"])
    adc_max = float(emg_cfg["adc_max_v"])

    raw_emg = df[target_emg_col].to_numpy(dtype=float)
    quality = assess_emg_quality(raw_emg, active_config)

    smoothed = smooth_emg_envelope(
        raw_emg,
        fs_hz=effective_fs,
        cutoff_hz=effective_smooth,
        order=effective_order,
        adc_min_v=adc_min,
        adc_max_v=adc_max,
    )
    baseline_corrected = remove_emg_baseline(
        smoothed,
        baseline_percentile=baseline_pct,
    )
    normalized = normalize_emg_envelope(
        baseline_corrected,
        percentile=norm_pct,
    )
    tremor_mod = extract_emg_tremor_modulation(
        raw_emg,
        fs_hz=effective_fs,
        lowcut_hz=effective_mod_low,
        highcut_hz=effective_mod_high,
        order=effective_order,
        detrend=True,
    )

    result = df.copy()
    smooth_col = f"{target_emg_col}_smooth"
    base_col = f"{target_emg_col}_baseline_corrected"
    norm_col = f"{target_emg_col}_norm"
    mod_col = f"{target_emg_col}_tremor_mod"

    result[smooth_col] = smoothed
    result[base_col] = baseline_corrected
    result[norm_col] = normalized
    result[mod_col] = tremor_mod

    result.attrs["emg_preprocessing"] = {
        "emg_column": target_emg_col,
        "fs_hz": round(effective_fs, 4),
        "envelope_smooth_cutoff_hz": effective_smooth,
        "tremor_mod_low_hz": effective_mod_low,
        "tremor_mod_high_hz": effective_mod_high,
        "filter_order": effective_order,
        "baseline_percentile": baseline_pct,
        "normalization_percentile": norm_pct,
        "derived_columns": [smooth_col, base_col, norm_col, mod_col],
    }

    logger.info(
        "Preprocessed MyoWare EMG envelope (%d samples @ %.2f Hz, usable=%s, "
        "baseline=%.3f V, sat=%.1f%%)",
        len(result),
        effective_fs,
        quality.is_usable,
        quality.estimated_baseline_v,
        quality.high_rail_saturation_pct,
    )
    return result, quality


def plot_emg_preprocessing_comparison(
    processed_df: pd.DataFrame,
    quality: EmgQualityReport,
    output_path: Path | str,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    is_simulated: bool = True,
    title_suffix: str = "",
) -> Path:
    """Save a before-vs-after time & spectral comparison plot for EMG envelope."""
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    emg_cfg = active_config["preprocessing"]["emg"]
    ts_col = schema["timestamp_column"]

    meta = processed_df.attrs.get("emg_preprocessing", {})
    emg_col = meta.get("emg_column", schema["optional_emg_columns"][0])
    smooth_hz = meta.get("envelope_smooth_cutoff_hz", emg_cfg["envelope_smooth_cutoff_hz"])
    mod_low = meta.get("tremor_mod_low_hz", emg_cfg["tremor_mod_low_hz"])
    mod_high = meta.get("tremor_mod_high_hz", emg_cfg["tremor_mod_high_hz"])
    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else float(meta.get("fs_hz", estimate_sampling_rate_hz(processed_df, ts_col)))
    )

    t_sec = (
        processed_df[ts_col].to_numpy(dtype=float)
        - float(processed_df[ts_col].iloc[0])
    ) / 1000.0
    window_mask = (t_sec >= 2.0) & (t_sec <= 5.0) if t_sec[-1] >= 5.0 else np.ones_like(t_sec, dtype=bool)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)

    badge = "SIMULATED DATA" if is_simulated else "HARDWARE DATA"
    header = (
        f"[{badge}] MyoWare EMG Envelope Preprocessing — "
        f"LP {smooth_hz:g} Hz & Tremor Mod {mod_low:g}–{mod_high:g} Hz @ {effective_fs:.1f} Hz"
    )
    if title_suffix:
        header = f"{header}\n{title_suffix}"
    fig.suptitle(header, fontsize=12, fontweight="bold")

    # Panel 1: Raw vs. Smoothed MyoWare Envelope + resting baseline line
    axes[0].plot(
        t_sec[window_mask],
        processed_df[emg_col].to_numpy(dtype=float)[window_mask],
        label=f"Raw {emg_col} (hardware envelope + ADC noise)",
        color="#d95f02",
        alpha=0.65,
        linewidth=1.0,
    )
    axes[0].plot(
        t_sec[window_mask],
        processed_df[f"{emg_col}_smooth"].to_numpy(dtype=float)[window_mask],
        label=f"Smoothed {emg_col}_smooth (LP {smooth_hz:g} Hz, >= 0 V)",
        color="#1b9e77",
        linewidth=1.5,
    )
    axes[0].axhline(
        quality.estimated_baseline_v,
        color="#444444",
        linestyle="--",
        linewidth=1.1,
        label=f"Estimated baseline ({quality.estimated_baseline_v:.3f} V)",
    )
    axes[0].set_ylabel("Voltage (V)")
    axes[0].set_title("MyoWare Envelope Denoising & Resting Baseline (3 s window)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)

    # Panel 2: Baseline-corrected activation vs. Zero-phase AC tremor modulation
    axes[1].plot(
        t_sec[window_mask],
        processed_df[f"{emg_col}_baseline_corrected"].to_numpy(dtype=float)[window_mask],
        label=f"Baseline-corrected {emg_col}_baseline_corrected (>= 0 V)",
        color="#7570b3",
        linewidth=1.4,
    )
    axes[1].plot(
        t_sec[window_mask],
        processed_df[f"{emg_col}_tremor_mod"].to_numpy(dtype=float)[window_mask],
        label=f"Tremor modulation {emg_col}_tremor_mod ({mod_low:g}–{mod_high:g} Hz AC)",
        color="#1f78b4",
        linewidth=1.5,
    )
    axes[1].axhline(0.0, color="#888888", linewidth=0.8, alpha=0.6)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Voltage (V)")
    axes[1].set_title("Baseline-Corrected Muscle Bursts vs. Extracted AC Tremor Modulation")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=9)

    # Panel 3: One-sided FFT amplitude spectrum (0-60 Hz)
    raw = processed_df[emg_col].to_numpy(dtype=float)
    smooth = processed_df[f"{emg_col}_smooth"].to_numpy(dtype=float)
    mod = processed_df[f"{emg_col}_tremor_mod"].to_numpy(dtype=float)

    freqs = np.fft.rfftfreq(len(raw), d=1.0 / effective_fs)
    raw_spec = np.abs(np.fft.rfft(raw - np.mean(raw))) * (2.0 / len(raw))
    smooth_spec = np.abs(np.fft.rfft(smooth - np.mean(smooth))) * (2.0 / len(smooth))
    mod_spec = np.abs(np.fft.rfft(mod - np.mean(mod))) * (2.0 / len(mod))

    freq_mask = freqs <= min(60.0, effective_fs / 2.0)
    axes[2].axvspan(
        mod_low, mod_high, color="#a6cee3", alpha=0.25,
        label=f"Modulation passband ({mod_low:g}–{mod_high:g} Hz)",
    )
    axes[2].plot(
        freqs[freq_mask],
        raw_spec[freq_mask],
        label="Raw emg_v FFT (DC removed)",
        color="#d95f02",
        alpha=0.7,
        linewidth=1.1,
    )
    axes[2].plot(
        freqs[freq_mask],
        smooth_spec[freq_mask],
        label=f"Smoothed emg_v_smooth FFT (LP {smooth_hz:g} Hz)",
        color="#1b9e77",
        linestyle="--",
        linewidth=1.3,
    )
    axes[2].plot(
        freqs[freq_mask],
        mod_spec[freq_mask],
        label="Tremor modulation emg_v_tremor_mod FFT",
        color="#1f78b4",
        linewidth=1.5,
    )
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Amplitude (V)")
    axes[2].set_title("Envelope Spectrum: Preserving 3–12 Hz Tremor Modulation")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=9)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved EMG preprocessing comparison figure to %s", out_path)
    return out_path


if __name__ == "__main__":
    from src.utils.simulator import generate_synthetic_data

    cfg = load_config()
    sim_df = generate_synthetic_data(
        config=cfg,
        duration_sec=10.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        emg_baseline_v=0.30,
        emg_tremor_amp_v=0.50,
        emg_noise_std_v=0.05,
        seed=42,
    )
    # Inject a small 45 Hz ADC/mains-like interference component to show LP rejection clearly
    emg_col = cfg["schema"]["optional_emg_columns"][0]
    t_sec = sim_df[cfg["schema"]["timestamp_column"]].to_numpy(dtype=float) / 1000.0
    sim_df[emg_col] = np.clip(
        sim_df[emg_col].to_numpy(dtype=float) + 0.06 * np.sin(2.0 * np.pi * 45.0 * t_sec),
        cfg["preprocessing"]["emg"]["adc_min_v"],
        cfg["preprocessing"]["emg"]["adc_max_v"],
    )

    processed_df, quality_report = preprocess_emg_dataframe(sim_df, cfg)
    fs_used = processed_df.attrs["emg_preprocessing"]["fs_hz"]

    mod_signal = processed_df[f"{emg_col}_tremor_mod"].to_numpy(dtype=float)
    freqs = np.fft.rfftfreq(len(mod_signal), d=1.0 / fs_used)
    mod_spec = np.abs(np.fft.rfft(mod_signal))
    mod_spec[0] = 0.0
    peak_hz = float(freqs[int(np.argmax(mod_spec))])

    raw_45 = measure_frequency_amplitude(sim_df[emg_col].to_numpy(dtype=float), fs_used, 45.0)
    smooth_45 = measure_frequency_amplitude(
        processed_df[f"{emg_col}_smooth"].to_numpy(dtype=float), fs_used, 45.0
    )
    raw_6 = measure_frequency_amplitude(sim_df[emg_col].to_numpy(dtype=float), fs_used, 6.0)
    mod_6 = measure_frequency_amplitude(mod_signal, fs_used, 6.0)

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    fig_path = plot_emg_preprocessing_comparison(
        processed_df=processed_df,
        quality=quality_report,
        output_path=reports_dir / "SIM_emg_preprocessing_comparison.png",
        config=cfg,
        fs_hz=fs_used,
        is_simulated=True,
        title_suffix="Synthetic 6.0 Hz MyoWare Envelope (with 0.30 V tonic baseline + 45 Hz noise)",
    )

    print("\n--- MyoWare EMG Envelope Preprocessing Check (SIMULATED DATA) ---")
    print(f"Estimated Rate:       {fs_used:.2f} Hz")
    print(f"Usable Signal:        {quality_report.is_usable}")
    print(
        f"Voltage Range:        {quality_report.min_v:.3f} V to {quality_report.max_v:.3f} V "
        f"(std={quality_report.std_v:.4f} V)"
    )
    print(f"Estimated Baseline:   {quality_report.estimated_baseline_v:.3f} V")
    print(
        f"Rail Saturation:      high={quality_report.high_rail_saturation_pct:.2f}% "
        f"(saturated={quality_report.is_saturated}), low={quality_report.low_rail_pct:.2f}%, "
        f"flatline={quality_report.is_flatline}"
    )
    print(f"Warnings:             {quality_report.warnings}")
    print(f"6.0 Hz Amplitude:     raw={raw_6:.4f} V -> tremor_mod={mod_6:.4f} V")
    print(f"45.0 Hz Noise:        raw={raw_45:.4f} V -> smooth={smooth_45:.5f} V")
    print(f"Modulation FFT Peak:  {peak_hz:.2f} Hz (target: 6.00 Hz)")
    print(f"Saved Figure:         {fig_path}")
