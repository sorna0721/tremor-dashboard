"""
IMU preprocessing pipeline for the Tremor Monitoring & Analysis System.

Derives actual sampling rate from timestamps, removes DC offset / linear drift
per axis, applies a zero-phase Butterworth band-pass filter (SOS + sosfiltfilt)
across all 6 IMU axes, and computes raw and filtered accelerometer and gyroscope
vector magnitudes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.storage.file_manager import list_sessions, load_session
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def estimate_sampling_rate_hz(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp_ms",
) -> float:
    """Derive actual sampling rate (Hz) from median positive timestamp delta.

    Always preferred over assuming the nominal target rate because actual
    ESP32/IMU streaming intervals may drift from 5.0 ms.

    Args:
        df: Sensor DataFrame containing a monotonic millisecond timestamp column.
        timestamp_col: Name of the timestamp column in milliseconds.

    Returns:
        Estimated sampling rate in Hz.

    Raises:
        ValueError: If timestamp column is missing, has < 2 samples, or has no
            positive intervals.
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")
    if len(df) < 2:
        raise ValueError(
            f"Need at least 2 samples to estimate sampling rate, got {len(df)}."
        )

    timestamps = df[timestamp_col].to_numpy(dtype=float)
    if not np.all(np.isfinite(timestamps)):
        raise ValueError(f"Timestamp column '{timestamp_col}' contains non-finite values.")

    dt_ms = np.diff(timestamps)
    positive_dt = dt_ms[dt_ms > 0]
    if len(positive_dt) == 0:
        raise ValueError(
            f"No positive time intervals found in '{timestamp_col}'; cannot estimate fs."
        )

    median_dt_ms = float(np.median(positive_dt))
    return 1000.0 / median_dt_ms


def design_butterworth_bandpass_sos(
    lowcut_hz: float,
    highcut_hz: float,
    fs_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Design a Butterworth band-pass filter in second-order sections (SOS) form.

    Args:
        lowcut_hz: Lower -3 dB cutoff frequency in Hz.
        highcut_hz: Upper -3 dB cutoff frequency in Hz.
        fs_hz: Actual sampling rate in Hz.
        order: Filter order (per forward/backward pass when used with sosfiltfilt).

    Returns:
        Second-order sections filter array compatible with ``scipy.signal.sosfiltfilt``.

    Raises:
        ValueError: If sampling rate, filter order, or cutoffs violate Nyquist bounds.
    """
    if isinstance(fs_hz, bool) or not isinstance(fs_hz, (int, float)) or fs_hz <= 0:
        raise ValueError(f"fs_hz must be a positive number, got {fs_hz!r}")
    if isinstance(order, bool) or not isinstance(order, int) or not (1 <= order <= 10):
        raise ValueError(
            f"filter_order must be an integer between 1 and 10, got {order!r}"
        )
    if isinstance(lowcut_hz, bool) or not isinstance(lowcut_hz, (int, float)):
        raise ValueError(f"lowcut_hz must be a number, got {lowcut_hz!r}")
    if isinstance(highcut_hz, bool) or not isinstance(highcut_hz, (int, float)):
        raise ValueError(f"highcut_hz must be a number, got {highcut_hz!r}")

    nyquist_hz = float(fs_hz) / 2.0
    if lowcut_hz <= 0:
        raise ValueError(f"lowcut_hz must be > 0 Hz, got {lowcut_hz}")
    if lowcut_hz >= highcut_hz:
        raise ValueError(
            f"lowcut_hz ({lowcut_hz} Hz) must be strictly less than "
            f"highcut_hz ({highcut_hz} Hz)."
        )
    if highcut_hz >= nyquist_hz:
        raise ValueError(
            f"highcut_hz ({highcut_hz} Hz) must be strictly below Nyquist "
            f"({nyquist_hz} Hz for fs={fs_hz} Hz)."
        )

    sos = sp_signal.butter(
        N=order,
        Wn=[float(lowcut_hz), float(highcut_hz)],
        btype="bandpass",
        fs=float(fs_hz),
        output="sos",
    )
    return sos


def apply_zero_phase_bandpass(
    signal_1d: np.ndarray,
    fs_hz: float,
    lowcut_hz: float,
    highcut_hz: float,
    order: int = 4,
    detrend: bool = True,
) -> np.ndarray:
    """Remove DC offset/trend and apply zero-phase Butterworth band-pass filtering.

    Uses ``sosfiltfilt`` (forward + backward filtering) so tremor waveform phase
    is preserved (zero phase distortion) while doubling out-of-band roll-off.

    Args:
        signal_1d: 1D numeric signal array.
        fs_hz: Actual sampling rate in Hz.
        lowcut_hz: Lower cutoff frequency in Hz.
        highcut_hz: Upper cutoff frequency in Hz.
        order: Butterworth filter order per pass.
        detrend: If True, removes linear trend (and mean); otherwise removes mean.

    Returns:
        Zero-phase band-pass filtered 1D float array of identical length.

    Raises:
        ValueError: If input is not 1D, has non-finite values, or is too short
            for zero-phase edge padding.
    """
    arr = np.asarray(signal_1d, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input signal contains NaN or infinite values.")

    sos = design_butterworth_bandpass_sos(
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        fs_hz=fs_hz,
        order=order,
    )

    # scipy.signal.sosfiltfilt requires length > padlen (default 3 * (2*n_sections + 1))
    min_required = 3 * (2 * sos.shape[0] + 1) + 1
    if len(arr) < min_required:
        raise ValueError(
            f"Signal length ({len(arr)} samples) is too short for zero-phase "
            f"order-{order} band-pass filter (requires at least {min_required} samples)."
        )

    centered = sp_signal.detrend(arr, type="linear") if detrend else (arr - np.mean(arr))
    filtered = sp_signal.sosfiltfilt(sos, centered)
    return np.asarray(filtered, dtype=float)


def compute_vector_magnitude(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    z: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute sample-wise 3D Euclidean vector norm sqrt(x^2 + y^2 + z^2)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    return np.sqrt(x_arr**2 + y_arr**2 + z_arr**2)


def preprocess_imu_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    lowcut_hz: float | None = None,
    highcut_hz: float | None = None,
    filter_order: int | None = None,
    detrend: bool | None = None,
) -> pd.DataFrame:
    """Run the full 6-axis IMU preprocessing pipeline on a sensor DataFrame.

    Steps:
    1. Derive actual ``fs_hz`` from ``timestamp_ms`` unless explicitly supplied.
    2. Remove DC offset / linear drift and apply zero-phase Butterworth band-pass
       filtering to each of the 6 IMU axes (``<col>_filt``).
    3. Compute raw and filtered 3D vector magnitudes:
       ``accel_mag_raw_g``, ``accel_mag_filt_g``,
       ``gyro_mag_raw_dps``, ``gyro_mag_filt_dps``.

    Args:
        df: Input DataFrame containing timestamp and 6 required IMU columns.
        config: Validated project configuration dictionary. Loads default if omitted.
        fs_hz: Optional sampling rate override (e.g., from ``ValidationReport.estimated_fs_hz``).
            When omitted, derived directly from the DataFrame's timestamp column.
        lowcut_hz: Optional lower cutoff override (defaults to config preprocessing.imu).
        highcut_hz: Optional upper cutoff override (defaults to config preprocessing.imu).
        filter_order: Optional Butterworth order override.
        detrend: Optional detrend flag override.

    Returns:
        New DataFrame containing original columns, filtered IMU axes, and raw/filtered
        vector magnitudes. Preprocessing parameters are recorded in
        ``result.attrs["imu_preprocessing"]``.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    imu_cfg = active_config["preprocessing"]["imu"]

    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    if len(imu_cols) != 6:
        raise ValueError(
            f"Expected 6 required IMU columns in config schema, got {len(imu_cols)}."
        )

    missing_cols = [col for col in imu_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required IMU columns: {missing_cols}")

    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else estimate_sampling_rate_hz(df, timestamp_col=ts_col)
    )
    effective_low = (
        float(lowcut_hz)
        if lowcut_hz is not None
        else float(imu_cfg["bandpass_low_hz"])
    )
    effective_high = (
        float(highcut_hz)
        if highcut_hz is not None
        else float(imu_cfg["bandpass_high_hz"])
    )
    effective_order = (
        int(filter_order)
        if filter_order is not None
        else int(imu_cfg["filter_order"])
    )
    effective_detrend = (
        bool(detrend)
        if detrend is not None
        else bool(imu_cfg.get("detrend_before_filter", True))
    )

    result = df.copy()
    filtered_cols: list[str] = []

    for col in imu_cols:
        filt_col = f"{col}_filt"
        result[filt_col] = apply_zero_phase_bandpass(
            result[col].to_numpy(dtype=float),
            fs_hz=effective_fs,
            lowcut_hz=effective_low,
            highcut_hz=effective_high,
            order=effective_order,
            detrend=effective_detrend,
        )
        filtered_cols.append(filt_col)

    ax_col, ay_col, az_col, gx_col, gy_col, gz_col = imu_cols
    result["accel_mag_raw_g"] = compute_vector_magnitude(
        result[ax_col], result[ay_col], result[az_col]
    )
    result["accel_mag_filt_g"] = compute_vector_magnitude(
        result[f"{ax_col}_filt"],
        result[f"{ay_col}_filt"],
        result[f"{az_col}_filt"],
    )
    result["gyro_mag_raw_dps"] = compute_vector_magnitude(
        result[gx_col], result[gy_col], result[gz_col]
    )
    result["gyro_mag_filt_dps"] = compute_vector_magnitude(
        result[f"{gx_col}_filt"],
        result[f"{gy_col}_filt"],
        result[f"{gz_col}_filt"],
    )

    result.attrs["imu_preprocessing"] = {
        "fs_hz": round(effective_fs, 4),
        "lowcut_hz": effective_low,
        "highcut_hz": effective_high,
        "filter_order": effective_order,
        "detrend": effective_detrend,
        "filtered_columns": filtered_cols,
        "magnitude_columns": [
            "accel_mag_raw_g",
            "accel_mag_filt_g",
            "gyro_mag_raw_dps",
            "gyro_mag_filt_dps",
        ],
    }

    logger.info(
        "Preprocessed 6-axis IMU (%d samples @ %.2f Hz, Butterworth %.2f-%.2f Hz, order=%d)",
        len(result),
        effective_fs,
        effective_low,
        effective_high,
        effective_order,
    )
    return result


def measure_frequency_amplitude(
    signal_1d: np.ndarray,
    fs_hz: float,
    target_freq_hz: float,
) -> float:
    """Measure one-sided FFT amplitude at the bin closest to ``target_freq_hz``.

    For ``target_freq_hz == 0.0``, returns the exact DC offset magnitude ``abs(mean)``.
    """
    arr = np.asarray(signal_1d, dtype=float)
    if target_freq_hz == 0.0:
        return float(abs(np.mean(arr)))

    freqs = np.fft.rfftfreq(len(arr), d=1.0 / fs_hz)
    spectrum = np.abs(np.fft.rfft(arr)) * (2.0 / len(arr))
    idx = int(np.argmin(np.abs(freqs - target_freq_hz)))
    return float(spectrum[idx])


def compute_attenuation_summary(
    raw_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    fs_hz: float,
    ac_axis: str = "ax_g",
    gravity_axis: str = "az_g",
    probe_freqs_hz: tuple[float, ...] = (0.3, 6.0, 45.0),
) -> list[dict[str, float | str]]:
    """Compare raw vs. filtered amplitudes at DC gravity and key AC frequencies."""
    rows: list[dict[str, float | str]] = []

    # 0 Hz static gravity on vertical axis
    raw_dc = measure_frequency_amplitude(
        raw_df[gravity_axis].to_numpy(dtype=float), fs_hz, 0.0
    )
    filt_dc = measure_frequency_amplitude(
        processed_df[f"{gravity_axis}_filt"].to_numpy(dtype=float), fs_hz, 0.0
    )
    dc_db = 20.0 * np.log10(max(filt_dc, 1e-12) / max(raw_dc, 1e-12))
    rows.append(
        {
            "component": f"0.0 Hz DC/Gravity ({gravity_axis})",
            "freq_hz": 0.0,
            "raw_amp": raw_dc,
            "filt_amp": filt_dc,
            "change_db": float(dc_db),
        }
    )

    for freq in probe_freqs_hz:
        raw_amp = measure_frequency_amplitude(
            raw_df[ac_axis].to_numpy(dtype=float), fs_hz, freq
        )
        filt_amp = measure_frequency_amplitude(
            processed_df[f"{ac_axis}_filt"].to_numpy(dtype=float), fs_hz, freq
        )
        change_db = 20.0 * np.log10(max(filt_amp, 1e-12) / max(raw_amp, 1e-12))
        rows.append(
            {
                "component": f"{freq:.1f} Hz ({ac_axis})",
                "freq_hz": freq,
                "raw_amp": raw_amp,
                "filt_amp": filt_amp,
                "change_db": float(change_db),
            }
        )

    return rows


def plot_imu_preprocessing_comparison(
    processed_df: pd.DataFrame,
    output_path: Path | str,
    config: dict[str, Any] | None = None,
    *,
    fs_hz: float | None = None,
    is_simulated: bool = True,
    title_suffix: str = "",
) -> Path:
    """Save a before-vs-after time & frequency comparison figure for IMU filtering.

    Args:
        processed_df: Output DataFrame from ``preprocess_imu_dataframe``.
        output_path: Destination image path (e.g., reports/SIM_imu_preprocessing.png).
        config: Project config dictionary; loads default if omitted.
        fs_hz: Sampling rate in Hz; inferred from attrs or timestamps if omitted.
        is_simulated: Explicitly stamps 'SIMULATED DATA' banner when True.
        title_suffix: Optional filename/session label appended to figure title.

    Returns:
        Path to the saved PNG figure.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    ts_col = schema["timestamp_column"]
    ax_col, _, az_col, _, gy_col, _ = schema["required_imu_columns"]
    meta = processed_df.attrs.get("imu_preprocessing", {})
    low_hz = meta.get("lowcut_hz", active_config["preprocessing"]["imu"]["bandpass_low_hz"])
    high_hz = meta.get("highcut_hz", active_config["preprocessing"]["imu"]["bandpass_high_hz"])
    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else float(meta.get("fs_hz", estimate_sampling_rate_hz(processed_df, ts_col)))
    )

    t_sec = (
        processed_df[ts_col].to_numpy(dtype=float)
        - float(processed_df[ts_col].iloc[0])
    ) / 1000.0

    # Show a crisp 3-second interior window for time-domain readability
    if t_sec[-1] >= 5.0:
        window_mask = (t_sec >= 2.0) & (t_sec <= 5.0)
    else:
        window_mask = np.ones_like(t_sec, dtype=bool)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)

    data_badge = "SIMULATED DATA" if is_simulated else "HARDWARE DATA"
    header = (
        f"[{data_badge}] IMU Preprocessing Comparison — "
        f"Zero-Phase Butterworth {low_hz:g}–{high_hz:g} Hz @ {effective_fs:.1f} Hz"
    )
    if title_suffix:
        header = f"{header}\n{title_suffix}"
    fig.suptitle(header, fontsize=12, fontweight="bold")

    # Panel 1: Vertical axis (az_g) showing ~1 g gravity removal
    axes[0].plot(
        t_sec[window_mask],
        processed_df[az_col].to_numpy(dtype=float)[window_mask],
        label=f"Raw {az_col} (includes ~1 g gravity + drift + noise)",
        alpha=0.7,
        color="#d95f02",
        linewidth=1.1,
    )
    axes[0].plot(
        t_sec[window_mask],
        processed_df[f"{az_col}_filt"].to_numpy(dtype=float)[window_mask],
        label=f"Filtered {az_col}_filt (gravity removed)",
        color="#1b9e77",
        linewidth=1.4,
    )
    axes[0].set_ylabel("Acceleration (g)")
    axes[0].set_title(f"Gravity & Drift Removal ({az_col}, 3 s window)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)

    # Panel 2: Primary tremor axis (ax_g) showing 6 Hz preservation & 45 Hz noise removal
    axes[1].plot(
        t_sec[window_mask],
        processed_df[ax_col].to_numpy(dtype=float)[window_mask],
        label=f"Raw {ax_col}",
        alpha=0.6,
        color="#7570b3",
        linewidth=1.0,
    )
    axes[1].plot(
        t_sec[window_mask],
        processed_df[f"{ax_col}_filt"].to_numpy(dtype=float)[window_mask],
        label=f"Filtered {ax_col}_filt (zero-phase)",
        color="#1f78b4",
        linewidth=1.5,
    )
    axes[1].plot(
        t_sec[window_mask],
        processed_df["accel_mag_filt_g"].to_numpy(dtype=float)[window_mask],
        label="Filtered 3D Magnitude (accel_mag_filt_g)",
        color="#e7298a",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Acceleration (g)")
    axes[1].set_title(f"Tremor Preservation & High-Frequency Denoising ({ax_col} & 3D Norm)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=9)

    # Panel 3: One-sided FFT amplitude spectrum (0-60 Hz)
    raw_ax = processed_df[ax_col].to_numpy(dtype=float)
    filt_ax = processed_df[f"{ax_col}_filt"].to_numpy(dtype=float)
    freqs = np.fft.rfftfreq(len(raw_ax), d=1.0 / effective_fs)
    raw_spec = np.abs(np.fft.rfft(raw_ax - np.mean(raw_ax))) * (2.0 / len(raw_ax))
    filt_spec = np.abs(np.fft.rfft(filt_ax - np.mean(filt_ax))) * (2.0 / len(filt_ax))

    freq_mask = freqs <= min(60.0, effective_fs / 2.0)
    axes[2].axvspan(
        low_hz, high_hz, color="#a6cee3", alpha=0.25, label=f"Passband ({low_hz:g}–{high_hz:g} Hz)"
    )
    axes[2].plot(
        freqs[freq_mask],
        raw_spec[freq_mask],
        label=f"Raw {ax_col} FFT (DC removed)",
        color="#d95f02",
        alpha=0.75,
        linewidth=1.2,
    )
    axes[2].plot(
        freqs[freq_mask],
        filt_spec[freq_mask],
        label=f"Filtered {ax_col}_filt FFT",
        color="#1f78b4",
        linewidth=1.5,
    )
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Amplitude (g)")
    axes[2].set_title(
        f"Frequency-Domain Effect ({ax_col} | Gyro peak reference: {gy_col}_filt)"
    )
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=9)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved IMU preprocessing comparison figure to %s", out_path)
    return out_path


def _find_latest_simulated_6hz_file(config: dict[str, Any]) -> Path:
    """Locate the newest simulated 6 Hz tremor CSV in data/simulated/."""
    sim_dir = PROJECT_ROOT / config["paths"]["simulated_data_dir"]
    all_sessions = list_sessions(sim_dir)
    matching = [p for p in all_sessions if "6hz" in p.name.lower()]
    if matching:
        return matching[0]
    if all_sessions:
        return all_sessions[0]
    raise FileNotFoundError(
        f"No simulated CSV files found in {sim_dir}. "
        "Run 'python -m src.utils.simulator' first."
    )


if __name__ == "__main__":
    cfg = load_config()
    csv_path = _find_latest_simulated_6hz_file(cfg)
    raw_df, metadata, report = load_session(csv_path, cfg)

    # Prefer validated estimated sampling rate from timestamps
    fs_used = report.estimated_fs_hz if report.estimated_fs_hz > 0 else None
    processed_df = preprocess_imu_dataframe(raw_df, cfg, fs_hz=fs_used)
    effective_fs = processed_df.attrs["imu_preprocessing"]["fs_hz"]

    ax_col = cfg["schema"]["required_imu_columns"][0]
    az_col = cfg["schema"]["required_imu_columns"][2]
    summary_rows = compute_attenuation_summary(
        raw_df=raw_df,
        processed_df=processed_df,
        fs_hz=effective_fs,
        ac_axis=ax_col,
        gravity_axis=az_col,
    )

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    fig_path = plot_imu_preprocessing_comparison(
        processed_df=processed_df,
        output_path=reports_dir / "SIM_imu_preprocessing_comparison.png",
        config=cfg,
        fs_hz=effective_fs,
        is_simulated=bool(metadata.get("is_simulated", True)),
        title_suffix=f"Source: {csv_path.name}",
    )

    print("\n--- IMU Preprocessing Pipeline Verification (SIMULATED DATA) ---")
    print(f"Input Session:    {csv_path.name} (is_simulated={metadata.get('is_simulated')})")
    print(f"Validation:       is_valid={report.is_valid}, estimated_fs={effective_fs:.2f} Hz")
    print(
        f"Filter Config:    Butterworth order={cfg['preprocessing']['imu']['filter_order']} "
        f"(zero-phase SOS), passband={cfg['preprocessing']['imu']['bandpass_low_hz']}-"
        f"{cfg['preprocessing']['imu']['bandpass_high_hz']} Hz"
    )
    print("\nFrequency Attenuation Summary:")
    print(f"  {'Component':<30} {'Raw':>10} {'Filtered':>10} {'Change (dB)':>12}")
    for row in summary_rows:
        print(
            f"  {row['component']:<30} {row['raw_amp']:>10.5f} "
            f"{row['filt_amp']:>10.5f} {row['change_db']:>11.2f} dB"
        )

    print("\nVector Magnitude Summary:")
    print(
        f"  accel_mag_raw_g  mean={processed_df['accel_mag_raw_g'].mean():.4f} g | "
        f"accel_mag_filt_g mean={processed_df['accel_mag_filt_g'].mean():.4f} g"
    )
    print(
        f"  gyro_mag_raw_dps mean={processed_df['gyro_mag_raw_dps'].mean():.2f} deg/s | "
        f"gyro_mag_filt_dps mean={processed_df['gyro_mag_filt_dps'].mean():.2f} deg/s"
    )
    print(f"\nSaved Comparison Figure: {fig_path}")
