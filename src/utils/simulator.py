"""
Offline synthetic IMU and MyoWare EMG envelope signal simulator.

Generates physically plausible 6-axis IMU waveforms (gravity offset,
configurable tremor oscillation, slow posture drift, high-frequency vibration,
and broadband sensor noise) plus an optional non-negative MyoWare rectified
EMG envelope (clamped to the 0-3.3 V ESP32 ADC range).

All saved outputs are routed through ``save_session(..., data_source="simulated")``
so synthetic data is strictly separated from hardware recordings.
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.storage.file_manager import save_session
from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

ESP32_ADC_MIN_V = 0.0
ESP32_ADC_MAX_V = 3.3


def _validate_simulation_parameters(
    duration_sec: float,
    fs_hz: float,
    tremor_freq_hz: float,
    drift_freq_hz: float,
    high_freq_noise_hz: float,
    accel_tremor_amp_g: float,
    gyro_tremor_amp_dps: float,
    white_noise_std_g: float,
    white_noise_std_dps: float,
    emg_noise_std_v: float,
) -> int:
    """Validate physical and Nyquist constraints and return sample count."""
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")

    num_samples = int(round(duration_sec * fs_hz))
    if num_samples < 2:
        raise ValueError(
            f"Simulation must generate at least 2 samples, got {num_samples} "
            f"(duration_sec={duration_sec}, fs_hz={fs_hz})."
        )

    nyquist_hz = fs_hz / 2.0
    if tremor_freq_hz < 0 or tremor_freq_hz >= nyquist_hz:
        raise ValueError(
            f"tremor_freq_hz must satisfy 0 <= f < Nyquist ({nyquist_hz} Hz), "
            f"got {tremor_freq_hz}"
        )
    if drift_freq_hz < 0 or drift_freq_hz >= nyquist_hz:
        raise ValueError(
            f"drift_freq_hz must satisfy 0 <= f < Nyquist ({nyquist_hz} Hz), "
            f"got {drift_freq_hz}"
        )
    if high_freq_noise_hz < 0 or high_freq_noise_hz >= nyquist_hz:
        raise ValueError(
            f"high_freq_noise_hz must satisfy 0 <= f < Nyquist ({nyquist_hz} Hz), "
            f"got {high_freq_noise_hz}"
        )

    for name, value in (
        ("accel_tremor_amp_g", accel_tremor_amp_g),
        ("gyro_tremor_amp_dps", gyro_tremor_amp_dps),
        ("white_noise_std_g", white_noise_std_g),
        ("white_noise_std_dps", white_noise_std_dps),
        ("emg_noise_std_v", emg_noise_std_v),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")

    return num_samples


def generate_synthetic_data(
    config: dict[str, Any] | None = None,
    *,
    duration_sec: float = 10.0,
    fs_hz: float | None = None,
    tremor_freq_hz: float = 6.0,
    accel_tremor_amp_g: float = 0.15,
    gyro_tremor_amp_dps: float = 25.0,
    gravity_g: float = 1.0,
    drift_freq_hz: float = 0.3,
    drift_amp_g: float = 0.05,
    drift_amp_dps: float = 3.0,
    high_freq_noise_hz: float = 45.0,
    high_freq_noise_amp_g: float = 0.03,
    high_freq_noise_amp_dps: float = 4.0,
    white_noise_std_g: float = 0.015,
    white_noise_std_dps: float = 1.0,
    include_emg: bool | None = None,
    emg_baseline_v: float = 0.25,
    emg_tremor_amp_v: float = 0.45,
    emg_noise_std_v: float = 0.03,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a synthetic 6-axis IMU (and optional MyoWare EMG envelope) DataFrame.

    The IMU accelerometer and gyroscope channels combine:
    1. Static gravity offset (~1 g on the vertical axis, configurable).
    2. Sinusoidal tremor component at ``tremor_freq_hz`` (set to 0.0 for a
       no-tremor control signal), with gyroscope quadrature phase shift.
    3. Slow posture drift at ``drift_freq_hz`` (default 0.3 Hz).
    4. High-frequency interference at ``high_freq_noise_hz`` (default 45 Hz).
    5. Broadband white Gaussian sensor noise.

    When ``include_emg=True``, an additional MyoWare-style hardware rectified
    envelope channel is synthesized as a non-negative tonic baseline plus
    tremor-rate burst modulation, clamped to the 0.0-3.3 V ESP32 ADC range.

    Args:
        config: Project configuration dictionary. Loads config/settings.yaml
            when omitted.
        duration_sec: Recording duration in seconds.
        fs_hz: Sampling rate in Hz. Defaults to ``hardware.target_sampling_rate_hz``.
        tremor_freq_hz: Synthetic tremor oscillation frequency in Hz (0 for none).
        accel_tremor_amp_g: Primary-axis tremor acceleration amplitude in g.
        gyro_tremor_amp_dps: Primary-axis tremor angular velocity amplitude in deg/s.
        gravity_g: Static vertical gravity offset in g (default 1.0 g).
        drift_freq_hz: Slow posture drift frequency in Hz (default 0.3 Hz).
        drift_amp_g: Accelerometer posture drift amplitude in g.
        drift_amp_dps: Gyroscope posture drift amplitude in deg/s.
        high_freq_noise_hz: High-frequency vibration/interference frequency in Hz.
        high_freq_noise_amp_g: High-frequency accelerometer noise amplitude in g.
        high_freq_noise_amp_dps: High-frequency gyroscope noise amplitude in deg/s.
        white_noise_std_g: Standard deviation of accelerometer white noise in g.
        white_noise_std_dps: Standard deviation of gyroscope white noise in deg/s.
        include_emg: Whether to include the MyoWare EMG envelope column. Defaults
            to ``hardware.emg_enabled`` in configuration.
        emg_baseline_v: Resting muscle envelope baseline in volts.
        emg_tremor_amp_v: Peak-to-peak tremor burst modulation in volts.
        emg_noise_std_v: Standard deviation of EMG envelope noise in volts.
        seed: Random seed for reproducible noise generation (None for random).

    Returns:
        DataFrame conforming to the configured schema with monotonic timestamps.
    """
    active_config = config if config is not None else load_config()
    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else float(active_config["hardware"]["target_sampling_rate_hz"])
    )
    use_emg = (
        bool(include_emg)
        if include_emg is not None
        else bool(active_config["hardware"].get("emg_enabled", False))
    )

    num_samples = _validate_simulation_parameters(
        duration_sec=duration_sec,
        fs_hz=effective_fs,
        tremor_freq_hz=tremor_freq_hz,
        drift_freq_hz=drift_freq_hz,
        high_freq_noise_hz=high_freq_noise_hz,
        accel_tremor_amp_g=accel_tremor_amp_g,
        gyro_tremor_amp_dps=gyro_tremor_amp_dps,
        white_noise_std_g=white_noise_std_g,
        white_noise_std_dps=white_noise_std_dps,
        emg_noise_std_v=emg_noise_std_v,
    )

    schema = active_config["schema"]
    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    if len(imu_cols) != 6:
        raise ValueError(
            f"Expected 6 required IMU columns in config schema, got {len(imu_cols)}."
        )
    ax_col, ay_col, az_col, gx_col, gy_col, gz_col = imu_cols

    rng = np.random.default_rng(seed)

    t_sec = np.arange(num_samples, dtype=float) / effective_fs
    timestamps_ms = np.round(t_sec * 1000.0, 6)

    # Angular phases for each deterministic signal component
    tremor_phase = 2.0 * np.pi * tremor_freq_hz * t_sec
    drift_phase = 2.0 * np.pi * drift_freq_hz * t_sec
    hf_phase = 2.0 * np.pi * high_freq_noise_hz * t_sec

    has_tremor = tremor_freq_hz > 0.0
    accel_tremor_x = accel_tremor_amp_g * np.sin(tremor_phase) if has_tremor else 0.0
    accel_tremor_y = (
        0.6 * accel_tremor_amp_g * np.sin(tremor_phase + 0.4) if has_tremor else 0.0
    )
    accel_tremor_z = (
        0.35 * accel_tremor_amp_g * np.sin(tremor_phase + 0.8) if has_tremor else 0.0
    )

    # Gyroscope angular velocity is ~90 deg out of phase (cos) with displacement/accel
    gyro_tremor_x = (
        0.7 * gyro_tremor_amp_dps * np.cos(tremor_phase) if has_tremor else 0.0
    )
    gyro_tremor_y = (
        gyro_tremor_amp_dps * np.cos(tremor_phase + 0.25) if has_tremor else 0.0
    )
    gyro_tremor_z = (
        0.5 * gyro_tremor_amp_dps * np.cos(tremor_phase + 0.6) if has_tremor else 0.0
    )

    # 3-axis accelerometer signals (in g)
    ax = (
        accel_tremor_x
        + drift_amp_g * np.sin(drift_phase)
        + high_freq_noise_amp_g * np.sin(hf_phase)
        + rng.normal(0.0, white_noise_std_g, num_samples)
    )
    ay = (
        accel_tremor_y
        + 0.8 * drift_amp_g * np.cos(drift_phase)
        + 0.7 * high_freq_noise_amp_g * np.sin(hf_phase + 0.5)
        + rng.normal(0.0, white_noise_std_g, num_samples)
    )
    az = (
        gravity_g
        + accel_tremor_z
        + 0.5 * drift_amp_g * np.sin(drift_phase + 0.5)
        + 0.6 * high_freq_noise_amp_g * np.cos(hf_phase)
        + rng.normal(0.0, white_noise_std_g, num_samples)
    )

    # 3-axis gyroscope signals (in deg/s)
    gx = (
        gyro_tremor_x
        + 0.8 * drift_amp_dps * np.sin(drift_phase + 0.2)
        + 0.8 * high_freq_noise_amp_dps * np.sin(hf_phase + 0.3)
        + rng.normal(0.0, white_noise_std_dps, num_samples)
    )
    gy = (
        gyro_tremor_y
        + drift_amp_dps * np.cos(drift_phase)
        + high_freq_noise_amp_dps * np.sin(hf_phase)
        + rng.normal(0.0, white_noise_std_dps, num_samples)
    )
    gz = (
        gyro_tremor_z
        + 0.6 * drift_amp_dps * np.sin(drift_phase + 1.0)
        + 0.5 * high_freq_noise_amp_dps * np.cos(hf_phase + 0.7)
        + rng.normal(0.0, white_noise_std_dps, num_samples)
    )

    data: dict[str, np.ndarray] = {
        ts_col: timestamps_ms,
        ax_col: ax,
        ay_col: ay,
        az_col: az,
        gx_col: gx,
        gy_col: gy,
        gz_col: gz,
    }

    if use_emg:
        emg_cols = schema.get("optional_emg_columns", [])
        if not emg_cols:
            raise ValueError("No optional_emg_columns configured in schema.")
        emg_col = emg_cols[0]

        # Hardware rectified envelope: strictly non-negative, modulated at tremor rate
        burst_envelope = (
            emg_tremor_amp_v * 0.5 * (1.0 + np.sin(tremor_phase - 0.3))
            if has_tremor
            else 0.0
        )
        postural_tone_drift = 0.03 * np.sin(drift_phase)
        emg_raw = (
            emg_baseline_v
            + burst_envelope
            + postural_tone_drift
            + rng.normal(0.0, emg_noise_std_v, num_samples)
        )
        data[emg_col] = np.clip(emg_raw, ESP32_ADC_MIN_V, ESP32_ADC_MAX_V)

    df = pd.DataFrame(data)
    logger.info(
        "Generated synthetic dataset: %d samples @ %.1f Hz (tremor=%.2f Hz, emg=%s)",
        num_samples,
        effective_fs,
        tremor_freq_hz,
        use_emg,
    )
    return df


def save_simulated_session(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    session_name: str = "synthetic_tremor",
    notes: str = "",
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Save a synthetic DataFrame via save_session with data_source='simulated'.

    Always tags the session as simulated data and mirrors whether an optional
    EMG column is present in a non-mutating copy of ``config`` so validation
    and metadata accurately reflect the generated channels.

    Args:
        df: Synthetic sensor DataFrame produced by ``generate_synthetic_data``.
        config: Project configuration dictionary. Loads default if omitted.
        session_name: Descriptive session slug (prefixed automatically with SIM_).
        notes: Optional simulation notes (ground-truth frequency, amplitude, etc.).
        output_dir: Optional directory override (defaults to config simulated_data_dir).

    Returns:
        Dictionary returned by ``save_session`` containing csv_path,
        metadata_path, metadata, and report.
    """
    active_config = copy.deepcopy(config) if config is not None else load_config()
    emg_cols = active_config["schema"].get("optional_emg_columns", [])
    has_emg_col = bool(emg_cols) and all(col in df.columns for col in emg_cols)
    active_config["hardware"]["emg_enabled"] = has_emg_col

    prefix_tag = "[SYNTHETIC / SIMULATED DATA - NOT CLINICAL]"
    full_notes = f"{prefix_tag} {notes}".strip() if notes else prefix_tag

    return save_session(
        df=df,
        config=active_config,
        session_name=session_name,
        data_source="simulated",
        notes=full_notes,
        output_dir=output_dir,
    )


def _estimate_dominant_ac_frequency(signal: np.ndarray, fs_hz: float) -> float:
    """Compute dominant AC frequency (Hz) via one-sided FFT after DC removal."""
    centered = signal - np.mean(signal)
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs_hz)
    magnitudes = np.abs(np.fft.rfft(centered))
    if len(magnitudes) <= 1:
        return 0.0
    magnitudes[0] = 0.0  # Ignore DC bin
    return float(freqs[int(np.argmax(magnitudes))])


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and save an offline synthetic IMU/EMG tremor dataset."
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=6.0,
        help="Synthetic tremor frequency in Hz (default: 6.0).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Duration in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--amp-g",
        type=float,
        default=0.15,
        help="Primary accelerometer tremor amplitude in g (default: 0.15).",
    )
    parser.add_argument(
        "--include-emg",
        action="store_true",
        help="Include simulated non-negative MyoWare EMG envelope (0-3.3 V).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible noise (default: 42).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional session name slug.",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    cfg = load_config()
    fs_target = float(cfg["hardware"]["target_sampling_rate_hz"])

    sim_df = generate_synthetic_data(
        config=cfg,
        duration_sec=args.duration,
        tremor_freq_hz=args.freq,
        accel_tremor_amp_g=args.amp_g,
        include_emg=args.include_emg,
        seed=args.seed,
    )

    session_label = args.name or f"synthetic_{args.freq:g}hz_tremor"
    sim_notes = (
        f"tremor_freq_hz={args.freq}, accel_tremor_amp_g={args.amp_g}, "
        f"duration_sec={args.duration}, include_emg={args.include_emg}, "
        f"seed={args.seed}"
    )

    saved = save_simulated_session(
        df=sim_df,
        config=cfg,
        session_name=session_label,
        notes=sim_notes,
    )

    ax_col = cfg["schema"]["required_imu_columns"][0]
    az_col = cfg["schema"]["required_imu_columns"][2]
    dominant_hz = _estimate_dominant_ac_frequency(
        sim_df[ax_col].to_numpy(dtype=float), fs_target
    )

    print("\n--- Offline Synthetic Signal Simulator ---")
    print(f"Saved CSV:       {saved['csv_path']}")
    print(f"Saved Metadata:  {saved['metadata_path']}")
    print(
        f"Data Source:     {saved['metadata']['data_source']} "
        f"(is_simulated={saved['metadata']['is_simulated']})"
    )
    print(f"Samples:         {len(sim_df)} ({saved['report'].duration_sec} s)")
    print(f"Estimated Rate:  {saved['report'].estimated_fs_hz} Hz")
    print(f"Mean {az_col}:       {sim_df[az_col].mean():.3f} g")
    print(f"FFT Peak ({ax_col}): {dominant_hz:.2f} Hz (target: {args.freq:.2f} Hz)")
    print(f"Valid:           {saved['report'].is_valid}")
