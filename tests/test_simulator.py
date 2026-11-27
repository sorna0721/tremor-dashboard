"""Unit tests for src.utils.simulator."""

import numpy as np
import pandas as pd
import pytest

from src.acquisition.validator import validate_dataframe
from src.storage.file_manager import load_session
from src.utils.config_loader import get_active_columns, load_config
from src.utils.simulator import (
    ESP32_ADC_MAX_V,
    ESP32_ADC_MIN_V,
    generate_synthetic_data,
    save_simulated_session,
)


@pytest.fixture
def project_config():
    return load_config()


def _compute_rfft_spectrum(signal: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one-sided frequency axis and amplitude spectrum with DC removed."""
    centered = signal - np.mean(signal)
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs_hz)
    spectrum = np.abs(np.fft.rfft(centered)) * (2.0 / len(centered))
    spectrum[0] = 0.0
    return freqs, spectrum


def test_generate_6axis_imu_default_schema_and_validation(project_config):
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=10.0,
        tremor_freq_hz=5.0,
        seed=123,
    )

    expected_cols = get_active_columns(project_config)
    assert list(df.columns) == expected_cols
    assert len(df) == 2000  # 10 s * 200 Hz

    # Vertical axis should be centered near +1.0 g gravity offset
    assert df["az_g"].mean() == pytest.approx(1.0, abs=0.05)
    assert df["ax_g"].mean() == pytest.approx(0.0, abs=0.05)
    assert df["ay_g"].mean() == pytest.approx(0.0, abs=0.05)

    report = validate_dataframe(df, project_config)
    assert report.is_valid is True
    assert report.estimated_fs_hz == 200.0
    assert report.dropped_packet_gaps == 0
    assert report.non_monotonic_timestamps == 0
    assert report.warnings == []
    assert report.errors == []


def test_fft_detects_synthetic_6hz_tremor_peak_and_noise_components(project_config):
    fs_hz = float(project_config["hardware"]["target_sampling_rate_hz"])
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=10.0,
        tremor_freq_hz=6.0,
        accel_tremor_amp_g=0.20,
        gyro_tremor_amp_dps=30.0,
        drift_freq_hz=0.3,
        drift_amp_g=0.05,
        high_freq_noise_hz=45.0,
        high_freq_noise_amp_g=0.03,
        white_noise_std_g=0.015,
        seed=42,
    )

    # Check primary accelerometer axis (ax_g) FFT peak near 6.0 Hz
    freqs_ax, spec_ax = _compute_rfft_spectrum(df["ax_g"].to_numpy(dtype=float), fs_hz)
    peak_freq_ax = freqs_ax[int(np.argmax(spec_ax))]
    assert peak_freq_ax == pytest.approx(6.0, abs=0.15)

    # Check primary gyroscope axis (gy_dps) FFT peak near 6.0 Hz
    freqs_gy, spec_gy = _compute_rfft_spectrum(df["gy_dps"].to_numpy(dtype=float), fs_hz)
    peak_freq_gy = freqs_gy[int(np.argmax(spec_gy))]
    assert peak_freq_gy == pytest.approx(6.0, abs=0.15)

    # Verify slow 0.3 Hz posture drift and 45 Hz interference are also present
    idx_drift = int(np.argmin(np.abs(freqs_ax - 0.3)))
    idx_hf = int(np.argmin(np.abs(freqs_ax - 45.0)))
    noise_floor = float(np.median(spec_ax[(freqs_ax >= 15.0) & (freqs_ax <= 35.0)]))

    assert spec_ax[idx_drift] > noise_floor * 5.0
    assert spec_ax[idx_hf] > noise_floor * 5.0


def test_include_emg_generates_non_negative_clamped_envelope(project_config):
    fs_hz = float(project_config["hardware"]["target_sampling_rate_hz"])
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=10.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        seed=7,
    )

    emg_col = project_config["schema"]["optional_emg_columns"][0]
    assert emg_col in df.columns
    emg = df[emg_col].to_numpy(dtype=float)

    # Must stay strictly within ESP32 ADC 0.0-3.3 V bounds
    assert np.all(emg >= ESP32_ADC_MIN_V)
    assert np.all(emg <= ESP32_ADC_MAX_V)

    # MyoWare envelope tremor burst modulation should peak near 6.0 Hz
    freqs, spec = _compute_rfft_spectrum(emg, fs_hz)
    assert freqs[int(np.argmax(spec))] == pytest.approx(6.0, abs=0.15)

    # Extreme parameters must still clamp strictly to [0.0, 3.3] V
    clamped_high = generate_synthetic_data(
        config=project_config,
        duration_sec=2.0,
        include_emg=True,
        emg_baseline_v=3.1,
        emg_tremor_amp_v=1.5,
        emg_noise_std_v=0.4,
        seed=9,
    )
    clamped_low = generate_synthetic_data(
        config=project_config,
        duration_sec=2.0,
        include_emg=True,
        emg_baseline_v=0.0,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.5,
        seed=9,
    )
    assert clamped_high[emg_col].max() <= ESP32_ADC_MAX_V
    assert clamped_low[emg_col].min() >= ESP32_ADC_MIN_V


def test_save_simulated_session_labels_and_reloads_cleanly(tmp_path, project_config):
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=5.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        seed=21,
    )

    saved = save_simulated_session(
        df=df,
        config=project_config,
        session_name="6hz_emg_check",
        notes="Unit test synthetic 6 Hz IMU+EMG",
        output_dir=tmp_path,
    )

    assert saved["csv_path"].exists()
    assert saved["metadata_path"].exists()
    assert saved["csv_path"].name.startswith("SIM_")
    assert saved["metadata"]["data_source"] == "simulated"
    assert saved["metadata"]["is_simulated"] is True
    assert saved["metadata"]["hardware"]["emg_enabled"] is True
    assert "SIMULATED" in saved["metadata"]["notes"]
    assert saved["report"].is_valid is True

    loaded_df, loaded_meta, loaded_report = load_session(saved["csv_path"], project_config)
    pd.testing.assert_frame_equal(loaded_df, df)
    assert loaded_meta["is_simulated"] is True
    assert loaded_report.is_valid is True


def test_seed_reproducibility_and_zero_tremor_baseline(project_config):
    df_a = generate_synthetic_data(config=project_config, duration_sec=3.0, seed=99)
    df_b = generate_synthetic_data(config=project_config, duration_sec=3.0, seed=99)
    df_c = generate_synthetic_data(config=project_config, duration_sec=3.0, seed=100)

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a["ax_g"].equals(df_c["ax_g"])

    baseline_df = generate_synthetic_data(
        config=project_config,
        duration_sec=5.0,
        tremor_freq_hz=0.0,
        seed=5,
    )
    fs_hz = float(project_config["hardware"]["target_sampling_rate_hz"])
    freqs, spec = _compute_rfft_spectrum(baseline_df["ax_g"].to_numpy(dtype=float), fs_hz)
    idx_6hz = int(np.argmin(np.abs(freqs - 6.0)))
    assert spec[idx_6hz] < 0.02


def test_invalid_simulation_parameters_raise_value_error(project_config):
    with pytest.raises(ValueError, match="duration_sec"):
        generate_synthetic_data(config=project_config, duration_sec=0.0)

    with pytest.raises(ValueError, match="tremor_freq_hz"):
        generate_synthetic_data(config=project_config, tremor_freq_hz=-2.0)

    with pytest.raises(ValueError, match="Nyquist"):
        generate_synthetic_data(config=project_config, tremor_freq_hz=100.0)
