"""Unit tests for src.preprocessing.imu_preprocessor and preprocessing config validation."""

import copy

import numpy as np
import pytest

from src.preprocessing.imu_preprocessor import (
    apply_zero_phase_bandpass,
    compute_attenuation_summary,
    compute_vector_magnitude,
    design_butterworth_bandpass_sos,
    estimate_sampling_rate_hz,
    measure_frequency_amplitude,
    plot_imu_preprocessing_comparison,
    preprocess_imu_dataframe,
)
from src.utils.config_loader import _validate_config, load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def test_config_loader_validates_imu_preprocessing_section(project_config):
    imu_cfg = project_config["preprocessing"]["imu"]
    assert imu_cfg["bandpass_low_hz"] == 1.5
    assert imu_cfg["bandpass_high_hz"] == 20.0
    assert imu_cfg["filter_order"] == 4
    assert imu_cfg["detrend_before_filter"] is True

    # Invalid: high >= Nyquist (100 Hz at 200 Hz target fs)
    bad_nyquist = copy.deepcopy(project_config)
    bad_nyquist["preprocessing"]["imu"]["bandpass_high_hz"] = 100.0
    with pytest.raises(ValueError, match="Nyquist"):
        _validate_config(bad_nyquist)

    # Invalid: low >= high
    bad_order_cutoffs = copy.deepcopy(project_config)
    bad_order_cutoffs["preprocessing"]["imu"]["bandpass_low_hz"] = 25.0
    with pytest.raises(ValueError, match="bandpass_low_hz"):
        _validate_config(bad_order_cutoffs)

    # Invalid: filter_order out of bounds
    bad_filter_order = copy.deepcopy(project_config)
    bad_filter_order["preprocessing"]["imu"]["filter_order"] = 0
    with pytest.raises(ValueError, match="filter_order"):
        _validate_config(bad_filter_order)


def test_bandpass_attenuates_gravity_drift_45hz_and_preserves_6hz(project_config):
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=10.0,
        tremor_freq_hz=6.0,
        accel_tremor_amp_g=0.20,
        gyro_tremor_amp_dps=30.0,
        gravity_g=1.0,
        drift_freq_hz=0.3,
        drift_amp_g=0.08,
        high_freq_noise_hz=45.0,
        high_freq_noise_amp_g=0.06,
        white_noise_std_g=0.01,
        seed=42,
    )

    processed = preprocess_imu_dataframe(df, project_config)
    fs_hz = processed.attrs["imu_preprocessing"]["fs_hz"]
    assert fs_hz == pytest.approx(200.0, abs=0.01)

    # 1) Static ~1.0 g gravity on az_g must be eliminated
    assert abs(df["az_g"].mean() - 1.0) < 0.05
    assert abs(processed["az_g_filt"].mean()) < 1e-3

    # 2) Measure frequency amplitudes before and after filtering on ax_g
    raw_03 = measure_frequency_amplitude(df["ax_g"].to_numpy(), fs_hz, 0.3)
    filt_03 = measure_frequency_amplitude(processed["ax_g_filt"].to_numpy(), fs_hz, 0.3)
    assert filt_03 < raw_03 * 0.05  # > 95% attenuation of 0.3 Hz posture drift

    raw_45 = measure_frequency_amplitude(df["ax_g"].to_numpy(), fs_hz, 45.0)
    filt_45 = measure_frequency_amplitude(processed["ax_g_filt"].to_numpy(), fs_hz, 45.0)
    assert filt_45 < raw_45 * 0.05  # > 95% attenuation of 45 Hz noise

    # 3) 6.0 Hz tremor amplitude and spectral peak must be preserved
    raw_6 = measure_frequency_amplitude(df["ax_g"].to_numpy(), fs_hz, 6.0)
    filt_6 = measure_frequency_amplitude(processed["ax_g_filt"].to_numpy(), fs_hz, 6.0)
    assert filt_6 == pytest.approx(raw_6, rel=0.05)

    freqs = np.fft.rfftfreq(len(processed), d=1.0 / fs_hz)
    ax_spec = np.abs(np.fft.rfft(processed["ax_g_filt"].to_numpy()))
    gy_spec = np.abs(np.fft.rfft(processed["gy_dps_filt"].to_numpy()))
    assert freqs[int(np.argmax(ax_spec))] == pytest.approx(6.0, abs=0.15)
    assert freqs[int(np.argmax(gy_spec))] == pytest.approx(6.0, abs=0.15)

    # Helper summary reports negative dB for gravity/drift/45Hz and near 0 dB for 6 Hz
    summary = compute_attenuation_summary(df, processed, fs_hz)
    by_freq = {row["freq_hz"]: row["change_db"] for row in summary}
    assert by_freq[0.0] < -40.0
    assert by_freq[0.3] < -25.0
    assert by_freq[45.0] < -25.0
    assert abs(by_freq[6.0]) < 1.0


def test_zero_phase_filter_preserves_phase_with_zero_sample_lag():
    fs_hz = 200.0
    t = np.arange(0, 10.0, 1.0 / fs_hz)
    pure_6hz = 0.25 * np.sin(2.0 * np.pi * 6.0 * t + 0.4)
    contaminated = (
        1.0
        + pure_6hz
        + 0.10 * np.sin(2.0 * np.pi * 0.3 * t)
        + 0.08 * np.sin(2.0 * np.pi * 45.0 * t)
    )

    filtered = apply_zero_phase_bandpass(
        contaminated,
        fs_hz=fs_hz,
        lowcut_hz=1.5,
        highcut_hz=20.0,
        order=4,
        detrend=True,
    )

    # Exclude 1 s edge margins to inspect steady-state phase alignment
    ref_mid = pure_6hz[200:-200]
    filt_mid = filtered[200:-200]

    corr = np.correlate(filt_mid, ref_mid, mode="full")
    lags = np.arange(-len(ref_mid) + 1, len(ref_mid))
    best_lag_samples = int(lags[int(np.argmax(corr))])

    assert best_lag_samples == 0
    pearson_r = float(np.corrcoef(ref_mid, filt_mid)[0, 1])
    assert pearson_r > 0.999


def test_vector_magnitudes_match_exact_euclidean_norms(project_config):
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=5.0,
        tremor_freq_hz=6.0,
        seed=11,
    )
    processed = preprocess_imu_dataframe(df, project_config)

    expected_acc_raw = np.sqrt(df["ax_g"] ** 2 + df["ay_g"] ** 2 + df["az_g"] ** 2)
    expected_acc_filt = np.sqrt(
        processed["ax_g_filt"] ** 2
        + processed["ay_g_filt"] ** 2
        + processed["az_g_filt"] ** 2
    )
    expected_gyro_raw = np.sqrt(
        df["gx_dps"] ** 2 + df["gy_dps"] ** 2 + df["gz_dps"] ** 2
    )
    expected_gyro_filt = np.sqrt(
        processed["gx_dps_filt"] ** 2
        + processed["gy_dps_filt"] ** 2
        + processed["gz_dps_filt"] ** 2
    )

    np.testing.assert_allclose(processed["accel_mag_raw_g"], expected_acc_raw)
    np.testing.assert_allclose(processed["accel_mag_filt_g"], expected_acc_filt)
    np.testing.assert_allclose(processed["gyro_mag_raw_dps"], expected_gyro_raw)
    np.testing.assert_allclose(processed["gyro_mag_filt_dps"], expected_gyro_filt)

    # Raw accel norm includes ~1 g gravity; filtered norm contains only dynamic tremor
    assert processed["accel_mag_raw_g"].mean() == pytest.approx(1.0, abs=0.1)
    assert processed["accel_mag_filt_g"].mean() < 0.3

    # Direct helper check on a known 3-4-5 triangle
    norm = compute_vector_magnitude(np.array([3.0]), np.array([4.0]), np.array([0.0]))
    assert norm[0] == pytest.approx(5.0)


def test_sampling_rate_derived_from_timestamps_when_not_200hz(project_config):
    # Simulate a 100 Hz stream (10 ms interval) rather than nominal 200 Hz
    df_100hz = generate_synthetic_data(
        config=project_config,
        duration_sec=8.0,
        fs_hz=100.0,
        tremor_freq_hz=6.0,
        high_freq_noise_hz=35.0,
        seed=17,
    )

    estimated = estimate_sampling_rate_hz(df_100hz)
    assert estimated == pytest.approx(100.0, abs=0.01)

    processed = preprocess_imu_dataframe(df_100hz, project_config)
    assert processed.attrs["imu_preprocessing"]["fs_hz"] == pytest.approx(100.0, abs=0.01)

    freqs = np.fft.rfftfreq(len(processed), d=1.0 / 100.0)
    spec = np.abs(np.fft.rfft(processed["ax_g_filt"].to_numpy()))
    assert freqs[int(np.argmax(spec))] == pytest.approx(6.0, abs=0.2)


def test_invalid_filter_cutoffs_and_inputs_raise_value_error():
    with pytest.raises(ValueError, match="Nyquist"):
        design_butterworth_bandpass_sos(lowcut_hz=1.5, highcut_hz=100.0, fs_hz=200.0)

    with pytest.raises(ValueError, match="strictly less"):
        design_butterworth_bandpass_sos(lowcut_hz=20.0, highcut_hz=15.0, fs_hz=200.0)

    with pytest.raises(ValueError, match="strictly less"):
        design_butterworth_bandpass_sos(lowcut_hz=5.0, highcut_hz=5.0, fs_hz=200.0)

    with pytest.raises(ValueError, match="lowcut_hz"):
        design_butterworth_bandpass_sos(lowcut_hz=0.0, highcut_hz=20.0, fs_hz=200.0)

    with pytest.raises(ValueError, match="filter_order"):
        design_butterworth_bandpass_sos(
            lowcut_hz=1.5, highcut_hz=20.0, fs_hz=200.0, order=0
        )

    with pytest.raises(ValueError, match="too short"):
        apply_zero_phase_bandpass(
            np.zeros(10), fs_hz=200.0, lowcut_hz=1.5, highcut_hz=20.0
        )

    with pytest.raises(ValueError, match="NaN"):
        bad = np.zeros(100)
        bad[10] = np.nan
        apply_zero_phase_bandpass(bad, fs_hz=200.0, lowcut_hz=1.5, highcut_hz=20.0)


def test_plot_imu_preprocessing_comparison_writes_png(tmp_path, project_config):
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=5.0,
        tremor_freq_hz=6.0,
        seed=3,
    )
    processed = preprocess_imu_dataframe(df, project_config)
    out_file = plot_imu_preprocessing_comparison(
        processed,
        output_path=tmp_path / "SIM_test_plot.png",
        config=project_config,
        is_simulated=True,
    )
    assert out_file.exists()
    assert out_file.stat().st_size > 10_000
