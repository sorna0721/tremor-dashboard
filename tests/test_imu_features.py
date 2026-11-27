"""Unit tests for src.features.imu_features and features config validation."""

import copy

import numpy as np
import pandas as pd
import pytest

from src.features.imu_features import (
    compute_summed_3d_psd,
    extract_imu_features,
    segment_windows,
    summarize_imu_features,
)
from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
from src.utils.config_loader import _validate_config, load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def test_config_loader_validates_features_section(project_config):
    feat_cfg = project_config["features"]
    assert feat_cfg["window_sec"] == 4.0
    assert feat_cfg["overlap_ratio"] == 0.5
    assert feat_cfg["tremor_band_low_hz"] == 3.0
    assert feat_cfg["tremor_band_high_hz"] == 12.0
    assert feat_cfg["analysis_band_low_hz"] == 1.5
    assert feat_cfg["analysis_band_high_hz"] == 20.0

    bad_window = copy.deepcopy(project_config)
    bad_window["features"]["window_sec"] = 0.0
    with pytest.raises(ValueError, match="window_sec"):
        _validate_config(bad_window)

    bad_overlap = copy.deepcopy(project_config)
    bad_overlap["features"]["overlap_ratio"] = 1.0
    with pytest.raises(ValueError, match="overlap_ratio"):
        _validate_config(bad_overlap)

    bad_band = copy.deepcopy(project_config)
    bad_band["features"]["tremor_band_high_hz"] = 25.0
    with pytest.raises(ValueError, match="tremor band"):
        _validate_config(bad_band)

    bad_nyquist = copy.deepcopy(project_config)
    bad_nyquist["features"]["analysis_band_high_hz"] = 100.0
    with pytest.raises(ValueError, match="Nyquist"):
        _validate_config(bad_nyquist)


def test_segment_windows_exact_count_overlap_and_short_recording_error():
    # 10 s @ 200 Hz = 2000 samples; 4.0 s window = 800 samples; 50% overlap -> step 400
    df_10s = pd.DataFrame({"timestamp_ms": np.arange(0, 2000, dtype=float) * 5.0})
    windows = segment_windows(df_10s, fs_hz=200.0, window_sec=4.0, overlap_ratio=0.5)
    assert len(windows) == 4
    assert [(s, e) for s, e, _ in windows] == [
        (0, 800),
        (400, 1200),
        (800, 1600),
        (1200, 2000),
    ]

    # 12 s @ 200 Hz = 2400 samples; 4.0 s window, 0% overlap -> 3 exact windows
    df_12s = pd.DataFrame({"timestamp_ms": np.arange(0, 2400, dtype=float) * 5.0})
    non_overlap = segment_windows(df_12s, fs_hz=200.0, window_sec=4.0, overlap_ratio=0.0)
    assert len(non_overlap) == 3
    assert [(s, e) for s, e, _ in non_overlap] == [(0, 800), (800, 1600), (1600, 2400)]

    # 3.0 s @ 200 Hz = 600 samples < 800-sample window -> clear ValueError
    df_short = pd.DataFrame({"timestamp_ms": np.arange(0, 600, dtype=float) * 5.0})
    with pytest.raises(ValueError, match="shorter than one"):
        segment_windows(df_short, fs_hz=200.0, window_sec=4.0, overlap_ratio=0.5)

    with pytest.raises(ValueError, match="overlap_ratio"):
        segment_windows(df_10s, fs_hz=200.0, window_sec=4.0, overlap_ratio=1.0)


def test_6hz_tremor_recovers_6hz_not_12hz_and_is_rotation_invariant(project_config):
    raw_df = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        accel_tremor_amp_g=0.20,
        gyro_tremor_amp_dps=30.0,
        seed=42,
    )
    proc_df = preprocess_imu_dataframe(raw_df, project_config)
    feats = extract_imu_features(proc_df, project_config)
    summary = summarize_imu_features(feats)

    # 12 s @ 200 Hz with 4 s window and 50% overlap -> 5 windows
    assert len(feats) == 5
    assert summary["num_windows"] == 5

    # Dominant frequency must be ~6.0 Hz (NOT 12.0 Hz from magnitude rectification)
    assert np.allclose(feats["accel_dom_freq_hz"], 6.0, atol=0.25)
    assert np.allclose(feats["gyro_dom_freq_hz"], 6.0, atol=0.25)
    assert summary["accel_freq_stability_std_hz"] < 0.25
    assert summary["gyro_freq_stability_std_hz"] < 0.25

    # High tremor-band spectral concentration and low spectral entropy
    assert summary["mean_accel_tremor_power_ratio"] > 0.85
    assert summary["mean_gyro_tremor_power_ratio"] > 0.85
    assert summary["mean_accel_spectral_entropy"] < 0.45
    assert summary["mean_gyro_spectral_entropy"] < 0.45

    # Verify exact 45-degree rotation invariance in the X-Y plane
    rotated_df = proc_df.copy()
    theta = np.deg2rad(45.0)
    c, s = np.cos(theta), np.sin(theta)

    ax = proc_df["ax_g_filt"].to_numpy()
    ay = proc_df["ay_g_filt"].to_numpy()
    rotated_df["ax_g_filt"] = c * ax - s * ay
    rotated_df["ay_g_filt"] = s * ax + c * ay

    gx = proc_df["gx_dps_filt"].to_numpy()
    gy = proc_df["gy_dps_filt"].to_numpy()
    rotated_df["gx_dps_filt"] = c * gx - s * gy
    rotated_df["gy_dps_filt"] = s * gx + c * gy

    rot_feats = extract_imu_features(rotated_df, project_config)
    for col in (
        "accel_rms_g",
        "accel_peak_g",
        "accel_mag_std_g",
        "accel_energy_g2",
        "accel_dom_freq_hz",
        "accel_tremor_power_g2",
        "accel_tremor_power_ratio",
        "accel_spectral_entropy",
        "gyro_rms_dps",
        "gyro_peak_dps",
        "gyro_mag_std_dps",
        "gyro_energy_dps2",
        "gyro_dom_freq_hz",
        "gyro_tremor_power_dps2",
        "gyro_tremor_power_ratio",
        "gyro_spectral_entropy",
    ):
        np.testing.assert_allclose(rot_feats[col], feats[col], rtol=1e-6, atol=1e-9)


def test_tremor_separates_cleanly_from_no_tremor_white_noise_baseline(project_config):
    tremor_raw = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        accel_tremor_amp_g=0.18,
        gyro_tremor_amp_dps=28.0,
        seed=7,
    )
    baseline_raw = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        seed=7,
    )

    tremor_summary = summarize_imu_features(
        extract_imu_features(preprocess_imu_dataframe(tremor_raw, project_config), project_config)
    )
    baseline_summary = summarize_imu_features(
        extract_imu_features(preprocess_imu_dataframe(baseline_raw, project_config), project_config)
    )

    # Higher 3D RMS and SMA for tremor vs. quiet resting noise
    assert tremor_summary["mean_accel_rms_g"] > baseline_summary["mean_accel_rms_g"] * 5.0
    assert tremor_summary["mean_gyro_rms_dps"] > baseline_summary["mean_gyro_rms_dps"] * 5.0
    assert tremor_summary["mean_accel_sma_g"] > baseline_summary["mean_accel_sma_g"] * 5.0

    # Higher tremor-band power ratio and lower spectral entropy for periodic tremor
    assert (
        tremor_summary["mean_accel_tremor_power_ratio"]
        > baseline_summary["mean_accel_tremor_power_ratio"] + 0.25
    )
    assert (
        tremor_summary["mean_gyro_tremor_power_ratio"]
        > baseline_summary["mean_gyro_tremor_power_ratio"] + 0.25
    )
    assert (
        tremor_summary["mean_accel_spectral_entropy"]
        < baseline_summary["mean_accel_spectral_entropy"] - 0.30
    )
    assert (
        tremor_summary["mean_gyro_spectral_entropy"]
        < baseline_summary["mean_gyro_spectral_entropy"] - 0.30
    )


def test_missing_filtered_columns_and_short_or_empty_inputs_raise(project_config):
    raw_df = generate_synthetic_data(
        config=project_config, duration_sec=6.0, tremor_freq_hz=6.0, seed=1
    )
    # Missing *_filt columns because preprocessing was skipped
    with pytest.raises(ValueError, match="Missing required filtered IMU columns"):
        extract_imu_features(raw_df, project_config)

    # Preprocessed recording shorter than 4.0 s window
    short_raw = generate_synthetic_data(
        config=project_config, duration_sec=2.5, tremor_freq_hz=6.0, seed=1
    )
    short_proc = preprocess_imu_dataframe(short_raw, project_config)
    with pytest.raises(ValueError, match="shorter than one"):
        extract_imu_features(short_proc, project_config)

    # Empty features DataFrame passed to summarize_imu_features
    with pytest.raises(ValueError, match="empty"):
        summarize_imu_features(pd.DataFrame())

    # Mismatched arrays passed to compute_summed_3d_psd
    with pytest.raises(ValueError, match="equal-length"):
        compute_summed_3d_psd(np.zeros(10), np.zeros(8), np.zeros(10), fs_hz=200.0)


def test_extract_imu_features_derives_non_200hz_sampling_rate(project_config):
    raw_100hz = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        fs_hz=100.0,
        tremor_freq_hz=6.0,
        high_freq_noise_hz=35.0,
        seed=19,
    )
    proc_100hz = preprocess_imu_dataframe(raw_100hz, project_config)
    feats = extract_imu_features(proc_100hz, project_config)

    assert feats.attrs["imu_features"]["fs_hz"] == pytest.approx(100.0, abs=0.05)
    assert len(feats) == 5
    assert np.allclose(feats["accel_dom_freq_hz"], 6.0, atol=0.25)
    assert np.allclose(feats["gyro_dom_freq_hz"], 6.0, atol=0.25)
