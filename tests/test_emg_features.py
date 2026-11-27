"""Unit tests for src.features.emg_features."""

import numpy as np
import pandas as pd
import pytest

from src.features.emg_features import (
    extract_emg_features,
    extract_emg_modulation_features,
    extract_emg_time_features,
    summarize_emg_features,
)
from src.features.imu_features import extract_imu_features
from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
from src.utils.config_loader import load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def test_window_alignment_matches_imu_features_one_to_one(project_config):
    raw_df = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        seed=42,
    )
    imu_proc = preprocess_imu_dataframe(raw_df, project_config)
    emg_proc, quality = preprocess_emg_dataframe(imu_proc, project_config)
    assert quality.is_usable is True

    imu_feats = extract_imu_features(emg_proc, project_config)
    emg_feats = extract_emg_features(emg_proc, project_config)

    assert len(emg_feats) == len(imu_feats) == 5
    np.testing.assert_array_equal(emg_feats["window_index"], imu_feats["window_index"])
    np.testing.assert_allclose(emg_feats["start_time_sec"], imu_feats["start_time_sec"])
    np.testing.assert_allclose(emg_feats["end_time_sec"], imu_feats["end_time_sec"])
    np.testing.assert_array_equal(emg_feats["num_samples"], imu_feats["num_samples"])

    # Exact millisecond timestamps align with 4.0 s (800-sample) windows @ 50% overlap
    np.testing.assert_allclose(
        emg_feats["start_ms"], [0.0, 2000.0, 4000.0, 6000.0, 8000.0]
    )
    np.testing.assert_allclose(
        emg_feats["end_ms"], [3995.0, 5995.0, 7995.0, 9995.0, 11995.0]
    )


def test_6hz_emg_bursts_recover_6hz_modulation_and_stability(project_config):
    raw_df = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.50,
        emg_noise_std_v=0.03,
        seed=11,
    )
    proc_df, _ = preprocess_emg_dataframe(raw_df, project_config)
    feats = extract_emg_features(proc_df, project_config)
    summary = summarize_emg_features(feats)

    assert summary["num_windows"] == 5
    assert np.allclose(feats["emg_mod_dom_freq_hz"], 6.0, atol=0.25)
    assert summary["emg_mod_freq_stability_std_hz"] < 0.25
    assert summary["mean_emg_mod_mean_freq_hz"] == pytest.approx(6.0, abs=0.5)
    assert summary["mean_emg_mod_median_freq_hz"] == pytest.approx(6.0, abs=0.5)
    assert summary["mean_emg_mod_tremor_power_ratio"] > 0.85
    assert summary["mean_emg_mod_spectral_entropy"] < 0.45
    assert "emg_tonic_baseline_v" in feats.columns
    assert summary["mean_emg_tonic_baseline_v"] == pytest.approx(0.25, abs=0.08)


def test_rhythmic_6hz_bursts_separate_clearly_from_resting_baseline(project_config):
    tremor_raw = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.50,
        emg_noise_std_v=0.03,
        seed=7,
    )
    baseline_raw = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.03,
        seed=7,
    )

    tremor_proc, _ = preprocess_emg_dataframe(tremor_raw, project_config)
    baseline_proc, _ = preprocess_emg_dataframe(baseline_raw, project_config)

    tremor_sum = summarize_emg_features(extract_emg_features(tremor_proc, project_config))
    base_sum = summarize_emg_features(extract_emg_features(baseline_proc, project_config))

    assert tremor_sum["mean_emg_mav_v"] > base_sum["mean_emg_mav_v"] * 5.0
    assert tremor_sum["mean_emg_rms_v"] > base_sum["mean_emg_rms_v"] * 5.0
    assert tremor_sum["mean_emg_iemg_vs"] > base_sum["mean_emg_iemg_vs"] * 5.0
    assert tremor_sum["mean_emg_wl_v"] > base_sum["mean_emg_wl_v"] * 5.0
    assert (
        tremor_sum["mean_emg_mod_tremor_power_ratio"]
        > base_sum["mean_emg_mod_tremor_power_ratio"] + 0.25
    )
    assert (
        tremor_sum["mean_emg_mod_spectral_entropy"]
        < base_sum["mean_emg_mod_spectral_entropy"] - 0.30
    )


def test_hand_calculated_time_features_and_flatline_zero_safety(project_config):
    fs_hz = 200.0

    # 1) Constant 0.5 V over exactly 1.0 s (201 samples -> 200 intervals of 5 ms)
    const = np.full(201, 0.5)
    const_feats = extract_emg_time_features(const, fs_hz=fs_hz)
    assert const_feats["emg_mav_v"] == pytest.approx(0.5)
    assert const_feats["emg_rms_v"] == pytest.approx(0.5)
    assert const_feats["emg_var_v2"] == pytest.approx(0.0, abs=1e-12)
    assert const_feats["emg_peak_v"] == pytest.approx(0.5)
    assert const_feats["emg_iemg_vs"] == pytest.approx(0.5)
    assert const_feats["emg_wl_v"] == pytest.approx(0.0)

    # 2) Linear ramp 0.0 -> 1.0 V over exactly 1.0 s (area = 0.5 V*s, WL = 1.0 V)
    ramp = np.linspace(0.0, 1.0, 201)
    ramp_feats = extract_emg_time_features(ramp, fs_hz=fs_hz)
    assert ramp_feats["emg_mav_v"] == pytest.approx(0.5)
    assert ramp_feats["emg_peak_v"] == pytest.approx(1.0)
    assert ramp_feats["emg_iemg_vs"] == pytest.approx(0.5)
    assert ramp_feats["emg_wl_v"] == pytest.approx(1.0)
    assert ramp_feats["emg_rms_v"] == pytest.approx(float(np.sqrt(np.mean(ramp**2))))
    assert ramp_feats["emg_var_v2"] == pytest.approx(float(np.var(ramp)))

    # 3) Flatline zeros must never produce NaN or divide-by-zero
    zeros = np.zeros(800)
    zero_time = extract_emg_time_features(zeros, fs_hz=fs_hz)
    zero_mod = extract_emg_modulation_features(zeros, fs_hz=fs_hz)
    assert all(val == 0.0 and np.isfinite(val) for val in zero_time.values())
    assert all(val == 0.0 and np.isfinite(val) for val in zero_mod.values())

    # End-to-end flatline DataFrame check
    flat_df = pd.DataFrame({
        "timestamp_ms": np.arange(800, dtype=float) * 5.0,
        "emg_v_smooth": zeros,
        "emg_v_baseline_corrected": zeros,
        "emg_v_tremor_mod": zeros,
    })
    flat_feats = extract_emg_features(flat_df, project_config)
    assert len(flat_feats) == 1
    assert np.all(np.isfinite(flat_feats.to_numpy(dtype=float)))


def test_missing_preprocessed_columns_short_recording_and_empty_summary_raise(project_config):
    raw_df = generate_synthetic_data(
        config=project_config, duration_sec=6.0, include_emg=True, seed=1
    )
    # Missing emg_v_baseline_corrected & emg_v_tremor_mod
    with pytest.raises(ValueError, match="Missing required preprocessed EMG columns"):
        extract_emg_features(raw_df, project_config)

    # Recording shorter than 4.0 s window
    short_raw = generate_synthetic_data(
        config=project_config, duration_sec=2.5, include_emg=True, seed=1
    )
    short_proc, _ = preprocess_emg_dataframe(short_raw, project_config)
    with pytest.raises(ValueError, match="shorter than one"):
        extract_emg_features(short_proc, project_config)

    # Empty features DataFrame passed to summarize_emg_features
    with pytest.raises(ValueError, match="empty"):
        summarize_emg_features(pd.DataFrame())


def test_extract_emg_features_derives_non_200hz_sampling_rate(project_config):
    raw_100hz = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        fs_hz=100.0,
        tremor_freq_hz=6.0,
        high_freq_noise_hz=35.0,
        include_emg=True,
        seed=23,
    )
    proc_100hz, _ = preprocess_emg_dataframe(raw_100hz, project_config)
    feats = extract_emg_features(proc_100hz, project_config)

    assert feats.attrs["emg_features"]["fs_hz"] == pytest.approx(100.0, abs=0.05)
    assert len(feats) == 5
    assert np.allclose(feats["emg_mod_dom_freq_hz"], 6.0, atol=0.25)
