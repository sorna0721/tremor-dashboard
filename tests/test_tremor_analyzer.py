"""Unit tests for src.analysis.tremor_analyzer and analysis config validation."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis.tremor_analyzer import (
    ENGINEERING_DISCLAIMER,
    analyze_tremor_session,
    save_analysis_report,
)
from src.features.emg_features import extract_emg_features
from src.features.imu_features import extract_imu_features
from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
from src.utils.config_loader import _validate_config, load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def _run_pipeline(
    config,
    *,
    duration_sec: float = 12.0,
    tremor_freq_hz: float = 5.0,
    accel_amp: float = 0.16,
    gyro_amp: float = 26.0,
    white_noise_g: float = 0.015,
    white_noise_dps: float = 1.0,
    include_emg: bool = False,
    emg_amp: float = 0.50,
    seed: int = 42,
):
    raw = generate_synthetic_data(
        config=config,
        duration_sec=duration_sec,
        tremor_freq_hz=tremor_freq_hz,
        accel_tremor_amp_g=accel_amp,
        gyro_tremor_amp_dps=gyro_amp,
        white_noise_std_g=white_noise_g,
        white_noise_std_dps=white_noise_dps,
        include_emg=include_emg,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=emg_amp,
        seed=seed,
    )
    proc = preprocess_imu_dataframe(raw, config)
    imu_feats = extract_imu_features(proc, config)
    emg_feats = None
    if include_emg:
        proc, _ = preprocess_emg_dataframe(proc, config)
        emg_feats = extract_emg_features(proc, config)
    return analyze_tremor_session(
        imu_feats, config, emg_features_df=emg_feats, is_simulated=True
    )


def test_config_loader_validates_analysis_section(project_config):
    analysis_cfg = project_config["analysis"]
    assert analysis_cfg["detection"]["min_accel_rms_g"] == 0.03
    assert analysis_cfg["frequency_bands"]["low_freq_band_hz"] == [3.0, 6.0]
    assert analysis_cfg["frequency_bands"]["high_freq_band_hz"] == [6.0, 12.0]

    bad_rms = copy.deepcopy(project_config)
    bad_rms["analysis"]["detection"]["min_accel_rms_g"] = 0.0
    with pytest.raises(ValueError, match="min_accel_rms_g"):
        _validate_config(bad_rms)

    bad_ratio = copy.deepcopy(project_config)
    bad_ratio["analysis"]["detection"]["min_tremor_power_ratio"] = 1.5
    with pytest.raises(ValueError, match="min_tremor_power_ratio"):
        _validate_config(bad_ratio)

    bad_band = copy.deepcopy(project_config)
    bad_band["analysis"]["frequency_bands"]["low_freq_band_hz"] = [7.0, 4.0]
    with pytest.raises(ValueError, match="low_freq_band_hz"):
        _validate_config(bad_band)

    bad_tiers = copy.deepcopy(project_config)
    bad_tiers["analysis"]["intensity"]["mild_threshold"] = 0.60
    with pytest.raises(ValueError, match="thresholds"):
        _validate_config(bad_tiers)


def test_5hz_and_8_5hz_tremor_detection_band_categorization_and_modes(project_config):
    # Scenario A: 5.0 Hz moderate tremor (IMU + EMG)
    rep_5hz = _run_pipeline(
        project_config,
        tremor_freq_hz=5.0,
        accel_amp=0.16,
        gyro_amp=26.0,
        include_emg=True,
        emg_amp=0.50,
    )
    assert rep_5hz.disclaimer == ENGINEERING_DISCLAIMER
    assert rep_5hz.analysis_mode == "imu_and_emg"
    assert rep_5hz.is_simulated is True
    assert rep_5hz.tremor_detected is True
    assert rep_5hz.tremor_persistence_ratio == pytest.approx(1.0)
    assert rep_5hz.representative_freq_hz == pytest.approx(5.0, abs=0.25)
    assert rep_5hz.frequency_band_category == "3-6 Hz (Low-Frequency Band)"
    assert rep_5hz.engineering_intensity_tier == "Moderate"
    assert rep_5hz.emg_dominant_pattern == "rhythmic_tremor_bursts"
    assert rep_5hz.temporal_trend.trend_label == "stable"

    # Scenario B: 8.5 Hz mild tremor (IMU-only)
    rep_8_5hz = _run_pipeline(
        project_config,
        tremor_freq_hz=8.5,
        accel_amp=0.06,
        gyro_amp=10.0,
        include_emg=False,
    )
    assert rep_8_5hz.analysis_mode == "imu_only"
    assert rep_8_5hz.tremor_detected is True
    assert rep_8_5hz.tremor_persistence_ratio == pytest.approx(1.0)
    assert rep_8_5hz.representative_freq_hz == pytest.approx(8.5, abs=0.25)
    assert rep_8_5hz.frequency_band_category == "6-12 Hz (High-Frequency Band)"
    assert rep_8_5hz.engineering_intensity_tier == "Mild"
    assert rep_8_5hz.emg_dominant_pattern is None
    assert rep_8_5hz.emg_pattern_counts == {}


def test_rejects_resting_baseline_and_high_amplitude_broadband_noise(project_config):
    # 1) Quiet resting baseline
    rep_rest = _run_pipeline(project_config, tremor_freq_hz=0.0, include_emg=False)
    assert rep_rest.tremor_detected is False
    assert rep_rest.tremor_persistence_ratio == 0.0
    assert rep_rest.frequency_band_category == "No Rhythmic Tremor Detected"
    assert rep_rest.engineering_intensity_tier == "None"
    assert rep_rest.temporal_trend.trend_label == "no_tremor_baseline"

    # 2) High-amplitude broadband white noise (RMS >> threshold, but flat spectrum)
    rep_noise = _run_pipeline(
        project_config,
        tremor_freq_hz=0.0,
        white_noise_g=0.35,
        white_noise_dps=45.0,
        include_emg=False,
        seed=99,
    )
    assert rep_noise.mean_accel_rms_g > 0.15  # Amplitude floor clearly exceeded
    assert rep_noise.mean_gyro_rms_dps > 20.0
    assert rep_noise.tremor_detected is False  # Rejected by power ratio & entropy
    assert rep_noise.frequency_band_category == "No Rhythmic Tremor Detected"
    assert rep_noise.engineering_intensity_tier == "None"


def test_sustained_isometric_emg_classified_as_tonic_not_rhythmic(project_config):
    raw = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=0.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.02,
        seed=13,
    )
    # 1.5 s quiet rest followed by 10.5 s steady +1.0 V isometric fist hold
    t_sec = raw["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    raw["emg_v"] = np.clip(
        raw["emg_v"].to_numpy(dtype=float) + np.where(t_sec >= 1.5, 1.0, 0.0),
        0.0,
        3.3,
    )

    proc = preprocess_imu_dataframe(raw, project_config)
    proc, _ = preprocess_emg_dataframe(proc, project_config)
    report = analyze_tremor_session(
        extract_imu_features(proc, project_config),
        project_config,
        emg_features_df=extract_emg_features(proc, project_config),
        is_simulated=True,
    )

    assert report.tremor_detected is False
    assert report.engineering_intensity_tier == "None"
    assert report.emg_dominant_pattern == "sustained_tonic_contraction"
    assert report.emg_pattern_counts.get("rhythmic_tremor_bursts", 0) == 0


def test_engineering_intensity_increases_monotonically_when_amplitude_doubles(project_config):
    amplitudes = [
        (0.05, 8.0),
        (0.10, 16.0),
        (0.20, 32.0),
        (0.40, 64.0),
    ]
    reports = [
        _run_pipeline(
            project_config,
            tremor_freq_hz=6.0,
            accel_amp=acc_a,
            gyro_amp=gyro_a,
            include_emg=False,
            seed=42,
        )
        for acc_a, gyro_a in amplitudes
    ]

    scores = [r.engineering_intensity_score for r in reports]
    assert all(r.tremor_detected for r in reports)
    assert scores[0] < scores[1] < scores[2] < scores[3]
    assert reports[0].engineering_intensity_tier == "Mild"
    assert reports[2].engineering_intensity_tier == "Moderate"
    assert reports[3].engineering_intensity_tier == "High"


def test_temporal_trend_detects_increasing_tremor_and_saves_json(tmp_path, project_config):
    # Create a 16 s 6.0 Hz tremor whose amplitude grows linearly over time
    raw = generate_synthetic_data(
        config=project_config,
        duration_sec=16.0,
        tremor_freq_hz=6.0,
        accel_tremor_amp_g=0.20,
        gyro_tremor_amp_dps=30.0,
        include_emg=False,
        seed=5,
    )
    proc = preprocess_imu_dataframe(raw, project_config)
    t_norm = np.linspace(0.3, 1.8, len(proc))
    for col in ("ax_g_filt", "ay_g_filt", "az_g_filt", "gx_dps_filt", "gy_dps_filt", "gz_dps_filt"):
        proc[col] = proc[col].to_numpy(dtype=float) * t_norm

    report = analyze_tremor_session(
        extract_imu_features(proc, project_config),
        project_config,
        is_simulated=True,
    )
    assert report.tremor_detected is True
    assert report.temporal_trend.accel_rms_slope_g_per_sec > 0.0
    assert report.temporal_trend.trend_label == "increasing"

    out_path = save_analysis_report(report, tmp_path / "SIM_report.json")
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["disclaimer"] == ENGINEERING_DISCLAIMER
    assert loaded["tremor_detected"] is True
    assert loaded["temporal_trend"]["trend_label"] == "increasing"
    assert len(loaded["windows"]) == report.num_windows


def test_invalid_inputs_and_window_mismatch_raise_value_error(project_config):
    with pytest.raises(ValueError, match="empty"):
        analyze_tremor_session(pd.DataFrame(), project_config)

    with pytest.raises(ValueError, match="Missing required IMU feature columns"):
        analyze_tremor_session(pd.DataFrame({"window_index": [0]}), project_config)

    raw = generate_synthetic_data(
        config=project_config, duration_sec=12.0, tremor_freq_hz=6.0, include_emg=True, seed=1
    )
    proc = preprocess_imu_dataframe(raw, project_config)
    proc, _ = preprocess_emg_dataframe(proc, project_config)
    imu_feats = extract_imu_features(proc, project_config)
    emg_feats = extract_emg_features(proc, project_config)

    with pytest.raises(ValueError, match="Window count mismatch"):
        analyze_tremor_session(imu_feats, project_config, emg_features_df=emg_feats.iloc[:-1])
