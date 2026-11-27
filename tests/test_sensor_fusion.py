"""Unit tests for src.fusion.sensor_fusion and fusion config validation."""

import copy
import json

import numpy as np
import pytest

from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.features.emg_features import extract_emg_features
from src.features.imu_features import extract_imu_features
from src.fusion.sensor_fusion import (
    add_coupling_features,
    evaluate_fusion_session,
    fuse_feature_tables,
    save_fusion_report,
)
from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
from src.utils.config_loader import _validate_config, load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def _make_coupled_dataset(
    config,
    *,
    duration_sec: float = 12.0,
    imu_freq_hz: float = 5.0,
    emg_freq_hz: float = 5.0,
    emg_lead_ms: float = 30.0,
    accel_amp: float = 0.16,
    gyro_amp: float = 26.0,
    emg_amp: float = 0.50,
    seed: int = 42,
):
    """Build a 200 Hz IMU+EMG dataset with exact controllable IMU/EMG freqs & lag."""
    fs_hz = float(config["hardware"]["target_sampling_rate_hz"])
    raw = generate_synthetic_data(
        config=config,
        duration_sec=duration_sec,
        fs_hz=fs_hz,
        tremor_freq_hz=0.0,  # Start from clean gravity + drift + noise base
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.0,
        emg_noise_std_v=0.02,
        seed=seed,
    )
    t_sec = raw["timestamp_ms"].to_numpy(dtype=float) / 1000.0

    # Inject clean in-phase 3D tremor on IMU (no inter-axis phase skew)
    if imu_freq_hz > 0.0:
        imu_wave = np.sin(2.0 * np.pi * imu_freq_hz * t_sec)
        raw["ax_g"] = raw["ax_g"].to_numpy() + accel_amp * imu_wave
        raw["ay_g"] = raw["ay_g"].to_numpy() + 0.5 * accel_amp * imu_wave
        raw["az_g"] = raw["az_g"].to_numpy() + 0.25 * accel_amp * imu_wave
        raw["gy_dps"] = raw["gy_dps"].to_numpy() + gyro_amp * imu_wave
        raw["gx_dps"] = raw["gx_dps"].to_numpy() + 0.5 * gyro_amp * imu_wave

    # Inject MyoWare EMG envelope bursts leading IMU motion by +emg_lead_ms
    if emg_freq_hz > 0.0 and emg_amp > 0.0:
        lead_sec = emg_lead_ms / 1000.0
        bursts = emg_amp * 0.5 * (1.0 + np.sin(2.0 * np.pi * emg_freq_hz * (t_sec + lead_sec)))
        raw["emg_v"] = np.clip(raw["emg_v"].to_numpy() + bursts, 0.0, 3.3)

    return raw


def _run_full_fusion(raw_df, config, reference_modality=None):
    proc = preprocess_imu_dataframe(raw_df, config)
    proc, _ = preprocess_emg_dataframe(proc, config)
    imu_f = extract_imu_features(proc, config)
    emg_f = extract_emg_features(proc, config)
    return evaluate_fusion_session(
        imu_f,
        emg_f,
        proc,
        config,
        reference_modality=reference_modality,
        is_simulated=True,
    )


def test_config_loader_validates_fusion_section(project_config):
    f_cfg = project_config["fusion"]
    assert f_cfg["max_freq_mismatch_hz"] == 0.75
    assert f_cfg["max_lag_ms"] == 150.0
    assert f_cfg["min_cross_corr"] == 0.40
    assert f_cfg["min_coupling_score"] == 0.60
    assert f_cfg["imu_reference_modality"] == "accel"

    bad_mismatch = copy.deepcopy(project_config)
    bad_mismatch["fusion"]["max_freq_mismatch_hz"] = 0.0
    with pytest.raises(ValueError, match="max_freq_mismatch_hz"):
        _validate_config(bad_mismatch)

    bad_lag = copy.deepcopy(project_config)
    bad_lag["fusion"]["max_lag_ms"] = -10.0
    with pytest.raises(ValueError, match="max_lag_ms"):
        _validate_config(bad_lag)

    bad_corr = copy.deepcopy(project_config)
    bad_corr["fusion"]["min_cross_corr"] = 1.5
    with pytest.raises(ValueError, match="min_cross_corr"):
        _validate_config(bad_corr)

    bad_ref = copy.deepcopy(project_config)
    bad_ref["fusion"]["imu_reference_modality"] = "magnitude"
    with pytest.raises(ValueError, match="imu_reference_modality"):
        _validate_config(bad_ref)


def test_fuse_feature_tables_synchronization_and_mismatch_errors(project_config):
    raw = _make_coupled_dataset(project_config, seed=1)
    proc = preprocess_imu_dataframe(raw, project_config)
    proc, _ = preprocess_emg_dataframe(proc, project_config)
    imu_f = extract_imu_features(proc, project_config)
    emg_f = extract_emg_features(proc, project_config)

    # Clean merge without duplicate columns
    fused = fuse_feature_tables(imu_f, emg_f)
    assert len(fused) == len(imu_f) == 5
    assert len(fused.columns) == len(set(fused.columns))
    assert {"window_index", "start_ms", "end_ms", "accel_rms_g", "emg_mav_v"}.issubset(
        fused.columns
    )

    # Mismatched window_index
    bad_idx = emg_f.copy()
    bad_idx.loc[2, "window_index"] = 99
    with pytest.raises(ValueError, match="window_index"):
        fuse_feature_tables(imu_f, bad_idx)

    # Mismatched start_ms (both when IMU also has start_ms and via cross-check)
    bad_start = emg_f.copy()
    bad_start.loc[1, "start_ms"] += 50.0
    with pytest.raises(ValueError, match="start_ms"):
        fuse_feature_tables(imu_f, bad_start)

    imu_with_ms = imu_f.copy()
    imu_with_ms["start_ms"] = emg_f["start_ms"]
    imu_with_ms["end_ms"] = emg_f["end_ms"]
    bad_end = emg_f.copy()
    bad_end.loc[0, "end_ms"] += 25.0
    with pytest.raises(ValueError, match="end_ms"):
        fuse_feature_tables(imu_with_ms, bad_end)

    # Row count mismatch
    with pytest.raises(ValueError, match="Window count mismatch"):
        fuse_feature_tables(imu_f, emg_f.iloc[:-1])


def test_known_30ms_emg_lead_recovers_lag_and_confirmed_tremor(project_config):
    raw = _make_coupled_dataset(
        project_config,
        imu_freq_hz=5.0,
        emg_freq_hz=5.0,
        emg_lead_ms=30.0,
        seed=42,
    )
    fused_df, report = _run_full_fusion(raw, project_config)

    assert report.disclaimer == ENGINEERING_DISCLAIMER
    assert report.is_simulated is True
    assert report.imu_only_verdict.tremor_like_detected is True
    assert report.emg_only_verdict.tremor_like_detected is True
    assert report.fused_verdict.tremor_like_detected is True
    assert report.fusion_classification == "confirmed_neuro_mechanical_tremor"

    assert report.mean_freq_mismatch_hz < 0.25
    assert report.freq_locked_ratio == pytest.approx(1.0)
    assert report.mean_imu_emg_peak_corr > 0.85
    assert report.mean_coupling_score > 0.85
    assert report.mean_emg_lead_ms == pytest.approx(30.0, abs=10.0)
    assert np.all(fused_df["freq_locked"])


def test_external_vibration_flags_mechanical_motion_without_emg_bursts(project_config):
    raw = _make_coupled_dataset(
        project_config,
        imu_freq_hz=5.0,
        emg_freq_hz=0.0,
        emg_amp=0.0,
        seed=7,
    )
    _, report = _run_full_fusion(raw, project_config)

    assert report.imu_only_verdict.tremor_like_detected is True
    assert report.emg_only_verdict.tremor_like_detected is False
    assert report.fused_verdict.tremor_like_detected is False
    assert report.fusion_classification == "mechanical_motion_without_emg_bursts"


def test_restrained_limb_isometric_fist_and_resting_baseline(project_config):
    # 1) Restrained limb: sub-threshold IMU + rhythmic 5 Hz EMG bursts
    raw_restrained = _make_coupled_dataset(
        project_config,
        imu_freq_hz=0.0,
        emg_freq_hz=5.0,
        emg_amp=0.50,
        seed=11,
    )
    _, rep_restrained = _run_full_fusion(raw_restrained, project_config)
    assert rep_restrained.imu_only_verdict.tremor_like_detected is False
    assert rep_restrained.emg_only_verdict.tremor_like_detected is True
    assert rep_restrained.fused_verdict.tremor_like_detected is False
    assert rep_restrained.fusion_classification == "emg_bursts_without_imu_motion"

    # 2) Sustained isometric fist (1.5 s rest + 10.5 s steady +1.0 V hold)
    raw_fist = _make_coupled_dataset(
        project_config,
        imu_freq_hz=0.0,
        emg_freq_hz=0.0,
        emg_amp=0.0,
        seed=12,
    )
    t_sec = raw_fist["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    raw_fist["emg_v"] = np.clip(
        raw_fist["emg_v"].to_numpy() + np.where(t_sec >= 1.5, 1.0, 0.0),
        0.0,
        3.3,
    )
    _, rep_fist = _run_full_fusion(raw_fist, project_config)
    assert rep_fist.imu_only_verdict.tremor_like_detected is False
    assert rep_fist.emg_only_verdict.tremor_like_detected is False
    assert rep_fist.fused_verdict.tremor_like_detected is False
    assert rep_fist.fusion_classification == "voluntary_tonic_contraction_no_tremor"

    # 3) Quiet resting baseline
    raw_rest = _make_coupled_dataset(
        project_config,
        imu_freq_hz=0.0,
        emg_freq_hz=0.0,
        emg_amp=0.0,
        seed=13,
    )
    _, rep_rest = _run_full_fusion(raw_rest, project_config)
    assert rep_rest.fusion_classification == "no_tremor_baseline"


def test_uncoupled_frequency_mismatch_4hz_imu_and_9hz_emg(project_config):
    raw_mismatch = _make_coupled_dataset(
        project_config,
        imu_freq_hz=4.0,
        emg_freq_hz=9.0,
        emg_lead_ms=30.0,
        seed=19,
    )
    _, report = _run_full_fusion(raw_mismatch, project_config)

    assert report.imu_only_verdict.tremor_like_detected is True
    assert report.emg_only_verdict.tremor_like_detected is True
    assert report.fused_verdict.tremor_like_detected is False
    assert report.mean_freq_mismatch_hz >= 4.0
    assert report.freq_locked_ratio == 0.0
    assert report.mean_imu_emg_peak_corr < 0.35
    assert report.fusion_classification == "uncoupled_imu_and_emg_activity"


def test_gyro_reference_modality_and_json_report_export(tmp_path, project_config):
    raw = _make_coupled_dataset(
        project_config,
        imu_freq_hz=5.0,
        emg_freq_hz=5.0,
        emg_lead_ms=30.0,
        seed=21,
    )
    _, report = _run_full_fusion(raw, project_config, reference_modality="gyro")

    assert report.reference_modality == "gyro"
    assert report.fusion_classification == "confirmed_neuro_mechanical_tremor"
    assert report.mean_emg_lead_ms == pytest.approx(30.0, abs=10.0)

    out_path = save_fusion_report(report, tmp_path / "SIM_fusion_test.json")
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["disclaimer"] == ENGINEERING_DISCLAIMER
    assert loaded["fusion_classification"] == "confirmed_neuro_mechanical_tremor"
    assert loaded["reference_modality"] == "gyro"

    # Invalid reference_modality raises ValueError
    proc = preprocess_imu_dataframe(raw, project_config)
    proc, _ = preprocess_emg_dataframe(proc, project_config)
    fused = fuse_feature_tables(
        extract_imu_features(proc, project_config),
        extract_emg_features(proc, project_config),
    )
    with pytest.raises(ValueError, match="reference_modality"):
        add_coupling_features(fused, proc, project_config, reference_modality="invalid")
