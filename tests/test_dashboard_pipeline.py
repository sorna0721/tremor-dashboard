"""Unit tests for dashboard/pipeline.py and Streamlit page import integrity."""

import copy
import importlib.util
from pathlib import Path

import pytest

from dashboard.pipeline import (
    discover_recordings,
    generate_demo_simulated_session,
    run_offline_pipeline,
)
from src.storage.file_manager import save_session
from src.utils.config_loader import PROJECT_ROOT, load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def test_run_offline_pipeline_imu_only_mode(project_config):
    raw_df = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=8.5,
        accel_tremor_amp_g=0.06,
        gyro_tremor_amp_dps=10.0,
        include_emg=False,
        seed=42,
    )
    raw_snapshot = raw_df.copy()
    meta = {
        "session_name": "imu_only_8_5hz",
        "data_source": "simulated",
        "is_simulated": True,
    }

    result = run_offline_pipeline(raw_df, metadata=meta, config=project_config)

    assert result.is_simulated is True
    assert result.has_emg is False
    assert result.validation_report.is_valid is True
    assert result.emg_quality_report is None
    assert result.emg_features_df is None
    assert result.fusion_report is None
    assert result.fused_features_df is None
    assert result.imu_features_df is not None and len(result.imu_features_df) == 5
    assert result.tremor_report is not None
    assert result.tremor_report.tremor_detected is True
    assert result.tremor_report.frequency_band_category == "6-12 Hz (High-Frequency Band)"
    assert result.pipeline_warnings == []

    # Input DataFrame must remain untouched
    assert list(raw_df.columns) == list(raw_snapshot.columns)


def test_run_offline_pipeline_imu_emg_fused_mode(project_config):
    df, meta, path = generate_demo_simulated_session(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=5.0,
        emg_lead_ms=30.0,
        include_emg=True,
        save_to_disk=False,
        seed=42,
    )
    assert path is None

    result = run_offline_pipeline(df, metadata=meta, config=project_config)

    assert result.is_simulated is True
    assert result.has_emg is True
    assert result.validation_report.is_valid is True
    assert result.emg_quality_report is not None
    assert result.emg_quality_report.is_usable is True
    assert result.imu_features_df is not None and len(result.imu_features_df) == 5
    assert result.emg_features_df is not None and len(result.emg_features_df) == 5
    assert result.tremor_report is not None
    assert result.tremor_report.tremor_detected is True
    assert result.fusion_report is not None
    assert result.fusion_report.fusion_classification == "confirmed_neuro_mechanical_tremor"
    assert result.fusion_report.mean_emg_lead_ms == pytest.approx(25.0, abs=10.0)
    assert result.fused_features_df is not None and len(result.fused_features_df) == 5


def test_filter_overrides_do_not_mutate_config_or_input_df(project_config):
    cfg_before = copy.deepcopy(project_config)
    raw_df = generate_synthetic_data(
        config=project_config,
        duration_sec=10.0,
        tremor_freq_hz=6.0,
        include_emg=False,
        seed=7,
    )
    raw_before = raw_df.copy()

    overrides = {
        "bandpass_low_hz": 2.5,
        "bandpass_high_hz": 16.0,
        "filter_order": 2,
        "detrend_before_filter": False,
    }
    result = run_offline_pipeline(
        raw_df,
        metadata={"session_name": "override_check", "is_simulated": True},
        config=project_config,
        imu_filter_overrides=overrides,
    )

    # Caller's config and DataFrame must remain completely unmutated
    assert project_config == cfg_before
    assert list(raw_df.columns) == list(raw_before.columns)

    # Applied overrides must be reflected in processed_df metadata
    pre_meta = result.processed_df.attrs["imu_preprocessing"]
    assert pre_meta["lowcut_hz"] == 2.5
    assert pre_meta["highcut_hz"] == 16.0
    assert pre_meta["filter_order"] == 2
    assert pre_meta["detrend"] is False

    # Invalid filter override raises ValueError without mutating config
    with pytest.raises(ValueError, match="strictly less"):
        run_offline_pipeline(
            raw_df,
            metadata={"is_simulated": True},
            config=project_config,
            imu_filter_overrides={"bandpass_low_hz": 22.0, "bandpass_high_hz": 18.0},
        )
    assert project_config == cfg_before


def test_discover_recordings_and_short_recording_graceful_handling(tmp_path, project_config):
    raw_dir = tmp_path / "raw"
    sim_dir = tmp_path / "simulated"
    custom_cfg = copy.deepcopy(project_config)
    custom_cfg["paths"]["raw_data_dir"] = str(raw_dir)
    custom_cfg["paths"]["simulated_data_dir"] = str(sim_dir)

    sample_df = generate_synthetic_data(
        config=custom_cfg, duration_sec=5.0, tremor_freq_hz=5.0, seed=1
    )
    save_session(sample_df, custom_cfg, "bench_hw", data_source="hardware", output_dir=raw_dir)
    save_session(sample_df, custom_cfg, "demo_sim", data_source="simulated", output_dir=sim_dir)

    found = discover_recordings(custom_cfg)
    assert len(found) == 2
    sources = {item["data_source"] for item in found}
    assert sources == {"hardware", "simulated"}
    assert all(item["is_valid"] is True for item in found)

    # Short 2.0 s recording (< 4.0 s window) still preprocesses cleanly with warning
    short_df = generate_synthetic_data(
        config=project_config, duration_sec=2.0, tremor_freq_hz=6.0, seed=3
    )
    short_res = run_offline_pipeline(
        short_df, metadata={"is_simulated": True}, config=project_config
    )
    assert "ax_g_filt" in short_res.processed_df.columns
    assert short_res.tremor_report is None
    assert len(short_res.pipeline_warnings) == 1
    assert "shorter than one" in short_res.pipeline_warnings[0]


def test_all_streamlit_pages_import_cleanly():
    dashboard_dir = PROJECT_ROOT / "dashboard"
    expected_files = [
        dashboard_dir / "pipeline.py",
        dashboard_dir / "ui_helpers.py",
        dashboard_dir / "app.py",
        dashboard_dir / "pages" / "1_Signal_Processing.py",
        dashboard_dir / "pages" / "2_Feature_Analysis.py",
        dashboard_dir / "pages" / "3_Tremor_and_Fusion.py",
        dashboard_dir / "pages" / "4_Recording_History.py",
    ]

    import sys

    for idx, file_path in enumerate(expected_files):
        assert file_path.exists(), f"Missing expected dashboard file: {file_path}"
        mod_name = f"dash_mod_{idx}"
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(mod_name, None)
        if file_path.name not in ("pipeline.py", "ui_helpers.py"):
            assert hasattr(module, "main") and callable(module.main)
