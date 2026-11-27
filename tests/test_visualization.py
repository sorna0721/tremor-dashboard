"""Unit tests for src.visualization.plots and src.visualization.report_generator."""

import json

import numpy as np
import plotly.graph_objects as go
import pytest

from src.acquisition.validator import validate_dataframe
from src.analysis.tremor_analyzer import (
    ENGINEERING_DISCLAIMER,
    analyze_tremor_session,
)
from src.features.emg_features import extract_emg_features
from src.features.imu_features import extract_imu_features
from src.fusion.sensor_fusion import _inject_emg_with_lead, evaluate_fusion_session
from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
from src.utils.config_loader import load_config
from src.utils.simulator import generate_synthetic_data
from src.visualization.plots import (
    SIMULATED_BADGE,
    plot_emg_signals,
    plot_feature_trends,
    plot_imu_emg_coupling,
    plot_imu_signals,
    plot_psd_spectrum,
)
from src.visualization.report_generator import (
    build_session_summary_markdown,
    export_figures_html_preview,
    save_session_report,
)


@pytest.fixture
def project_config():
    return load_config()


@pytest.fixture
def full_simulated_pipeline(project_config):
    """Run full offline pipeline on a 12 s 5.0 Hz IMU + EMG (+30 ms lead) dataset."""
    raw = generate_synthetic_data(
        config=project_config,
        duration_sec=12.0,
        tremor_freq_hz=5.0,
        accel_tremor_amp_g=0.16,
        gyro_tremor_amp_dps=26.0,
        include_emg=True,
        seed=42,
    )
    raw = _inject_emg_with_lead(raw, freq_hz=5.0, emg_lead_ms=30.0, seed=42)
    val = validate_dataframe(raw, project_config)
    proc = preprocess_imu_dataframe(raw, project_config)
    proc, emg_q = preprocess_emg_dataframe(proc, project_config)
    imu_f = extract_imu_features(proc, project_config)
    emg_f = extract_emg_features(proc, project_config)
    tremor_rep = analyze_tremor_session(
        imu_f, project_config, emg_features_df=emg_f, is_simulated=True
    )
    _, fusion_rep = evaluate_fusion_session(
        imu_f, emg_f, proc, project_config, is_simulated=True
    )
    return {
        "raw": raw,
        "proc": proc,
        "val": val,
        "emg_q": emg_q,
        "imu_f": imu_f,
        "emg_f": emg_f,
        "tremor_rep": tremor_rep,
        "fusion_rep": fusion_rep,
    }


def test_plot_imu_signals_modes_trace_counts_and_simulated_badge(
    project_config, full_simulated_pipeline
):
    proc = full_simulated_pipeline["proc"]

    # Filtered with magnitudes -> 6 axes + 2 magnitudes = 8 traces
    fig_filt = plot_imu_signals(
        proc, mode="filtered", include_magnitude=True, is_simulated=True, config=project_config
    )
    assert isinstance(fig_filt, go.Figure)
    assert len(fig_filt.data) == 8
    assert SIMULATED_BADGE in fig_filt.layout.title.text

    # Raw without magnitudes -> 6 traces, hardware (no simulated badge)
    fig_raw = plot_imu_signals(
        proc, mode="raw", include_magnitude=False, is_simulated=False, config=project_config
    )
    assert isinstance(fig_raw, go.Figure)
    assert len(fig_raw.data) == 6
    assert SIMULATED_BADGE not in fig_raw.layout.title.text

    # Comparison mode with magnitudes -> 2 raw + 2 filt + 2 mag = 6 traces
    fig_cmp = plot_imu_signals(
        proc, mode="comparison", include_magnitude=True, is_simulated=True, config=project_config
    )
    assert isinstance(fig_cmp, go.Figure)
    assert len(fig_cmp.data) == 6
    assert SIMULATED_BADGE in fig_cmp.layout.title.text

    # Invalid mode and missing filtered columns raise ValueError
    with pytest.raises(ValueError, match="mode must be one of"):
        plot_imu_signals(proc, mode="invalid", config=project_config)

    with pytest.raises(ValueError, match="Missing required filtered IMU columns"):
        plot_imu_signals(full_simulated_pipeline["raw"], mode="filtered", config=project_config)


def test_plot_emg_signals_traces_badge_and_missing_columns_error(
    project_config, full_simulated_pipeline
):
    proc = full_simulated_pipeline["proc"]

    fig_sim = plot_emg_signals(proc, is_simulated=True, config=project_config)
    assert isinstance(fig_sim, go.Figure)
    assert len(fig_sim.data) == 4  # raw, smooth, baseline_corrected, tremor_mod
    assert SIMULATED_BADGE in fig_sim.layout.title.text

    fig_hw = plot_emg_signals(proc, is_simulated=False, config=project_config)
    assert SIMULATED_BADGE not in fig_hw.layout.title.text

    # Raw DataFrame missing preprocessed EMG columns must raise clear ValueError
    with pytest.raises(ValueError, match="Missing required preprocessed EMG columns"):
        plot_emg_signals(full_simulated_pipeline["raw"], config=project_config)


def test_plot_psd_spectrum_shaded_tremor_band_and_optional_emg(
    project_config, full_simulated_pipeline
):
    proc = full_simulated_pipeline["proc"]

    # IMU-only PSD: 2 curves + 2 peak markers = 4 traces, 2 shaded tremor-band vrects
    fig_imu = plot_psd_spectrum(
        proc, config=project_config, include_emg=False, is_simulated=False
    )
    assert isinstance(fig_imu, go.Figure)
    assert len(fig_imu.data) == 4
    assert SIMULATED_BADGE not in fig_imu.layout.title.text
    vrects = [s for s in fig_imu.layout.shapes if s.type == "rect"]
    assert len(vrects) == 2
    assert vrects[0].x0 == 3.0 and vrects[0].x1 == 12.0

    # IMU + EMG PSD: 3 curves + 3 peak markers = 6 traces, 3 shaded vrects
    fig_all = plot_psd_spectrum(
        proc, config=project_config, include_emg=True, is_simulated=True
    )
    assert isinstance(fig_all, go.Figure)
    assert len(fig_all.data) == 6
    assert SIMULATED_BADGE in fig_all.layout.title.text
    vrects_all = [s for s in fig_all.layout.shapes if s.type == "rect"]
    assert len(vrects_all) == 3

    # Verify dominant accel peak marker sits at ~5.0 Hz
    peak_trace = fig_all.data[1]
    assert float(peak_trace.x[0]) == pytest.approx(5.0, abs=0.25)


def test_plot_feature_trends_imu_only_and_imu_emg(full_simulated_pipeline):
    imu_f = full_simulated_pipeline["imu_f"]
    emg_f = full_simulated_pipeline["emg_f"]

    fig_imu = plot_feature_trends(imu_f, emg_features_df=None, is_simulated=False)
    assert isinstance(fig_imu, go.Figure)
    assert len(fig_imu.data) == 4  # accel_rms, gyro_rms, accel_dom_freq, accel_power_ratio
    assert SIMULATED_BADGE not in fig_imu.layout.title.text

    fig_both = plot_feature_trends(imu_f, emg_features_df=emg_f, is_simulated=True)
    assert isinstance(fig_both, go.Figure)
    assert len(fig_both.data) == 7  # + emg_mod_dom_freq, emg_mod_power_ratio, emg_mav_v
    assert SIMULATED_BADGE in fig_both.layout.title.text


def test_plot_imu_emg_coupling_peak_lead_and_missing_columns_error(
    project_config, full_simulated_pipeline
):
    proc = full_simulated_pipeline["proc"]

    fig = plot_imu_emg_coupling(proc, config=project_config, is_simulated=True)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2  # cross-correlation curve + peak star marker
    assert SIMULATED_BADGE in fig.layout.title.text

    peak_marker = fig.data[1]
    assert float(peak_marker.x[0]) == pytest.approx(25.0, abs=10.0)
    assert abs(float(peak_marker.y[0])) > 0.85

    fig_hw = plot_imu_emg_coupling(proc, config=project_config, is_simulated=False)
    assert SIMULATED_BADGE not in fig_hw.layout.title.text

    # Missing preprocessed columns must raise clear ValueError
    with pytest.raises(ValueError, match="Missing preprocessed columns"):
        plot_imu_emg_coupling(full_simulated_pipeline["raw"], config=project_config)


def test_report_generator_imu_only_and_fused_modes_with_collision_safety(
    tmp_path, project_config, full_simulated_pipeline
):
    val = full_simulated_pipeline["val"]
    emg_q = full_simulated_pipeline["emg_q"]
    imu_f = full_simulated_pipeline["imu_f"]
    tremor_rep_fused = full_simulated_pipeline["tremor_rep"]
    fusion_rep = full_simulated_pipeline["fusion_rep"]

    # 1) IMU-only hardware mode
    tremor_rep_imu = analyze_tremor_session(
        imu_f, project_config, emg_features_df=None, is_simulated=False
    )
    hw_meta = {
        "session_name": "wrist_trial_1",
        "data_source": "hardware",
        "is_simulated": False,
        "notes": "MPU9250 bench capture",
    }
    md_hw = build_session_summary_markdown(
        metadata=hw_meta,
        validation_report=val,
        tremor_report=tremor_rep_imu,
    )
    assert ENGINEERING_DISCLAIMER in md_hw
    assert "WARNING — SIMULATED DATA" not in md_hw
    assert "MyoWare EMG Envelope Signal Quality" not in md_hw
    assert "IMU + EMG Sensor Fusion Comparison" not in md_hw

    saved_hw = save_session_report(
        metadata=hw_meta,
        validation_report=val,
        tremor_report=tremor_rep_imu,
        config=project_config,
        output_dir=tmp_path,
    )
    assert saved_hw["markdown_path"].exists()
    assert saved_hw["json_path"].exists()
    assert saved_hw["markdown_path"].name.startswith("RAW_REPORT_")
    assert saved_hw["json_path"].name.startswith("RAW_REPORT_")

    # 2) IMU + EMG fused simulated mode + collision-safety check
    sim_meta = {
        "session_name": "sim_5hz_coupled",
        "data_source": "simulated",
        "is_simulated": True,
        "notes": "Synthetic verification",
    }
    saved_sim_1 = save_session_report(
        metadata=sim_meta,
        validation_report=val,
        tremor_report=tremor_rep_fused,
        emg_quality_report=emg_q,
        fusion_report=fusion_rep,
        config=project_config,
        output_dir=tmp_path,
    )
    saved_sim_2 = save_session_report(
        metadata=sim_meta,
        validation_report=val,
        tremor_report=tremor_rep_fused,
        emg_quality_report=emg_q,
        fusion_report=fusion_rep,
        config=project_config,
        output_dir=tmp_path,
    )

    assert saved_sim_1["markdown_path"] != saved_sim_2["markdown_path"]
    assert saved_sim_1["json_path"] != saved_sim_2["json_path"]
    assert saved_sim_1["markdown_path"].name.startswith("SIM_REPORT_")

    md_sim = saved_sim_1["markdown"]
    assert "WARNING — SIMULATED DATA" in md_sim
    assert ENGINEERING_DISCLAIMER in md_sim
    assert "MyoWare EMG Envelope Signal Quality" in md_sim
    assert "IMU + EMG Sensor Fusion Comparison" in md_sim
    assert "confirmed_neuro_mechanical_tremor" in md_sim

    loaded_json = json.loads(saved_sim_1["json_path"].read_text(encoding="utf-8"))
    assert loaded_json["is_simulated"] is True
    assert loaded_json["disclaimer"] == ENGINEERING_DISCLAIMER
    assert loaded_json["sensor_fusion"]["fusion_classification"] == "confirmed_neuro_mechanical_tremor"

    # 3) HTML preview export smoke test
    fig = plot_imu_signals(
        full_simulated_pipeline["proc"], is_simulated=True, config=project_config
    )
    html_out = export_figures_html_preview([fig], tmp_path / "SIM_preview.html")
    assert html_out.exists()
    html_text = html_out.read_text(encoding="utf-8")
    assert ENGINEERING_DISCLAIMER in html_text
    assert SIMULATED_BADGE in html_text
