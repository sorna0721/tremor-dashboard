"""
Page 1 (Home / Overview) of the Tremor Monitoring & Analysis Streamlit Dashboard.

Launch from project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.ui_helpers import (
    render_provenance_banners,
    render_sidebar_controls,
    run_active_pipeline,
)
from src.utils.config_loader import get_active_columns


def main() -> None:
    st.set_page_config(
        page_title="Tremor Monitoring & Analysis — Overview",
        page_icon="📈",
        layout="wide",
    )

    config, active_df, active_meta = render_sidebar_controls()

    st.title("Tremor Monitoring & Analysis System — Overview")
    st.caption(
        f"v{config['project']['version']} | Offline Signal Analysis Dashboard "
        "(ESP32 + MPU9250 6-Axis IMU + Optional MyoWare Hardware Envelope)"
    )

    is_sim = bool(active_meta.get("is_simulated"))
    render_provenance_banners(is_sim, show_disclaimer=True)

    # Hardware & Configuration Status
    with st.expander("Hardware & Configuration Status (`config/settings.yaml`)", expanded=False):
        hw = config["hardware"]
        ser = config["serial"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("IMU Model", hw["imu_model"])
        c2.metric("EMG Model", hw["emg_model"], delta="Enabled" if hw["emg_enabled"] else "Disabled in YAML")
        c3.metric(
            "Target Sampling Rate",
            f"{hw['target_sampling_rate_hz']:.0f} Hz",
            delta="Verified" if hw["sampling_rate_verified"] else "Unverified on HW",
        )
        c4.metric("Serial Config", f"{ser['port']} @ {ser['baud_rate']}")
        st.caption(f"Configured Active Schema: `{', '.join(get_active_columns(config))}`")

    if active_df is None:
        st.info(
            "No recording is loaded yet. Select a saved recording in the sidebar, "
            "upload a CSV, or click **Generate 5 Hz Simulated Demo (IMU+EMG)** to begin."
        )
        return

    try:
        result = run_active_pipeline(config, active_df, active_meta)
    except ValueError as exc:
        st.error(f"Pipeline error on active recording: {exc}")
        return

    for warn in result.pipeline_warnings:
        st.warning(warn)

    # Section 1: Dataset Provenance & Validation KPIs
    st.subheader("Dataset Provenance & Timing Validation")
    val = result.validation_report
    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("Data Source", "SIMULATED" if result.is_simulated else "HARDWARE")
    v2.metric("Structurally Valid", "PASS" if val.is_valid else "FAIL")
    v3.metric("Estimated Rate", f"{val.estimated_fs_hz:.2f} Hz", delta=f"Target {val.target_fs_hz:.0f} Hz")
    v4.metric("Duration / Samples", f"{val.duration_sec:.2f} s", delta=f"{val.num_samples} rows")
    v5.metric("Dropped Gaps", str(val.dropped_packet_gaps), delta=f"NaNs: {val.missing_values_count}")

    if val.warnings:
        st.warning("Validation Warnings: " + " | ".join(val.warnings))

    # Section 2: Quick Engineering Analysis Summary
    st.subheader("Quick Engineering Session Summary")
    tremor = result.tremor_report
    if tremor is not None:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric(
            "Tremor Detected (IMU)",
            "Yes" if tremor.tremor_detected else "No",
            delta=f"{tremor.tremor_persistence_ratio * 100:.0f}% windows",
        )
        s2.metric("Dominant Freq", f"{tremor.representative_freq_hz:.2f} Hz")
        s3.metric("Engineering Band", tremor.frequency_band_category.split(" (")[0])
        s4.metric(
            "Engineering Intensity",
            tremor.engineering_intensity_tier,
            delta=f"Score {tremor.engineering_intensity_score:.2f}",
        )
        if result.fusion_report is not None:
            s5.metric(
                "IMU+EMG Fusion",
                result.fusion_report.fusion_classification.replace("_", " ").title(),
                delta=f"Lead {result.fusion_report.mean_emg_lead_ms:+.1f} ms",
            )
        else:
            s5.metric("Modality Mode", "IMU-Only", delta="No emg_v column")
    else:
        st.info("Windowed tremor metrics unavailable for recordings shorter than one analysis window.")

    # Section 3: Metadata & Raw Data Preview
    with st.expander("Active Recording Metadata & First 10 Samples", expanded=False):
        st.json(result.metadata)
        st.dataframe(active_df.head(10), use_container_width=True)


if __name__ == "__main__":
    main()
