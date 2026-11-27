"""
Page 4 — Tremor & Fusion Analysis: Engineering tremor assessment,
IMU-only vs. EMG-only vs. Fused comparison, electromechanical lag curve,
and Markdown + JSON session report export.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.ui_helpers import (
    render_provenance_banners,
    render_sidebar_controls,
    run_active_pipeline,
)
from src.visualization.plots import plot_imu_emg_coupling
from src.visualization.report_generator import (
    build_session_summary_markdown,
    save_session_report,
)


def main() -> None:
    st.set_page_config(
        page_title="Tremor & Fusion Analysis — Tremor Monitoring",
        page_icon="🔬",
        layout="wide",
    )

    config, active_df, active_meta = render_sidebar_controls()
    st.title("Tremor Characterization & IMU + EMG Sensor Fusion")
    render_provenance_banners(bool(active_meta.get("is_simulated")), show_disclaimer=True)

    if active_df is None:
        st.info("Load or generate a session from the sidebar to run tremor and fusion analysis.")
        return

    try:
        result = run_active_pipeline(config, active_df, active_meta)
    except ValueError as exc:
        st.error(f"Pipeline error: {exc}")
        return

    for warn in result.pipeline_warnings:
        st.warning(warn)

    tremor = result.tremor_report
    if tremor is None:
        st.info("Recording is too short for windowed tremor analysis.")
        return

    # 1) Engineering Tremor Analysis Summary
    st.subheader("1. Engineering Tremor Assessment (IMU)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Tremor Detected",
        "Yes" if tremor.tremor_detected else "No",
        delta=f"{tremor.detected_windows}/{tremor.num_windows} windows ({tremor.tremor_persistence_ratio * 100:.0f}%)",
    )
    k2.metric(
        "Dominant Frequency",
        f"{tremor.representative_freq_hz:.2f} Hz",
        delta=f"Std {tremor.accel_freq_stability_std_hz:.2f} Hz",
    )
    k3.metric("Engineering Band", tremor.frequency_band_category)
    k4.metric(
        "Engineering Intensity",
        tremor.engineering_intensity_tier,
        delta=f"Score {tremor.engineering_intensity_score:.2f}",
    )
    k5.metric(
        "Temporal Trend",
        tremor.temporal_trend.trend_label.replace("_", " ").title(),
        delta=f"CV {tremor.temporal_trend.accel_rms_cv:.3f}",
    )
    st.caption(f"*{tremor.intensity_scale_note}*")

    # 2) IMU + EMG Sensor Fusion Section
    st.divider()
    st.subheader("2. IMU + EMG Sensor Fusion & Electromechanical Coupling")

    fusion = result.fusion_report
    if fusion is not None:
        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric(
            "Fusion State",
            fusion.fusion_classification.replace("_", " ").title(),
        )
        f2.metric("Coupling Score", f"{fusion.mean_coupling_score:.2f}")
        f3.metric("Peak Cross-Corr |r|", f"{fusion.mean_imu_emg_peak_corr:.2f}")
        f4.metric(
            "EMG Lead Lag",
            f"{fusion.mean_emg_lead_ms:+.1f} ms",
            delta="Positive = EMG leads IMU",
        )
        f5.metric(
            "Freq Mismatch",
            f"{fusion.mean_freq_mismatch_hz:.2f} Hz",
            delta=f"Locked {fusion.freq_locked_ratio * 100:.0f}%",
        )

        # Modality Comparison Table
        comp_df = pd.DataFrame(
            [
                {
                    "Modality": "IMU-Only",
                    "Tremor-Like Detected": fusion.imu_only_verdict.tremor_like_detected,
                    "Dominant Freq (Hz)": fusion.imu_only_verdict.dominant_freq_hz,
                    "Persistence (%)": round(fusion.imu_only_verdict.persistence_ratio * 100.0, 1),
                    "Summary": fusion.imu_only_verdict.summary_label,
                },
                {
                    "Modality": "EMG-Only",
                    "Tremor-Like Detected": fusion.emg_only_verdict.tremor_like_detected,
                    "Dominant Freq (Hz)": fusion.emg_only_verdict.dominant_freq_hz,
                    "Persistence (%)": round(fusion.emg_only_verdict.persistence_ratio * 100.0, 1),
                    "Summary": fusion.emg_only_verdict.summary_label,
                },
                {
                    "Modality": "Fused IMU+EMG",
                    "Tremor-Like Detected": fusion.fused_verdict.tremor_like_detected,
                    "Dominant Freq (Hz)": fusion.fused_verdict.dominant_freq_hz,
                    "Persistence (%)": round(fusion.fused_verdict.persistence_ratio * 100.0, 1),
                    "Summary": fusion.fused_verdict.summary_label,
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        coupling_fig = plot_imu_emg_coupling(
            result.processed_df,
            config=config,
            fs_hz=result.fs_hz,
            is_simulated=result.is_simulated,
        )
        st.plotly_chart(coupling_fig, use_container_width=True)
    else:
        st.info(
            "Active recording is **IMU-only**. Load an IMU+EMG recording or "
            "generate the 5 Hz simulated demo in the sidebar to view sensor fusion "
            "and electromechanical lag coupling."
        )

    # 3) Save & Download Session Report (.md + .json)
    st.divider()
    st.subheader("3. Session Summary Report Export")

    md_text = build_session_summary_markdown(
        metadata=result.metadata,
        validation_report=result.validation_report,
        tremor_report=tremor,
        emg_quality_report=result.emg_quality_report,
        fusion_report=fusion,
    )
    json_preview = json.dumps(
        {
            "disclaimer": tremor.disclaimer,
            "is_simulated": result.is_simulated,
            "metadata": result.metadata,
            "tremor_analysis": tremor.to_dict(),
            "sensor_fusion": fusion.to_dict() if fusion is not None else None,
        },
        indent=2,
    )

    b1, b2, b3 = st.columns(3)
    if b1.button("Save Session Report to reports/ (.md + .json)", type="primary", use_container_width=True):
        saved = save_session_report(
            metadata=result.metadata,
            validation_report=result.validation_report,
            tremor_report=tremor,
            emg_quality_report=result.emg_quality_report,
            fusion_report=fusion,
            config=config,
        )
        st.success(
            f"Saved report:\n- `{saved['markdown_path']}`\n- `{saved['json_path']}`"
        )

    prefix = "SIM_REPORT" if result.is_simulated else "RAW_REPORT"
    slug = str(result.metadata.get("session_name") or "session")
    b2.download_button(
        "Download Markdown Report (.md)",
        data=md_text.encode("utf-8"),
        file_name=f"{prefix}_{slug}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    b3.download_button(
        "Download JSON Report (.json)",
        data=json_preview.encode("utf-8"),
        file_name=f"{prefix}_{slug}.json",
        mime="application/json",
        use_container_width=True,
    )

    with st.expander("Preview Markdown Session Report", expanded=False):
        st.markdown(md_text)


if __name__ == "__main__":
    main()
