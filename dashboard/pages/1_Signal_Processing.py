"""
Page 2 — Signal Processing: Interactive IMU Butterworth filter controls,
raw vs. filtered overlays, and MyoWare EMG envelope quality inspection.
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.ui_helpers import (
    get_filter_overrides,
    render_provenance_banners,
    render_sidebar_controls,
    run_active_pipeline,
)
from src.visualization.plots import plot_emg_signals, plot_imu_signals


def main() -> None:
    st.set_page_config(
        page_title="Signal Processing — Tremor Monitoring",
        page_icon="〰️",
        layout="wide",
    )

    config, active_df, active_meta = render_sidebar_controls()
    st.title("Signal Processing & Preprocessing Inspection")
    render_provenance_banners(bool(active_meta.get("is_simulated")), show_disclaimer=False)

    if active_df is None:
        st.info("Load or generate a session from the sidebar to inspect signal preprocessing.")
        return

    imu_defaults = config["preprocessing"]["imu"]
    current = get_filter_overrides(config)

    st.subheader("Interactive IMU Zero-Phase Butterworth Band-Pass Controls")
    st.caption(
        "Temporary overrides apply only to the current dashboard session and never "
        "overwrite `config/settings.yaml`."
    )

    c1, c2, c3, c4, c5 = st.columns([2, 2, 1.5, 1.5, 1.5])
    low_hz = c1.slider(
        "Low Cutoff (Hz)",
        min_value=0.5,
        max_value=5.0,
        value=float(current["bandpass_low_hz"]),
        step=0.25,
    )
    high_hz = c2.slider(
        "High Cutoff (Hz)",
        min_value=8.0,
        max_value=45.0,
        value=float(current["bandpass_high_hz"]),
        step=1.0,
    )
    order = c3.selectbox(
        "Filter Order",
        options=[2, 3, 4, 6],
        index=[2, 3, 4, 6].index(int(current["filter_order"]))
        if int(current["filter_order"]) in (2, 3, 4, 6)
        else 2,
    )
    detrend = c4.checkbox(
        "Linear Detrend",
        value=bool(current["detrend_before_filter"]),
    )
    if c5.button("Reset Defaults", use_container_width=True):
        st.session_state["imu_filter_overrides"] = {
            "bandpass_low_hz": float(imu_defaults["bandpass_low_hz"]),
            "bandpass_high_hz": float(imu_defaults["bandpass_high_hz"]),
            "filter_order": int(imu_defaults["filter_order"]),
            "detrend_before_filter": bool(imu_defaults.get("detrend_before_filter", True)),
        }
        st.rerun()

    if low_hz >= high_hz:
        st.error("Low cutoff frequency must be strictly less than high cutoff frequency.")
        return

    st.session_state["imu_filter_overrides"] = {
        "bandpass_low_hz": float(low_hz),
        "bandpass_high_hz": float(high_hz),
        "filter_order": int(order),
        "detrend_before_filter": bool(detrend),
    }

    try:
        result = run_active_pipeline(config, active_df, active_meta)
    except ValueError as exc:
        st.error(f"Filter or preprocessing error: {exc}")
        return

    # IMU View Options (changing view mode does NOT recompute cached DSP!)
    v1, v2, v3, v4 = st.columns([2, 1.5, 1.5, 1.5])
    view_mode = v1.radio(
        "IMU Display Mode",
        options=["comparison", "filtered", "raw"],
        horizontal=True,
    )
    include_mag = v2.checkbox("Overlay 3D Magnitude", value=True)
    imu_cols = config["schema"]["required_imu_columns"]
    acc_axis = v3.selectbox("Comparison Accel Axis", options=imu_cols[:3], index=0)
    gyro_axis = v4.selectbox("Comparison Gyro Axis", options=imu_cols[3:6], index=1)

    imu_fig = plot_imu_signals(
        result.processed_df,
        mode=view_mode,
        include_magnitude=include_mag,
        is_simulated=result.is_simulated,
        config=config,
        comparison_axes=(acc_axis, gyro_axis),
    )
    st.plotly_chart(imu_fig, use_container_width=True)

    # MyoWare EMG Envelope Section
    st.divider()
    st.subheader("MyoWare Hardware EMG Envelope Preprocessing")
    if result.has_emg and result.emg_quality_report is not None:
        q = result.emg_quality_report
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Signal Usable", "Yes" if q.is_usable else "No")
        m2.metric("Tonic Baseline", f"{q.estimated_baseline_v:.3f} V")
        m3.metric("Voltage Range", f"{q.min_v:.2f}–{q.max_v:.2f} V")
        m4.metric("High-Rail Sat (>=3.25 V)", f"{q.high_rail_saturation_pct:.1f}%")
        m5.metric("Flatline Detected", "Yes" if q.is_flatline else "No")

        if q.warnings:
            st.warning("EMG Quality Warnings: " + " | ".join(q.warnings))

        emg_fig = plot_emg_signals(
            result.processed_df,
            is_simulated=result.is_simulated,
            config=config,
        )
        st.plotly_chart(emg_fig, use_container_width=True)
    else:
        st.info(
            "Active recording is **IMU-only** (`emg_v` column not present). "
            "Load an IMU+EMG recording or generate the 5 Hz simulated demo in the "
            "sidebar to inspect MyoWare envelope preprocessing."
        )


if __name__ == "__main__":
    main()
