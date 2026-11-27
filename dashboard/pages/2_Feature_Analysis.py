"""
Page 3 — Feature Analysis: Orientation-invariant Summed 3D Welch PSD,
sliding-window feature trends, and downloadable feature tables.
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.ui_helpers import (
    render_provenance_banners,
    render_sidebar_controls,
    run_active_pipeline,
)
from src.visualization.plots import plot_feature_trends, plot_psd_spectrum


def main() -> None:
    st.set_page_config(
        page_title="Feature Analysis — Tremor Monitoring",
        page_icon="📊",
        layout="wide",
    )

    config, active_df, active_meta = render_sidebar_controls()
    st.title("Spectral & Sliding-Window Feature Analysis")
    render_provenance_banners(bool(active_meta.get("is_simulated")), show_disclaimer=True)

    if active_df is None:
        st.info("Load or generate a session from the sidebar to explore spectral & windowed features.")
        return

    try:
        result = run_active_pipeline(config, active_df, active_meta)
    except ValueError as exc:
        st.error(f"Pipeline error: {exc}")
        return

    for warn in result.pipeline_warnings:
        st.warning(warn)

    # 1) Orientation-Invariant Summed 3D Welch PSD
    st.subheader("Orientation-Invariant Summed 3D Welch PSD")
    max_freq = st.slider(
        "Maximum Display Frequency (Hz)",
        min_value=15.0,
        max_value=min(60.0, max(20.0, result.fs_hz / 2.0)),
        value=30.0,
        step=5.0,
    )
    psd_fig = plot_psd_spectrum(
        result.processed_df,
        config=config,
        fs_hz=result.fs_hz,
        include_emg=result.has_emg,
        is_simulated=result.is_simulated,
        max_freq_hz=max_freq,
    )
    st.plotly_chart(psd_fig, use_container_width=True)

    # 2) Sliding-Window Feature Trends
    st.divider()
    st.subheader("Sliding-Window Feature Evolution")
    if result.imu_features_df is not None:
        trends_fig = plot_feature_trends(
            result.imu_features_df,
            emg_features_df=result.emg_features_df,
            is_simulated=result.is_simulated,
        )
        st.plotly_chart(trends_fig, use_container_width=True)

        # 3) Expandable Windowed Feature Tables
        with st.expander("Windowed IMU Feature Table", expanded=False):
            st.dataframe(result.imu_features_df, use_container_width=True)
            st.download_button(
                "Download IMU Features CSV",
                data=result.imu_features_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{'SIM' if result.is_simulated else 'RAW'}_imu_features.csv",
                mime="text/csv",
            )

        if result.emg_features_df is not None:
            with st.expander("Windowed MyoWare EMG Feature Table", expanded=False):
                st.dataframe(result.emg_features_df, use_container_width=True)
                st.download_button(
                    "Download EMG Features CSV",
                    data=result.emg_features_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{'SIM' if result.is_simulated else 'RAW'}_emg_features.csv",
                    mime="text/csv",
                )
    else:
        st.info("Recording is shorter than one analysis window; no windowed features available.")


if __name__ == "__main__":
    main()
