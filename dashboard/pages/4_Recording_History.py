"""
Page 5 — Recording History: Browse all hardware (data/raw/) and simulated
(data/simulated/) sessions and activate any recording across the dashboard.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.pipeline import discover_recordings, load_session_cached
from dashboard.ui_helpers import (
    render_provenance_banners,
    render_sidebar_controls,
    set_active_session,
)


def main() -> None:
    st.set_page_config(
        page_title="Recording History — Tremor Monitoring",
        page_icon="🗂️",
        layout="wide",
    )

    config, _, active_meta = render_sidebar_controls()
    st.title("Recording History (`data/raw/` & `data/simulated/`)")
    render_provenance_banners(bool(active_meta.get("is_simulated")), show_disclaimer=False)

    c_filter, c_refresh = st.columns([3, 1])
    source_filter = c_filter.radio(
        "Filter by Data Source",
        options=["All", "Hardware (RAW_)", "Simulated (SIM_)"],
        horizontal=True,
    )
    if c_refresh.button("Refresh List", use_container_width=True):
        st.rerun()

    recordings = discover_recordings(config)
    if source_filter == "Hardware (RAW_)":
        recordings = [r for r in recordings if not r["is_simulated"]]
    elif source_filter == "Simulated (SIM_)":
        recordings = [r for r in recordings if r["is_simulated"]]

    if not recordings:
        st.info("No recordings match the selected filter.")
        return

    table_df = pd.DataFrame(
        [
            {
                "Filename": r["filename"],
                "Source": "SIMULATED" if r["is_simulated"] else "HARDWARE",
                "Saved At": r["saved_at"] or "—",
                "Duration (s)": r["duration_sec"] if r["duration_sec"] is not None else "—",
                "Est. Rate (Hz)": r["estimated_fs_hz"] if r["estimated_fs_hz"] is not None else "—",
                "Samples": r["num_samples"] if r["num_samples"] is not None else "—",
                "Valid": r["is_valid"] if r["is_valid"] is not None else "—",
                "EMG": "Yes" if r["emg_enabled"] else "No",
                "Notes": r["notes"],
            }
            for r in recordings
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Activate a Recording")
    choice_idx = st.selectbox(
        "Select recording to load as active session",
        options=list(range(len(recordings))),
        format_func=lambda i: (
            f"[{'SIM' if recordings[i]['is_simulated'] else 'RAW'}] "
            f"{recordings[i]['filename']}"
        ),
    )
    if st.button("Load as Active Session", type="primary"):
        chosen = recordings[choice_idx]
        df_loaded, meta_loaded = load_session_cached(str(chosen["csv_path"]))
        set_active_session(df_loaded, meta_loaded, chosen["filename"])
        st.success(
            f"Activated `{chosen['filename']}`! Navigate to **Overview**, "
            "**Signal Processing**, **Feature Analysis**, or **Tremor & Fusion** to inspect."
        )


if __name__ == "__main__":
    main()
