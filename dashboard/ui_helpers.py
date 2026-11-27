"""
Shared Streamlit UI components for provenance banners, disclaimer display,
sidebar dataset selection, and session-state synchronization across pages.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.pipeline import (
    OfflinePipelineResult,
    discover_recordings,
    generate_demo_simulated_session,
    load_config_cached,
    load_session_cached,
    run_offline_pipeline_cached,
)
from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER


def set_active_session(
    df: pd.DataFrame,
    metadata: dict[str, Any],
    source_label: str,
) -> None:
    """Persist the active session DataFrame and metadata into st.session_state."""
    st.session_state["active_raw_df"] = df.copy()
    st.session_state["active_metadata"] = dict(metadata)
    st.session_state["active_source_label"] = source_label


def get_filter_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Return active temporary IMU filter settings from session_state (or defaults)."""
    imu_cfg = config["preprocessing"]["imu"]
    if "imu_filter_overrides" not in st.session_state:
        st.session_state["imu_filter_overrides"] = {
            "bandpass_low_hz": float(imu_cfg["bandpass_low_hz"]),
            "bandpass_high_hz": float(imu_cfg["bandpass_high_hz"]),
            "filter_order": int(imu_cfg["filter_order"]),
            "detrend_before_filter": bool(imu_cfg.get("detrend_before_filter", True)),
        }
    return dict(st.session_state["imu_filter_overrides"])


def render_provenance_banners(
    is_simulated: bool,
    *,
    show_disclaimer: bool = True,
) -> None:
    """Display prominent simulated-data warning and non-diagnostic disclaimer."""
    if is_simulated:
        st.warning(
            "**[SIMULATED DATA — NOT CLINICAL]** The active recording is offline "
            "synthetic data for engineering verification, not physical hardware "
            "or patient/clinical measurements."
        )
    if show_disclaimer:
        st.info(f"**Engineering Scope Notice:** {ENGINEERING_DISCLAIMER}")


def render_sidebar_controls() -> tuple[dict[str, Any], pd.DataFrame | None, dict[str, Any]]:
    """Render shared sidebar dataset selector and return (config, active_df, active_meta)."""
    config = load_config_cached()

    with st.sidebar:
        st.header("Session Selector")
        recordings = discover_recordings(config)

        # Auto-load newest available recording on initial visit if none active yet
        if "active_raw_df" not in st.session_state and recordings:
            newest = recordings[0]
            try:
                df_init, meta_init = load_session_cached(str(newest["csv_path"]))
                set_active_session(df_init, meta_init, newest["filename"])
            except Exception as exc:  # pragma: no cover - defensive UI guard
                st.error(f"Failed to auto-load newest session: {exc}")

        # 1) Select from saved recordings in data/raw/ and data/simulated/
        st.subheader("1. Saved Recordings")
        if recordings:
            options = [
                f"[{'SIM' if r['is_simulated'] else 'RAW'}] {r['filename']}"
                for r in recordings
            ]
            selected_idx = st.selectbox(
                "Choose recording (data/raw & data/simulated)",
                options=list(range(len(options))),
                format_func=lambda i: options[i],
                key="sidebar_recording_choice",
            )
            if st.button("Load Selected Recording", use_container_width=True):
                chosen = recordings[selected_idx]
                df_sel, meta_sel = load_session_cached(str(chosen["csv_path"]))
                set_active_session(df_sel, meta_sel, chosen["filename"])
                st.success(f"Loaded {chosen['filename']}")
        else:
            st.caption("No recordings found yet in `data/raw/` or `data/simulated/`.")

        st.divider()

        # 2) Quick 5 Hz Simulated Demo Generator
        st.subheader("2. Quick Simulated Demo")
        if st.button(
            "Generate 5 Hz Simulated Demo (IMU+EMG)",
            type="primary",
            use_container_width=True,
        ):
            demo_df, demo_meta, demo_path = generate_demo_simulated_session(
                config=config,
                duration_sec=12.0,
                tremor_freq_hz=5.0,
                emg_lead_ms=30.0,
                include_emg=True,
                save_to_disk=True,
            )
            label = demo_path.name if demo_path is not None else demo_meta["session_name"]
            set_active_session(demo_df, demo_meta, label)
            st.success(f"Generated & activated {label}")

        st.divider()

        # 3) Upload an external CSV
        st.subheader("3. Upload CSV")
        uploaded = st.file_uploader(
            "Upload IMU / IMU+EMG CSV",
            type=["csv"],
            key="sidebar_csv_uploader",
        )
        if uploaded is not None:
            default_sim = uploaded.name.upper().startswith("SIM_")
            upload_source = st.radio(
                "Uploaded Data Provenance",
                options=["simulated", "hardware"],
                index=0 if default_sim else 1,
                horizontal=True,
                key="sidebar_upload_source",
            )
            if st.button("Activate Uploaded CSV", use_container_width=True):
                try:
                    up_df = pd.read_csv(uploaded)
                    up_meta = {
                        "session_name": Path(uploaded.name).stem,
                        "csv_filename": uploaded.name,
                        "data_source": upload_source,
                        "is_simulated": upload_source == "simulated",
                        "notes": f"Uploaded via Streamlit dashboard ({uploaded.name}).",
                    }
                    set_active_session(up_df, up_meta, uploaded.name)
                    st.success(f"Activated {uploaded.name}")
                except Exception as exc:
                    st.error(f"Could not parse uploaded CSV: {exc}")

        st.divider()
        active_label = st.session_state.get("active_source_label")
        if active_label:
            is_sim_flag = bool(
                (st.session_state.get("active_metadata") or {}).get("is_simulated")
            )
            badge = "SIMULATED" if is_sim_flag else "HARDWARE"
            st.caption(f"**Active Session:** `{active_label}` ({badge})")

    active_df = st.session_state.get("active_raw_df")
    active_meta = st.session_state.get("active_metadata") or {}
    return config, active_df, active_meta


def run_active_pipeline(
    config: dict[str, Any],
    df: pd.DataFrame,
    metadata: dict[str, Any],
) -> OfflinePipelineResult:
    """Execute the cached offline pipeline using active session_state filter overrides."""
    overrides = get_filter_overrides(config)
    meta_json = json.dumps(metadata, sort_keys=True, default=str)
    return run_offline_pipeline_cached(
        df=df,
        metadata_json=meta_json,
        lowcut_hz=overrides["bandpass_low_hz"],
        highcut_hz=overrides["bandpass_high_hz"],
        filter_order=overrides["filter_order"],
        detrend=overrides["detrend_before_filter"],
    )
