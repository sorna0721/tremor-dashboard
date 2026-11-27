"""
Page 0 — Live Monitoring: Real-time ESP32 USB/UART serial streaming or
Simulated Live Stream (Testing Mode) with background ring-buffer capture,
live Plotly waveforms, and one-click session recording & activation.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.pipeline import load_config_cached, load_session_cached
from dashboard.ui_helpers import set_active_session
from src.acquisition.live_streamer import LiveSerialStreamer, LiveStreamStatus
from src.acquisition.serial_reader import list_available_ports
from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.visualization.plots import SIMULATED_BADGE, plot_imu_signals


def _build_live_emg_figure(
    window_df,
    is_simulated: bool,
    config: dict[str, Any],
) -> go.Figure:
    """Build a lightweight live MyoWare EMG envelope chart (0.0-3.3 V)."""
    ts_col = config["schema"]["timestamp_column"]
    emg_col = config["schema"]["optional_emg_columns"][0]
    ts = window_df[ts_col].to_numpy(dtype=float)
    t_sec = (ts - ts[0]) / 1000.0

    title = "Live MyoWare Hardware EMG Envelope (0–3.3 V)"
    if is_simulated:
        title = f"{SIMULATED_BADGE} {title}"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=window_df[emg_col].to_numpy(dtype=float),
            name=emg_col,
            mode="lines",
            line=dict(color="#009E73", width=1.6),
        )
    )
    sat_v = float(config["preprocessing"]["emg"]["adc_max_v"]) - float(
        config["preprocessing"]["emg"]["saturation_margin_v"]
    )
    fig.add_hline(
        y=sat_v,
        line_dash="dash",
        line_color="#D55E00",
        line_width=1.0,
        annotation_text=f"Saturation warning ({sat_v:.2f} V)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        template="plotly_white",
        height=300,
        margin=dict(l=60, r=30, t=55, b=45),
        xaxis_title="Window Time (s)",
        yaxis_title="Voltage (V)",
        yaxis=dict(range=[0.0, 3.4]),
    )
    return fig


def _assess_live_quality_label(status: LiveStreamStatus, target_fs: float) -> str:
    """Return a concise live data-quality health badge."""
    if status.last_error:
        return "Error / Disconnected"
    if not status.is_running:
        return "Idle"
    if status.valid_packets < 10:
        return "Buffering..."
    if status.corrupted_packets > 0:
        err_rate = status.corrupted_packets / max(1, status.valid_packets + status.corrupted_packets)
        if err_rate > 0.05:
            return "High Packet Errors"
    if status.estimated_fs_hz > 0:
        drift_pct = abs(status.estimated_fs_hz - target_fs) / target_fs * 100.0
        if drift_pct > 10.0:
            return "Rate Drift"
    return "Good"


def _render_live_telemetry_and_charts(
    streamer: LiveSerialStreamer | None,
    window_sec: float,
    config: dict[str, Any],
) -> None:
    """Render live telemetry KPIs and rolling Plotly charts from a streamer snapshot."""
    if streamer is None:
        st.info("Click **Connect / Start Stream** above to begin live monitoring.")
        return

    status = streamer.get_status()
    target_fs = float(config["hardware"]["target_sampling_rate_hz"])
    is_sim = status.mode == "simulated"

    if status.last_error:
        st.error(status.last_error)

    # Live Telemetry KPIs
    rec_sec = (
        status.recorded_samples / status.estimated_fs_hz
        if status.estimated_fs_hz > 0
        else status.recorded_samples / target_fs
    )
    conn_label = (
        "Streaming (Simulated)"
        if (status.is_running and is_sim)
        else ("Connected (ESP32)" if status.is_connected else "Disconnected")
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Connection Status", conn_label, delta=status.port)
    k2.metric(
        "Live Sampling Rate",
        f"{status.estimated_fs_hz:.1f} Hz",
        delta=f"Target {target_fs:.0f} Hz",
    )
    k3.metric(
        "Valid Packets",
        f"{status.valid_packets:,}",
        delta=f"Corrupted: {status.corrupted_packets}",
    )
    k4.metric(
        "Recording Buffer",
        f"{rec_sec:.1f} s",
        delta="REC active" if status.is_recording else f"{status.recorded_samples} samples",
    )
    k5.metric("Data Quality", _assess_live_quality_label(status, target_fs))

    window_df = streamer.get_window_dataframe(window_sec=window_sec)
    if len(window_df) < 2:
        st.caption("Waiting for incoming sensor packets...")
        return

    imu_fig = plot_imu_signals(
        window_df,
        mode="raw",
        include_magnitude=False,
        is_simulated=is_sim,
        config=config,
    )
    st.plotly_chart(imu_fig, use_container_width=True, key="live_imu_chart")

    emg_col = config["schema"]["optional_emg_columns"][0]
    if status.has_emg and emg_col in window_df.columns:
        emg_fig = _build_live_emg_figure(window_df, is_simulated=is_sim, config=config)
        st.plotly_chart(emg_fig, use_container_width=True, key="live_emg_chart")


@st.fragment(run_every=0.25)
def _render_live_panel_auto(window_sec: float, config: dict[str, Any]) -> None:
    """Auto-refreshing 4 Hz UI fragment while background producer thread streams at 200 Hz."""
    streamer: LiveSerialStreamer | None = st.session_state.get("live_streamer")
    _render_live_telemetry_and_charts(streamer, window_sec=window_sec, config=config)


def main() -> None:
    st.set_page_config(
        page_title="Live Monitoring — Tremor Monitoring",
        page_icon="📡",
        layout="wide",
    )

    config = load_config_cached()
    st.title("Live ESP32 Sensor Monitoring")
    st.caption(
        "Background-thread 200 Hz producer with bounded ring buffer & non-blocking "
        "live Plotly rendering."
    )

    streamer: LiveSerialStreamer | None = st.session_state.get("live_streamer")
    is_running = bool(streamer is not None and streamer.get_status().is_running)

    # Source selection (locked while actively streaming)
    source_options = [
        "Hardware ESP32 (USB Serial)",
        "Simulated Live Stream (Testing Mode)",
    ]
    default_idx = (
        1
        if (streamer is not None and streamer.mode == "simulated")
        else 0
    )
    selected_source = st.radio(
        "Live Stream Source",
        options=source_options,
        index=default_idx,
        horizontal=True,
        disabled=is_running,
    )
    is_sim_mode = selected_source == source_options[1]

    if is_sim_mode:
        st.warning(
            "**[SIMULATED LIVE STREAM — NOT CLINICAL]** Streaming synthetic 200 Hz "
            "waveforms in real time for hardware-free testing. Saved captures are "
            "automatically routed to `data/simulated/` with a `SIM_` prefix."
        )
    st.info(f"**Engineering Scope Notice:** {ENGINEERING_DISCLAIMER}")

    # Mode-specific configuration controls
    selected_port = str(config["serial"]["port"])
    baud_rate = int(config["serial"]["baud_rate"])
    sim_freq = 5.0
    sim_amp_g = 0.16
    sim_include_emg = True

    if not is_sim_mode:
        p1, p2, p3 = st.columns([2.5, 1, 1.5])
        if p2.button("Refresh COM Ports", disabled=is_running, use_container_width=True):
            st.session_state["detected_com_ports"] = list_available_ports()

        if "detected_com_ports" not in st.session_state:
            st.session_state["detected_com_ports"] = list_available_ports()
        detected_ports = st.session_state["detected_com_ports"]

        if detected_ports:
            port_labels = [
                f"{p['device']} — {p['description']}" for p in detected_ports
            ]
            port_devices = [p["device"] for p in detected_ports]
            choice = p1.selectbox(
                "Windows COM Port",
                options=list(range(len(port_devices))),
                format_func=lambda i: port_labels[i],
                disabled=is_running,
            )
            selected_port = port_devices[choice]
        else:
            selected_port = p1.text_input(
                "COM Port (none auto-detected; enter manually or switch to Simulated)",
                value=selected_port,
                disabled=is_running,
            )

        p3.metric("Configured Baud Rate", f"{baud_rate:,}", delta="from settings.yaml")
    else:
        s1, s2, s3 = st.columns([2, 2, 1.5])
        sim_freq = s1.slider(
            "Simulated Tremor Frequency (Hz)",
            min_value=0.0,
            max_value=12.0,
            value=5.0,
            step=0.5,
            disabled=is_running,
        )
        sim_amp_g = s2.slider(
            "Simulated Accel Amplitude (g)",
            min_value=0.05,
            max_value=0.35,
            value=0.16,
            step=0.02,
            disabled=is_running,
        )
        sim_include_emg = s3.checkbox(
            "Include Simulated EMG Envelope",
            value=True,
            disabled=is_running,
        )

    # Connection & window controls
    c1, c2, c3 = st.columns([1.5, 1.5, 2.5])
    if c1.button(
        "Connect / Start Stream",
        type="primary",
        disabled=is_running,
        use_container_width=True,
    ):
        if streamer is not None:
            streamer.stop()
        new_streamer = LiveSerialStreamer(
            config=config,
            mode="simulated" if is_sim_mode else "hardware",
            port=selected_port,
            baud_rate=baud_rate,
            ring_buffer_sec=20.0,
            sim_tremor_freq_hz=sim_freq,
            sim_accel_amp_g=sim_amp_g,
            sim_include_emg=sim_include_emg,
        )
        ok = new_streamer.start()
        st.session_state["live_streamer"] = new_streamer
        if not ok:
            st.error(new_streamer.get_status().last_error or "Failed to start stream.")
        else:
            st.rerun()

    if c2.button(
        "Disconnect / Stop Stream",
        disabled=not is_running,
        use_container_width=True,
    ):
        if streamer is not None:
            streamer.stop()
        st.rerun()

    window_sec = c3.slider(
        "Live Display Window (s)",
        min_value=2,
        max_value=15,
        value=5,
        step=1,
    )

    # Recording & Save Controls
    st.divider()
    st.subheader("Session Capture & Save")
    streamer = st.session_state.get("live_streamer")
    status_now = streamer.get_status() if streamer is not None else None
    is_rec = bool(status_now and status_now.is_recording)
    has_recorded = bool(status_now and status_now.recorded_samples >= 2)

    r1, r2, r3, r4 = st.columns([1.2, 1.2, 2.0, 2.0])
    if r1.button(
        "Start Recording",
        disabled=(not is_running) or is_rec,
        use_container_width=True,
    ):
        assert streamer is not None
        streamer.start_recording()
        st.rerun()

    if r2.button(
        "Stop Recording",
        disabled=not is_rec,
        use_container_width=True,
    ):
        assert streamer is not None
        streamer.stop_recording()
        st.rerun()

    default_name = (
        f"sim_live_{sim_freq:g}hz"
        if (status_now and status_now.mode == "simulated")
        else "esp32_live_trial"
    )
    session_name = r3.text_input("Session Name", value=default_name)
    session_notes = r4.text_input("Notes (posture, placement, task)", value="")

    if st.button(
        "Save Recording & Open in Offline Analysis",
        type="primary",
        disabled=(streamer is None) or is_rec or (not has_recorded),
    ):
        assert streamer is not None
        try:
            saved = streamer.save_recorded_session(
                session_name=session_name,
                notes=session_notes,
            )
            saved_path = saved["csv_path"]
            df_loaded, meta_loaded = load_session_cached(str(saved_path))
            set_active_session(df_loaded, meta_loaded, saved_path.name)
            st.success(
                f"Saved `{saved_path.name}` ({len(df_loaded)} samples, "
                f"source=`{saved['metadata']['data_source']}`) and set it as the "
                "active session across all offline dashboard pages!"
            )
        except ValueError as exc:
            st.error(str(exc))

    # Live Telemetry & Plots
    st.divider()
    if streamer is not None and streamer.get_status().is_running:
        _render_live_panel_auto(window_sec=float(window_sec), config=config)
    else:
        _render_live_telemetry_and_charts(streamer, window_sec=float(window_sec), config=config)


if __name__ == "__main__":
    main()
