"""
Reusable interactive Plotly figure builders for the Tremor Monitoring System.

All builders return ``plotly.graph_objects.Figure`` instances ready to render
directly in Streamlit via ``st.plotly_chart(fig, use_container_width=True)``
or export as standalone interactive HTML.

Every figure clearly stamps ``[SIMULATED DATA]`` in its title whenever
``is_simulated=True`` so synthetic datasets are never mistaken for hardware or
clinical recordings.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal as sp_signal

from src.features.emg_features import compute_emg_modulation_psd
from src.features.imu_features import compute_summed_3d_psd
from src.fusion.sensor_fusion import (
    VALID_REFERENCE_MODALITIES,
    project_imu_principal_axis,
)
from src.preprocessing.imu_preprocessor import (
    compute_vector_magnitude,
    estimate_sampling_rate_hz,
)
from src.utils.config_loader import load_config

SIMULATED_BADGE = "[SIMULATED DATA]"

# Colorblind-friendly engineering palette (Okabe-Ito inspired)
COLOR_X = "#0072B2"
COLOR_Y = "#D55E00"
COLOR_Z = "#009E73"
COLOR_MAG = "#CC79A7"
COLOR_RAW = "#999999"
COLOR_EMG_SMOOTH = "#009E73"
COLOR_EMG_BASE = "#56B4E9"
COLOR_EMG_MOD = "#0072B2"
COLOR_PEAK = "#D55E00"


def _format_title(title: str, is_simulated: bool) -> str:
    """Prefix figure title with [SIMULATED DATA] when displaying simulated data."""
    return f"{SIMULATED_BADGE} {title}" if is_simulated else title


def _relative_time_sec(df: pd.DataFrame, ts_col: str = "timestamp_ms") -> np.ndarray:
    """Return time vector in seconds relative to the first sample."""
    if len(df) == 0:
        raise ValueError("Cannot plot an empty DataFrame.")
    if ts_col not in df.columns:
        raise ValueError(f"Timestamp column '{ts_col}' not found in DataFrame.")
    ts = df[ts_col].to_numpy(dtype=float)
    return (ts - ts[0]) / 1000.0


def _apply_standard_layout(
    fig: go.Figure,
    title: str,
    is_simulated: bool,
    *,
    height: int = 620,
) -> go.Figure:
    """Apply consistent, clean dashboard styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=_format_title(title, is_simulated), x=0.02, xanchor="left"),
        template="plotly_white",
        height=height,
        hovermode="x unified",
        margin=dict(l=65, r=40, t=85, b=55),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
    )
    return fig


def plot_imu_signals(
    df: pd.DataFrame,
    mode: str = "filtered",
    include_magnitude: bool = True,
    is_simulated: bool = False,
    *,
    config: dict[str, Any] | None = None,
    comparison_axes: tuple[str, str] | None = None,
) -> go.Figure:
    """Build an interactive 2-row Accelerometer + Gyroscope time-series figure.

    Args:
        df: Raw or preprocessed IMU DataFrame.
        mode: One of ``"raw"``, ``"filtered"``, or ``"comparison"``.
        include_magnitude: When True, overlays 3D Euclidean vector magnitude
            traces (``accel_mag_*`` and ``gyro_mag_*``).
        is_simulated: Stamps ``[SIMULATED DATA]`` in the title when True.
        config: Optional config dict; loads config/settings.yaml if omitted.
        comparison_axes: Optional ``(accel_col, gyro_col)`` pair overlaid in
            ``mode="comparison"`` (defaults to ``("ax_g", "gy_dps")``).

    Returns:
        Interactive ``plotly.graph_objects.Figure``.

    Raises:
        ValueError: If ``mode`` is invalid or required columns are missing.
    """
    valid_modes = ("raw", "filtered", "comparison")
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")

    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    ax_col, ay_col, az_col, gx_col, gy_col, gz_col = imu_cols

    t_sec = _relative_time_sec(df, ts_col=ts_col)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Accelerometer (g)", "Gyroscope (deg/s)"),
    )

    if mode in ("raw", "filtered"):
        suffix = "_filt" if mode == "filtered" else ""
        req_cols = [f"{c}{suffix}" for c in imu_cols]
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required {mode} IMU columns for plotting: {missing}"
            )

        acc_cols = req_cols[:3]
        gyro_cols = req_cols[3:6]
        axis_colors = (COLOR_X, COLOR_Y, COLOR_Z)

        for col, color in zip(acc_cols, axis_colors):
            fig.add_trace(
                go.Scatter(
                    x=t_sec,
                    y=df[col].to_numpy(dtype=float),
                    name=col,
                    mode="lines",
                    line=dict(color=color, width=1.4),
                ),
                row=1,
                col=1,
            )

        for col, color in zip(gyro_cols, axis_colors):
            fig.add_trace(
                go.Scatter(
                    x=t_sec,
                    y=df[col].to_numpy(dtype=float),
                    name=col,
                    mode="lines",
                    line=dict(color=color, width=1.4),
                ),
                row=2,
                col=1,
            )

        if include_magnitude:
            acc_mag_col = "accel_mag_filt_g" if mode == "filtered" else "accel_mag_raw_g"
            gyro_mag_col = (
                "gyro_mag_filt_dps" if mode == "filtered" else "gyro_mag_raw_dps"
            )
            acc_mag = (
                df[acc_mag_col].to_numpy(dtype=float)
                if acc_mag_col in df.columns
                else compute_vector_magnitude(
                    df[acc_cols[0]], df[acc_cols[1]], df[acc_cols[2]]
                )
            )
            gyro_mag = (
                df[gyro_mag_col].to_numpy(dtype=float)
                if gyro_mag_col in df.columns
                else compute_vector_magnitude(
                    df[gyro_cols[0]], df[gyro_cols[1]], df[gyro_cols[2]]
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=t_sec,
                    y=acc_mag,
                    name=acc_mag_col,
                    mode="lines",
                    line=dict(color=COLOR_MAG, width=1.4, dash="dash"),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=t_sec,
                    y=gyro_mag,
                    name=gyro_mag_col,
                    mode="lines",
                    line=dict(color=COLOR_MAG, width=1.4, dash="dash"),
                ),
                row=2,
                col=1,
            )

        title = f"6-Axis IMU Signals ({mode.title()})"
    else:
        acc_axis, gyro_axis = comparison_axes or (ax_col, gy_col)
        needed = [acc_axis, f"{acc_axis}_filt", gyro_axis, f"{gyro_axis}_filt"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing columns required for IMU comparison plot: {missing}"
            )

        fig.add_trace(
            go.Scatter(
                x=t_sec,
                y=df[acc_axis].to_numpy(dtype=float),
                name=f"{acc_axis} (raw)",
                mode="lines",
                line=dict(color=COLOR_RAW, width=1.1),
                opacity=0.7,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t_sec,
                y=df[f"{acc_axis}_filt"].to_numpy(dtype=float),
                name=f"{acc_axis}_filt",
                mode="lines",
                line=dict(color=COLOR_X, width=1.7),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t_sec,
                y=df[gyro_axis].to_numpy(dtype=float),
                name=f"{gyro_axis} (raw)",
                mode="lines",
                line=dict(color=COLOR_RAW, width=1.1),
                opacity=0.7,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t_sec,
                y=df[f"{gyro_axis}_filt"].to_numpy(dtype=float),
                name=f"{gyro_axis}_filt",
                mode="lines",
                line=dict(color=COLOR_Y, width=1.7),
            ),
            row=2,
            col=1,
        )

        if include_magnitude:
            if "accel_mag_filt_g" in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=t_sec,
                        y=df["accel_mag_filt_g"].to_numpy(dtype=float),
                        name="accel_mag_filt_g",
                        mode="lines",
                        line=dict(color=COLOR_MAG, width=1.3, dash="dash"),
                    ),
                    row=1,
                    col=1,
                )
            if "gyro_mag_filt_dps" in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=t_sec,
                        y=df["gyro_mag_filt_dps"].to_numpy(dtype=float),
                        name="gyro_mag_filt_dps",
                        mode="lines",
                        line=dict(color=COLOR_MAG, width=1.3, dash="dash"),
                    ),
                    row=2,
                    col=1,
                )

        title = f"IMU Raw vs. Filtered Comparison ({acc_axis} & {gyro_axis})"

    fig.update_yaxes(title_text="Accel (g)", row=1, col=1)
    fig.update_yaxes(title_text="Gyro (deg/s)", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    return _apply_standard_layout(fig, title, is_simulated, height=620)


def plot_emg_signals(
    df: pd.DataFrame,
    is_simulated: bool = False,
    *,
    config: dict[str, Any] | None = None,
    emg_col: str | None = None,
) -> go.Figure:
    """Build a 2-row interactive MyoWare EMG envelope & tremor modulation figure.

    Row 1 displays non-negative envelope voltages (raw, smoothed, baseline-corrected).
    Row 2 displays zero-mean AC tremor modulation (``emg_v_tremor_mod``) on its
    own axis so positive activation and zero-mean AC oscillations never collide.

    Raises:
        ValueError: If required preprocessed EMG columns are missing.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    ts_col = schema["timestamp_column"]
    optional_emg = schema.get("optional_emg_columns", [])
    base_col = emg_col or (optional_emg[0] if optional_emg else "emg_v")

    smooth_col = f"{base_col}_smooth"
    base_corr_col = f"{base_col}_baseline_corrected"
    mod_col = f"{base_col}_tremor_mod"

    required = [base_col, smooth_col, base_corr_col, mod_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required preprocessed EMG columns for plotting: {missing}. "
            "Run preprocess_emg_dataframe() first."
        )

    t_sec = _relative_time_sec(df, ts_col=ts_col)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "MyoWare Hardware Envelope — Activation Intensity (>= 0 V)",
            "Extracted Tremor Burst Modulation (Zero-Mean AC, 1.5–20 Hz)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=df[base_col].to_numpy(dtype=float),
            name=f"{base_col} (raw envelope)",
            mode="lines",
            line=dict(color=COLOR_RAW, width=1.0),
            opacity=0.65,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=df[smooth_col].to_numpy(dtype=float),
            name=f"{smooth_col} (LP smoothed)",
            mode="lines",
            line=dict(color=COLOR_EMG_SMOOTH, width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=df[base_corr_col].to_numpy(dtype=float),
            name=f"{base_corr_col} (above baseline)",
            mode="lines",
            line=dict(color=COLOR_EMG_BASE, width=1.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=df[mod_col].to_numpy(dtype=float),
            name=mod_col,
            mode="lines",
            line=dict(color=COLOR_EMG_MOD, width=1.6),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#777777", line_width=1.0, row=2, col=1)

    fig.update_yaxes(title_text="Envelope (V)", row=1, col=1)
    fig.update_yaxes(title_text="AC Mod (V)", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)

    return _apply_standard_layout(
        fig,
        "MyoWare EMG Envelope & Tremor Modulation",
        is_simulated,
        height=600,
    )


def plot_psd_spectrum(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    fs_hz: float | None = None,
    include_emg: bool = False,
    is_simulated: bool = False,
    *,
    max_freq_hz: float = 30.0,
    emg_col: str | None = None,
) -> go.Figure:
    """Plot orientation-invariant Summed 3D Welch PSD (Accel, Gyro, optional EMG).

    Shades the configured ``3.0-12.0 Hz`` physiological tremor band and marks
    each modality's dominant spectral peak inside the analysis band.

    Raises:
        ValueError: If required filtered IMU (or EMG modulation) columns are missing.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    feat_cfg = active_config["features"]

    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    filt_cols = [f"{c}_filt" for c in imu_cols]
    missing_imu = [c for c in filt_cols if c not in df.columns]
    if missing_imu:
        raise ValueError(
            f"Missing required filtered IMU columns for PSD plot: {missing_imu}"
        )

    optional_emg = schema.get("optional_emg_columns", [])
    base_emg = emg_col or (optional_emg[0] if optional_emg else "emg_v")
    emg_mod_col = f"{base_emg}_tremor_mod"
    if include_emg and emg_mod_col not in df.columns:
        raise ValueError(
            f"Missing EMG modulation column '{emg_mod_col}' required when include_emg=True."
        )

    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else estimate_sampling_rate_hz(df, timestamp_col=ts_col)
    )
    tr_low = float(feat_cfg["tremor_band_low_hz"])
    tr_high = float(feat_cfg["tremor_band_high_hz"])
    an_low = float(feat_cfg["analysis_band_low_hz"])
    an_high = float(feat_cfg["analysis_band_high_hz"])
    nperseg = min(len(df), int(round(effective_fs * float(feat_cfg["window_sec"]))))

    f_acc, psd_acc = compute_summed_3d_psd(
        df[filt_cols[0]].to_numpy(dtype=float),
        df[filt_cols[1]].to_numpy(dtype=float),
        df[filt_cols[2]].to_numpy(dtype=float),
        fs_hz=effective_fs,
        nperseg=nperseg,
    )
    f_gyro, psd_gyro = compute_summed_3d_psd(
        df[filt_cols[3]].to_numpy(dtype=float),
        df[filt_cols[4]].to_numpy(dtype=float),
        df[filt_cols[5]].to_numpy(dtype=float),
        fs_hz=effective_fs,
        nperseg=nperseg,
    )

    panels: list[tuple[str, str, np.ndarray, np.ndarray, str]] = [
        ("Accelerometer Summed 3D PSD (Px + Py + Pz)", "PSD (g²/Hz)", f_acc, psd_acc, COLOR_X),
        ("Gyroscope Summed 3D PSD (Px + Py + Pz)", "PSD ((deg/s)²/Hz)", f_gyro, psd_gyro, COLOR_Y),
    ]
    if include_emg:
        f_emg, psd_emg = compute_emg_modulation_psd(
            df[emg_mod_col].to_numpy(dtype=float),
            fs_hz=effective_fs,
            nperseg=nperseg,
        )
        panels.append(
            ("MyoWare EMG Modulation PSD (1.5–20 Hz)", "PSD (V²/Hz)", f_emg, psd_emg, COLOR_Z)
        )

    num_rows = len(panels)
    fig = make_subplots(
        rows=num_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=[p[0] for p in panels],
    )

    freq_cap = min(float(max_freq_hz), effective_fs / 2.0)

    for row_idx, (_, y_label, freqs, psd, color) in enumerate(panels, start=1):
        disp_mask = freqs <= freq_cap
        fig.add_trace(
            go.Scatter(
                x=freqs[disp_mask],
                y=psd[disp_mask],
                name=y_label.split(" ")[0] + f" PSD (row {row_idx})",
                mode="lines",
                line=dict(color=color, width=1.8),
                fill="tozeroy",
                fillcolor="rgba(0, 114, 178, 0.06)",
                showlegend=False,
            ),
            row=row_idx,
            col=1,
        )
        fig.add_vrect(
            x0=tr_low,
            x1=tr_high,
            fillcolor="rgba(0, 114, 178, 0.12)",
            line_width=0,
            annotation_text=f"Tremor Band ({tr_low:g}–{tr_high:g} Hz)" if row_idx == 1 else None,
            annotation_position="top right",
            row=row_idx,
            col=1,
        )

        # Highlight dominant peak inside analysis band
        an_mask = (freqs >= an_low) & (freqs <= an_high)
        if np.any(an_mask) and float(np.max(psd[an_mask])) > 0.0:
            an_f = freqs[an_mask]
            an_p = psd[an_mask]
            peak_i = int(np.argmax(an_p))
            peak_f = float(an_f[peak_i])
            peak_p = float(an_p[peak_i])
            fig.add_trace(
                go.Scatter(
                    x=[peak_f],
                    y=[peak_p],
                    name=f"Peak {peak_f:.2f} Hz",
                    mode="markers+text",
                    text=[f"{peak_f:.2f} Hz"],
                    textposition="top center",
                    marker=dict(color=COLOR_PEAK, size=9, symbol="diamond"),
                ),
                row=row_idx,
                col=1,
            )

        fig.update_yaxes(title_text=y_label, row=row_idx, col=1)

    fig.update_xaxes(title_text="Frequency (Hz)", range=[0.0, freq_cap], row=num_rows, col=1)
    height = 760 if include_emg else 580
    return _apply_standard_layout(
        fig,
        f"Orientation-Invariant Summed 3D Welch PSD (@ {effective_fs:.1f} Hz)",
        is_simulated,
        height=height,
    )


def plot_feature_trends(
    imu_features_df: pd.DataFrame,
    emg_features_df: pd.DataFrame | None = None,
    is_simulated: bool = False,
) -> go.Figure:
    """Plot sliding-window evolution of amplitude, dominant frequency, and power ratio.

    Works in IMU-only mode (3 rows) and expands automatically to 4 rows when
    aligned ``emg_features_df`` is provided.
    """
    if len(imu_features_df) == 0:
        raise ValueError("Cannot plot feature trends for an empty imu_features_df.")

    req_imu = (
        "start_time_sec",
        "accel_rms_g",
        "gyro_rms_dps",
        "accel_dom_freq_hz",
        "accel_tremor_power_ratio",
    )
    missing_imu = [c for c in req_imu if c not in imu_features_df.columns]
    if missing_imu:
        raise ValueError(f"Missing IMU feature columns for trend plot: {missing_imu}")

    use_emg = emg_features_df is not None
    if use_emg:
        if len(emg_features_df) == 0:
            raise ValueError("Cannot plot feature trends for an empty emg_features_df.")
        req_emg = ("start_time_sec", "emg_mav_v", "emg_mod_dom_freq_hz")
        missing_emg = [c for c in req_emg if c not in emg_features_df.columns]
        if missing_emg:
            raise ValueError(f"Missing EMG feature columns for trend plot: {missing_emg}")

    t_imu = imu_features_df["start_time_sec"].to_numpy(dtype=float)

    num_rows = 4 if use_emg else 3
    specs = [[{"secondary_y": True}]] + [[{"secondary_y": False}] for _ in range(num_rows - 1)]
    subtitles = [
        "3D Tremor Amplitude (Accel RMS & Gyro RMS)",
        "Dominant Oscillation Frequency (Hz)",
        "Tremor-Band Power Ratio (3–12 Hz / 1.5–20 Hz)",
    ]
    if use_emg:
        subtitles.append("MyoWare EMG Mean Activation Above Baseline (V)")

    fig = make_subplots(
        rows=num_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        specs=specs,
        subplot_titles=subtitles,
    )

    # Row 1: Accel RMS & Gyro RMS
    fig.add_trace(
        go.Scatter(
            x=t_imu,
            y=imu_features_df["accel_rms_g"].to_numpy(dtype=float),
            name="accel_rms_g",
            mode="lines+markers",
            line=dict(color=COLOR_X, width=2.0),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_imu,
            y=imu_features_df["gyro_rms_dps"].to_numpy(dtype=float),
            name="gyro_rms_dps",
            mode="lines+markers",
            line=dict(color=COLOR_Y, width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    # Row 2: Dominant frequency with shaded 3-12 Hz physiological tremor band
    fig.add_trace(
        go.Scatter(
            x=t_imu,
            y=imu_features_df["accel_dom_freq_hz"].to_numpy(dtype=float),
            name="accel_dom_freq_hz",
            mode="lines+markers",
            line=dict(color=COLOR_X, width=2.0),
        ),
        row=2,
        col=1,
    )
    fig.add_hrect(
        y0=3.0,
        y1=12.0,
        fillcolor="rgba(0, 114, 178, 0.10)",
        line_width=0,
        row=2,
        col=1,
    )

    # Row 3: Tremor-band power ratio
    fig.add_trace(
        go.Scatter(
            x=t_imu,
            y=imu_features_df["accel_tremor_power_ratio"].to_numpy(dtype=float),
            name="accel_tremor_power_ratio",
            mode="lines+markers",
            line=dict(color=COLOR_MAG, width=2.0),
        ),
        row=3,
        col=1,
    )

    if use_emg and emg_features_df is not None:
        t_emg = emg_features_df["start_time_sec"].to_numpy(dtype=float)
        fig.add_trace(
            go.Scatter(
                x=t_emg,
                y=emg_features_df["emg_mod_dom_freq_hz"].to_numpy(dtype=float),
                name="emg_mod_dom_freq_hz",
                mode="lines+markers",
                line=dict(color=COLOR_Z, width=2.0, dash="dot"),
            ),
            row=2,
            col=1,
        )
        if "emg_mod_tremor_power_ratio" in emg_features_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=t_emg,
                    y=emg_features_df["emg_mod_tremor_power_ratio"].to_numpy(dtype=float),
                    name="emg_mod_tremor_power_ratio",
                    mode="lines+markers",
                    line=dict(color=COLOR_Z, width=1.8, dash="dot"),
                ),
                row=3,
                col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=t_emg,
                y=emg_features_df["emg_mav_v"].to_numpy(dtype=float),
                name="emg_mav_v",
                mode="lines+markers",
                line=dict(color=COLOR_EMG_SMOOTH, width=2.0),
            ),
            row=4,
            col=1,
        )
        fig.update_yaxes(title_text="MAV (V)", row=4, col=1)

    fig.update_yaxes(title_text="Accel RMS (g)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Gyro RMS (deg/s)", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Freq (Hz)", row=2, col=1)
    fig.update_yaxes(title_text="Power Ratio", range=[0.0, 1.05], row=3, col=1)
    fig.update_xaxes(title_text="Window Start Time (s)", row=num_rows, col=1)

    return _apply_standard_layout(
        fig,
        "Sliding-Window Feature Trends",
        is_simulated,
        height=820 if use_emg else 680,
    )


def plot_imu_emg_coupling(
    processed_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    fs_hz: float | None = None,
    is_simulated: bool = False,
    *,
    reference_modality: str | None = None,
    emg_col: str | None = None,
) -> go.Figure:
    """Plot normalized cross-correlation vs. lag between signed 1st-PCA IMU and EMG.

    Lag convention:
        Positive lag (ms) = **EMG bursts lead IMU motion** (electromechanical delay).

    Raises:
        ValueError: If required filtered IMU axes or ``emg_v_tremor_mod`` are missing.
    """
    active_config = config if config is not None else load_config()
    schema = active_config["schema"]
    fusion_cfg = active_config["fusion"]

    ref_mod = reference_modality or str(fusion_cfg["imu_reference_modality"])
    if ref_mod not in VALID_REFERENCE_MODALITIES:
        raise ValueError(
            f"reference_modality must be one of {VALID_REFERENCE_MODALITIES}, got {ref_mod!r}"
        )

    ts_col = schema["timestamp_column"]
    imu_cols = schema["required_imu_columns"]
    imu_filt_cols = (
        [f"{c}_filt" for c in imu_cols[:3]]
        if ref_mod == "accel"
        else [f"{c}_filt" for c in imu_cols[3:6]]
    )
    optional_emg = schema.get("optional_emg_columns", [])
    base_emg = emg_col or (optional_emg[0] if optional_emg else "emg_v")
    emg_mod_col = f"{base_emg}_tremor_mod"

    missing = [c for c in (*imu_filt_cols, emg_mod_col) if c not in processed_df.columns]
    if missing:
        raise ValueError(
            f"Missing preprocessed columns required for IMU-EMG coupling plot: {missing}"
        )

    effective_fs = (
        float(fs_hz)
        if fs_hz is not None
        else estimate_sampling_rate_hz(processed_df, timestamp_col=ts_col)
    )
    max_lag_ms = float(fusion_cfg["max_lag_ms"])
    min_corr = float(fusion_cfg["min_cross_corr"])

    imu_1d = project_imu_principal_axis(
        processed_df[imu_filt_cols[0]].to_numpy(dtype=float),
        processed_df[imu_filt_cols[1]].to_numpy(dtype=float),
        processed_df[imu_filt_cols[2]].to_numpy(dtype=float),
    )
    emg_mod = processed_df[emg_mod_col].to_numpy(dtype=float)

    imu_c = imu_1d - np.mean(imu_1d)
    emg_c = emg_mod - np.mean(emg_mod)
    denom = float(np.sqrt(np.sum(imu_c**2) * np.sum(emg_c**2)))

    lags = sp_signal.correlation_lags(len(imu_c), len(emg_c), mode="full")
    lags_ms = lags * (1000.0 / effective_fs)
    lag_mask = np.abs(lags_ms) <= max_lag_ms + 1e-9
    lags_win = lags_ms[lag_mask]

    if denom <= 1e-12:
        corr_win = np.zeros_like(lags_win, dtype=float)
        peak_lag_ms = 0.0
        peak_corr_val = 0.0
    else:
        corr_full = sp_signal.correlate(imu_c, emg_c, mode="full") / denom
        corr_win = corr_full[lag_mask]
        abs_corr = np.abs(corr_win)
        abs_idx = int(np.argmax(abs_corr))
        peak_abs = float(abs_corr[abs_idx])
        pos_idx = int(np.argmax(corr_win))
        chosen = pos_idx if (corr_win[pos_idx] >= 0.95 * peak_abs and corr_win[pos_idx] > 0.0) else abs_idx
        peak_lag_ms = float(lags_win[chosen])
        peak_corr_val = float(corr_win[chosen])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=lags_win,
            y=corr_win,
            name=f"Cross-Correlation ({ref_mod.title()} 1st PCA vs. {emg_mod_col})",
            mode="lines",
            line=dict(color=COLOR_X, width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[peak_lag_ms],
            y=[peak_corr_val],
            name=f"Peak r={peak_corr_val:+.2f} @ {peak_lag_ms:+.1f} ms",
            mode="markers+text",
            text=[f"r={peak_corr_val:+.2f} @ {peak_lag_ms:+.1f} ms"],
            textposition="top center" if peak_corr_val >= 0 else "bottom center",
            marker=dict(color=COLOR_PEAK, size=11, symbol="star"),
        )
    )

    fig.add_vline(x=0.0, line_dash="dash", line_color="#666666", line_width=1.0)
    fig.add_vline(x=peak_lag_ms, line_dash="dot", line_color=COLOR_PEAK, line_width=1.3)
    fig.add_hline(
        y=min_corr,
        line_dash="dash",
        line_color="#009E73",
        line_width=1.0,
        annotation_text=f"+min_corr ({min_corr:.2f})",
        annotation_position="top right",
    )
    fig.add_hline(y=-min_corr, line_dash="dash", line_color="#009E73", line_width=1.0)

    fig.update_xaxes(
        title_text="Lag (ms) — Positive = EMG Leads IMU Motion",
        range=[-max_lag_ms, max_lag_ms],
    )
    fig.update_yaxes(title_text="Normalized Cross-Correlation (r)", range=[-1.1, 1.15])

    return _apply_standard_layout(
        fig,
        f"IMU–EMG Cross-Correlation Coupling ({ref_mod.title()} 1st PCA vs. EMG)",
        is_simulated,
        height=460,
    )
