"""
Session summary report generator (Markdown + structured JSON) for the
Tremor Monitoring & Analysis System.

Builds transparent engineering reports supporting both IMU-only and combined
IMU + MyoWare EMG fused sessions, enforces simulated-vs-hardware prefixing
(``SIM_REPORT_`` vs. ``RAW_REPORT_``), and always includes the non-diagnostic
engineering disclaimer.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import re
from typing import Any

from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def _to_mapping(obj: Any) -> dict[str, Any]:
    """Convert a dataclass instance or mapping to a plain dictionary."""
    if obj is None:
        return {}
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Expected a dataclass or dict, got {type(obj).__name__}.")


def _sanitize_slug(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "session"


def _build_unique_report_paths(
    target_dir: Path,
    session_name: str,
    is_simulated: bool,
) -> tuple[Path, Path]:
    """Generate collision-safe timestamped .md and .json report paths."""
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_slug(session_name)
    prefix = "SIM_REPORT_" if is_simulated else "RAW_REPORT_"
    base_stem = f"{prefix}{timestamp_str}_{safe_name}"

    md_path = target_dir / f"{base_stem}.md"
    json_path = target_dir / f"{base_stem}.json"
    counter = 1
    while md_path.exists() or json_path.exists():
        md_path = target_dir / f"{base_stem}_{counter}.md"
        json_path = target_dir / f"{base_stem}_{counter}.json"
        counter += 1

    return md_path, json_path


def build_session_summary_markdown(
    metadata: dict[str, Any],
    validation_report: Any,
    tremor_report: Any,
    emg_quality_report: Any | None = None,
    fusion_report: Any | None = None,
) -> str:
    """Build a structured Markdown engineering report for a monitoring session.

    Works cleanly in IMU-only mode (``emg_quality_report=None``,
    ``fusion_report=None``) and automatically expands to include MyoWare EMG
    signal quality and IMU+EMG fusion comparison sections when supplied.
    """
    meta = _to_mapping(metadata)
    val = _to_mapping(validation_report)
    tremor = _to_mapping(tremor_report)
    emg_q = _to_mapping(emg_quality_report) if emg_quality_report is not None else None
    fusion = _to_mapping(fusion_report) if fusion_report is not None else None

    is_simulated = bool(meta.get("is_simulated")) or meta.get("data_source") == "simulated"
    session_name = meta.get("session_name", "unnamed_session")
    data_source = meta.get("data_source", "simulated" if is_simulated else "hardware")
    generated_at = datetime.now().isoformat(timespec="seconds")
    disclaimer = tremor.get("disclaimer") or ENGINEERING_DISCLAIMER

    lines: list[str] = [
        f"# Tremor Monitoring Session Report — `{session_name}`",
        "",
        f"- **Generated:** `{generated_at}`",
        f"- **Data Source:** `{data_source}` (`is_simulated={is_simulated}`)",
        f"- **Analysis Mode:** `{tremor.get('analysis_mode', 'imu_only')}`",
    ]
    if meta.get("csv_filename"):
        lines.append(f"- **Source CSV:** `{meta['csv_filename']}`")
    if meta.get("notes"):
        lines.append(f"- **Session Notes:** {meta['notes']}")

    lines.append("")
    if is_simulated:
        lines.extend(
            [
                "> **WARNING — SIMULATED DATA:** This report was generated from "
                "offline synthetic waveforms for engineering verification, NOT from "
                "physical hardware or human/clinical recordings.",
                "",
            ]
        )

    lines.extend(
        [
            f"> **Engineering Prototype Disclaimer:** {disclaimer}",
            "",
            "---",
            "",
            "## 1. Data Quality & Timing Validation",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Structurally Valid | `{val.get('is_valid')}` |",
            f"| Samples | `{val.get('num_samples')}` |",
            f"| Duration | `{val.get('duration_sec')} s` |",
            f"| Target Sampling Rate | `{val.get('target_fs_hz')} Hz` |",
            f"| Measured Sampling Rate | `{val.get('estimated_fs_hz')} Hz` |",
            f"| Missing (NaN) Values | `{val.get('missing_values_count')}` |",
            f"| Non-Monotonic Timestamps | `{val.get('non_monotonic_timestamps')}` |",
            f"| Dropped Packet Gaps | `{val.get('dropped_packet_gaps')}` |",
            "",
        ]
    )

    val_warnings = val.get("warnings") or []
    val_errors = val.get("errors") or []
    if val_warnings:
        lines.append(f"- **Validation Warnings:** {', '.join(val_warnings)}")
    if val_errors:
        lines.append(f"- **Validation Errors:** {', '.join(val_errors)}")
    if val_warnings or val_errors:
        lines.append("")

    trend = tremor.get("temporal_trend") or {}
    lines.extend(
        [
            "## 2. Engineering Tremor Analysis (IMU)",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Tremor Detected | `{tremor.get('tremor_detected')}` |",
            f"| Persistence Ratio | `{float(tremor.get('tremor_persistence_ratio', 0.0)) * 100.0:.1f}%` "
            f"(`{tremor.get('detected_windows')}/{tremor.get('num_windows')}` windows) |",
            f"| Representative Frequency | `{tremor.get('representative_freq_hz')} Hz` |",
            f"| Accel / Gyro Dominant Freq | `{tremor.get('dominant_accel_freq_hz')} Hz` / "
            f"`{tremor.get('dominant_gyro_freq_hz')} Hz` |",
            f"| Freq Stability Std (Accel / Gyro) | `{tremor.get('accel_freq_stability_std_hz')} Hz` / "
            f"`{tremor.get('gyro_freq_stability_std_hz')} Hz` |",
            f"| Engineering Frequency Band | `{tremor.get('frequency_band_category')}` |",
            f"| Engineering Intensity Tier | `{tremor.get('engineering_intensity_tier')}` "
            f"(score: `{tremor.get('engineering_intensity_score')}`) |",
            f"| Mean 3D RMS (Accel / Gyro) | `{tremor.get('mean_accel_rms_g')} g` / "
            f"`{tremor.get('mean_gyro_rms_dps')} deg/s` |",
            f"| Tremor Power Ratio (Accel / Gyro) | `{tremor.get('mean_accel_tremor_power_ratio')}` / "
            f"`{tremor.get('mean_gyro_tremor_power_ratio')}` |",
            f"| Spectral Entropy (Accel / Gyro) | `{tremor.get('mean_accel_spectral_entropy')}` / "
            f"`{tremor.get('mean_gyro_spectral_entropy')}` |",
            f"| Temporal Trend | `{trend.get('trend_label', 'N/A')}` "
            f"(accel slope: `{trend.get('accel_rms_slope_g_per_sec', 0.0)} g/s`, "
            f"CV: `{trend.get('accel_rms_cv', 0.0)}`) |",
            "",
        ]
    )
    if tremor.get("intensity_scale_note"):
        lines.extend([f"*{tremor['intensity_scale_note']}*", ""])

    if emg_q is not None:
        lines.extend(
            [
                "## 3. MyoWare EMG Envelope Signal Quality",
                "",
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| Usable Signal | `{emg_q.get('is_usable')}` |",
                f"| Voltage Range | `{emg_q.get('min_v')} V` to `{emg_q.get('max_v')} V` "
                f"(std: `{emg_q.get('std_v')} V`) |",
                f"| Estimated Tonic Baseline | `{emg_q.get('estimated_baseline_v')} V` |",
                f"| High-Rail Saturation (>= 3.25 V) | `{emg_q.get('high_rail_saturation_pct')}%` "
                f"(saturated: `{emg_q.get('is_saturated')}`) |",
                f"| Flatline Detected | `{emg_q.get('is_flatline')}` |",
                f"| Dominant EMG Pattern | `{tremor.get('emg_dominant_pattern', 'N/A')}` |",
                "",
            ]
        )
        emg_warnings = emg_q.get("warnings") or []
        if emg_warnings:
            lines.extend([f"- **EMG Quality Warnings:** {', '.join(emg_warnings)}", ""])

    if fusion is not None:
        imu_v = fusion.get("imu_only_verdict") or {}
        emg_v = fusion.get("emg_only_verdict") or {}
        fus_v = fusion.get("fused_verdict") or {}
        section_num = 4 if emg_q is not None else 3
        def _escape_cell(text: Any) -> str:
            return str(text or "").replace("|", "\\|")

        lines.extend(
            [
                f"## {section_num}. IMU + EMG Sensor Fusion Comparison",
                "",
                "| Modality | Tremor-Like Detected | Dominant Freq (Hz) | Persistence | Summary |",
                "| :--- | :---: | ---: | ---: | :--- |",
                f"| **IMU-Only** | `{imu_v.get('tremor_like_detected')}` | "
                f"`{imu_v.get('dominant_freq_hz')}` | "
                f"`{float(imu_v.get('persistence_ratio', 0.0)) * 100.0:.0f}%` | "
                f"{_escape_cell(imu_v.get('summary_label', ''))} |",
                f"| **EMG-Only** | `{emg_v.get('tremor_like_detected')}` | "
                f"`{emg_v.get('dominant_freq_hz')}` | "
                f"`{float(emg_v.get('persistence_ratio', 0.0)) * 100.0:.0f}%` | "
                f"{_escape_cell(emg_v.get('summary_label', ''))} |",
                f"| **Fused IMU+EMG** | `{fus_v.get('tremor_like_detected')}` | "
                f"`{fus_v.get('dominant_freq_hz')}` | "
                f"`{float(fus_v.get('persistence_ratio', 0.0)) * 100.0:.0f}%` | "
                f"{_escape_cell(fus_v.get('summary_label', ''))} |",
                "",
                f"- **Fusion Classification:** `{fusion.get('fusion_classification')}`",
                f"- **Mean Frequency Mismatch:** `{fusion.get('mean_freq_mismatch_hz')} Hz` "
                f"(locked in `{float(fusion.get('freq_locked_ratio', 0.0)) * 100.0:.0f}%` of windows)",
                f"- **Mean Peak Cross-Correlation:** `{fusion.get('mean_imu_emg_peak_corr')}`",
                f"- **Mean Electromechanical EMG Lead:** `{fusion.get('mean_emg_lead_ms')} ms` "
                "(positive = EMG leads IMU motion)",
                f"- **Mean Neuro-Mechanical Coupling Score:** `{fusion.get('mean_coupling_score')}`",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def save_session_report(
    metadata: dict[str, Any],
    validation_report: Any,
    tremor_report: Any,
    *,
    emg_quality_report: Any | None = None,
    fusion_report: Any | None = None,
    config: dict[str, Any] | None = None,
    session_name: str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Export both Markdown (.md) and structured JSON (.json) session reports.

    Uses collision-safe timestamped filenames prefixed with ``SIM_REPORT_`` for
    simulated sessions and ``RAW_REPORT_`` for hardware recordings.
    """
    active_config = config if config is not None else load_config()
    meta = _to_mapping(metadata)
    is_simulated = bool(meta.get("is_simulated")) or meta.get("data_source") == "simulated"
    label = session_name or str(meta.get("session_name") or "session")

    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else PROJECT_ROOT / active_config["paths"]["reports_dir"]
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    md_path, json_path = _build_unique_report_paths(
        target_dir=target_dir,
        session_name=label,
        is_simulated=is_simulated,
    )

    markdown_text = build_session_summary_markdown(
        metadata=meta,
        validation_report=validation_report,
        tremor_report=tremor_report,
        emg_quality_report=emg_quality_report,
        fusion_report=fusion_report,
    )

    tremor_dict = _to_mapping(tremor_report)
    payload: dict[str, Any] = {
        "generated_at_iso": datetime.now().isoformat(timespec="seconds"),
        "disclaimer": tremor_dict.get("disclaimer") or ENGINEERING_DISCLAIMER,
        "is_simulated": is_simulated,
        "metadata": meta,
        "validation": _to_mapping(validation_report),
        "tremor_analysis": tremor_dict,
        "emg_quality": _to_mapping(emg_quality_report) if emg_quality_report is not None else None,
        "sensor_fusion": _to_mapping(fusion_report) if fusion_report is not None else None,
    }

    md_path.write_text(markdown_text, encoding="utf-8")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    logger.info("Saved session report to %s and %s", md_path, json_path)
    return {
        "markdown_path": md_path,
        "json_path": json_path,
        "markdown": markdown_text,
        "payload": payload,
    }


def export_figures_html_preview(
    figures: list[Any],
    output_path: Path | str,
    *,
    page_title: str = "[SIMULATED DATA] Tremor Monitoring Dashboard Preview",
) -> Path:
    """Combine multiple Plotly figures into one lightweight interactive HTML file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'><head><meta charset='utf-8'>",
        f"<title>{page_title}</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;background:#fafafa;color:#222;}"
        ".card{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:12px;margin-bottom:20px;}"
        ".banner{background:#fff3cd;border:1px solid #ffeeba;padding:12px 16px;border-radius:6px;margin-bottom:18px;}</style>",
        "</head><body>",
        f"<h1>{page_title}</h1>",
        f"<div class='banner'><strong>Disclaimer:</strong> {ENGINEERING_DISCLAIMER}</div>",
    ]
    for idx, fig in enumerate(figures):
        html_snippet = fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if idx == 0 else False,
        )
        parts.append(f"<div class='card'>{html_snippet}</div>")
    parts.append("</body></html>")

    path.write_text("\n".join(parts), encoding="utf-8")
    logger.info("Exported interactive Plotly HTML preview to %s", path)
    return path


if __name__ == "__main__":
    from src.acquisition.validator import validate_dataframe
    from src.analysis.tremor_analyzer import analyze_tremor_session
    from src.features.emg_features import extract_emg_features
    from src.features.imu_features import extract_imu_features
    from src.fusion.sensor_fusion import _inject_emg_with_lead, evaluate_fusion_session
    from src.preprocessing.emg_preprocessor import preprocess_emg_dataframe
    from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
    from src.utils.simulator import generate_synthetic_data
    from src.visualization.plots import (
        plot_emg_signals,
        plot_feature_trends,
        plot_imu_emg_coupling,
        plot_imu_signals,
        plot_psd_spectrum,
    )

    cfg = load_config()
    raw_df = generate_synthetic_data(
        config=cfg,
        duration_sec=12.0,
        tremor_freq_hz=5.0,
        accel_tremor_amp_g=0.16,
        gyro_tremor_amp_dps=26.0,
        include_emg=True,
        seed=42,
    )
    raw_df = _inject_emg_with_lead(raw_df, freq_hz=5.0, emg_lead_ms=30.0, seed=42)

    val_report = validate_dataframe(raw_df, cfg)
    proc_df = preprocess_imu_dataframe(raw_df, cfg)
    proc_df, emg_q = preprocess_emg_dataframe(proc_df, cfg)

    imu_feats = extract_imu_features(proc_df, cfg)
    emg_feats = extract_emg_features(proc_df, cfg)
    tremor_rep = analyze_tremor_session(
        imu_feats, cfg, emg_features_df=emg_feats, is_simulated=True
    )
    _, fusion_rep = evaluate_fusion_session(
        imu_feats, emg_feats, proc_df, cfg, is_simulated=True
    )

    # Build all 5 reusable Plotly figures
    figs = [
        plot_imu_signals(proc_df, mode="filtered", include_magnitude=True, is_simulated=True, config=cfg),
        plot_emg_signals(proc_df, is_simulated=True, config=cfg),
        plot_psd_spectrum(proc_df, config=cfg, include_emg=True, is_simulated=True),
        plot_feature_trends(imu_feats, emg_features_df=emg_feats, is_simulated=True),
        plot_imu_emg_coupling(proc_df, config=cfg, is_simulated=True),
    ]

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    html_path = export_figures_html_preview(
        figs,
        reports_dir / "SIM_visualization_preview.html",
        page_title="[SIMULATED DATA] 5.0 Hz IMU + EMG Tremor Analysis Preview",
    )

    demo_meta = {
        "session_name": "5hz_imu_emg_preview",
        "data_source": "simulated",
        "is_simulated": True,
        "notes": "End-to-end offline synthetic 5.0 Hz tremor with +30 ms EMG lead.",
    }
    saved = save_session_report(
        metadata=demo_meta,
        validation_report=val_report,
        tremor_report=tremor_rep,
        emg_quality_report=emg_q,
        fusion_report=fusion_rep,
        config=cfg,
    )

    print("\n--- Visualization & Report Generator Self-Check (SIMULATED DATA) ---")
    print(f"Plotly Figures Built: {len(figs)}")
    print(f"Interactive HTML:     {html_path}")
    print(f"Markdown Summary:     {saved['markdown_path']}")
    print(f"JSON Summary:         {saved['json_path']}")
    print(f"Fusion Verdict:       {fusion_rep.fusion_classification} (lead={fusion_rep.mean_emg_lead_ms:+.1f} ms)")
