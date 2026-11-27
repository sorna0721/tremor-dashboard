"""
CSV storage and session metadata manager for the Tremor Monitoring System.

Saves sensor recordings to timestamped CSV files alongside JSON metadata
sidecars, routes hardware vs. simulated data to separate folders, and
reloads sessions with automatic data validation.
"""

from dataclasses import asdict
from datetime import datetime
import json
import logging
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.acquisition.validator import ValidationReport, validate_dataframe
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

VALID_DATA_SOURCES = ("hardware", "simulated")


def _sanitize_name(name: str) -> str:
    """Convert a session label into a safe Windows/Linux filename slug."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "session"


def _resolve_target_dir(
    config: dict[str, Any],
    data_source: str,
    output_dir: Path | str | None = None,
) -> Path:
    """Select the destination directory based on data_source or custom override."""
    if output_dir is not None:
        target = Path(output_dir)
    elif data_source == "hardware":
        target = PROJECT_ROOT / config["paths"]["raw_data_dir"]
    else:
        target = PROJECT_ROOT / config["paths"]["simulated_data_dir"]

    target.mkdir(parents=True, exist_ok=True)
    return target


def _build_unique_csv_path(target_dir: Path, session_name: str, data_source: str) -> Path:
    """Create a timestamped CSV path that never overwrites an existing file."""
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_name(session_name)
    prefix = "SIM_" if data_source == "simulated" else "RAW_"
    base_stem = f"{prefix}{timestamp_str}_{safe_name}"

    csv_path = target_dir / f"{base_stem}.csv"
    counter = 1
    while csv_path.exists():
        csv_path = target_dir / f"{base_stem}_{counter}.csv"
        counter += 1

    return csv_path


def save_session(
    df: pd.DataFrame,
    config: dict[str, Any],
    session_name: str,
    data_source: str = "hardware",
    notes: str = "",
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Save a sensor DataFrame as CSV together with a JSON metadata sidecar.

    Args:
        df: Sensor DataFrame to save.
        config: Validated project configuration dictionary.
        session_name: Descriptive label (e.g., "resting_hand_trial1").
        data_source: Must be "hardware" or "simulated".
        notes: Optional experiment notes (posture, sensor placement, etc.).
        output_dir: Optional directory override (useful for testing).

    Returns:
        Dictionary containing csv_path, metadata_path, metadata, and report.

    Raises:
        ValueError: If data_source is not "hardware" or "simulated".
    """
    if data_source not in VALID_DATA_SOURCES:
        raise ValueError(
            f"data_source must be one of {VALID_DATA_SOURCES}, got {data_source!r}"
        )

    report = validate_dataframe(df, config)
    target_dir = _resolve_target_dir(config, data_source, output_dir=output_dir)
    csv_path = _build_unique_csv_path(target_dir, session_name, data_source)
    metadata_path = csv_path.with_suffix(".meta.json")

    df.to_csv(csv_path, index=False)

    metadata: dict[str, Any] = {
        "session_name": session_name,
        "data_source": data_source,
        "is_simulated": data_source == "simulated",
        "saved_at_iso": datetime.now().isoformat(timespec="seconds"),
        "csv_filename": csv_path.name,
        "columns": list(df.columns),
        "hardware": {
            "imu_model": config["hardware"]["imu_model"],
            "emg_model": config["hardware"]["emg_model"],
            "emg_enabled": config["hardware"]["emg_enabled"],
            "magnetometer_enabled": config["hardware"]["magnetometer_enabled"],
            "target_sampling_rate_hz": config["hardware"]["target_sampling_rate_hz"],
            "sampling_rate_verified": config["hardware"]["sampling_rate_verified"],
        },
        "validation": asdict(report),
        "notes": notes,
    }

    with metadata_path.open("w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, indent=2)

    logger.info("Saved %s session to %s (%d samples)", data_source, csv_path, len(df))
    return {
        "csv_path": csv_path,
        "metadata_path": metadata_path,
        "metadata": metadata,
        "report": report,
    }


def load_session(
    csv_path: Path | str,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], ValidationReport]:
    """Load a saved CSV recording, its metadata sidecar, and run validation.

    Args:
        csv_path: Path to the CSV file.
        config: Optional config dict; loads default config/settings.yaml if omitted.

    Returns:
        Tuple of (DataFrame, metadata dictionary, ValidationReport).

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Session CSV not found at: {path}")

    active_config = config if config is not None else load_config()
    df = pd.read_csv(path)
    report = validate_dataframe(df, active_config)

    metadata_path = path.with_suffix(".meta.json")
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as meta_file:
            metadata = json.load(meta_file)
    else:
        logger.warning("No metadata sidecar found for %s; using fallback metadata.", path)
        metadata = {
            "session_name": path.stem,
            "data_source": "unknown",
            "is_simulated": None,
            "csv_filename": path.name,
            "columns": list(df.columns),
            "notes": "Loaded without .meta.json sidecar.",
        }

    return df, metadata, report


def list_sessions(directory: Path | str) -> list[Path]:
    """Return all CSV session files in a directory, sorted newest first."""
    folder = Path(directory)
    if not folder.exists():
        return []
    return sorted(folder.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)


if __name__ == "__main__":
    import tempfile

    cfg = load_config()
    demo_df = pd.DataFrame({
        "timestamp_ms": [0.0, 5.0, 10.0, 15.0, 20.0],
        "ax_g": [0.01, 0.02, 0.01, 0.00, 0.01],
        "ay_g": [-0.02, -0.01, -0.02, -0.03, -0.01],
        "az_g": [1.00, 0.99, 1.01, 1.00, 0.98],
        "gx_dps": [0.5, 0.6, 0.4, 0.5, 0.7],
        "gy_dps": [-0.3, -0.2, -0.1, -0.2, -0.4],
        "gz_dps": [0.1, 0.2, 0.0, 0.1, 0.2],
    })

    # Use a temporary folder for the quick self-check so data/ stays clean
    with tempfile.TemporaryDirectory() as tmp_dir:
        saved = save_session(
            demo_df,
            cfg,
            session_name="self check trial",
            data_source="simulated",
            notes="Temporary smoke test for Module 3.",
            output_dir=tmp_dir,
        )
        loaded_df, loaded_meta, loaded_report = load_session(saved["csv_path"], cfg)

        print("\n--- Storage Module Self-Check ---")
        print(f"Saved CSV:      {saved['csv_path'].name}")
        print(f"Saved Metadata: {saved['metadata_path'].name}")
        print(f"Data Source:    {loaded_meta['data_source']} (Simulated: {loaded_meta['is_simulated']})")
        print(f"Rows Reloaded:  {len(loaded_df)}")
        print(f"Valid:          {loaded_report.is_valid} ({loaded_report.estimated_fs_hz} Hz)")