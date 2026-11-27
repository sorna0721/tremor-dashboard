"""
Data validation and timing verification module for IMU and EMG streams.

Validates individual serial CSV lines and audits recorded DataFrames for
schema compliance, missing values, timestamp monotonicity, dropped packets,
and actual measured sampling rate.
"""

from dataclasses import dataclass, field
import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config_loader import get_active_columns, load_config

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Structured quality report for a recorded or loaded sensor dataset."""

    is_valid: bool
    num_samples: int
    duration_sec: float
    target_fs_hz: float
    estimated_fs_hz: float
    missing_values_count: int
    non_monotonic_timestamps: int
    dropped_packet_gaps: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def parse_serial_line(raw_line: str, expected_columns: list[str]) -> dict[str, float]:
    """Parse and validate one comma-separated serial packet from the ESP32.

    Args:
        raw_line: Raw text line received over UART/USB Serial.
        expected_columns: Ordered column names from configuration.

    Returns:
        Dictionary mapping each column name to its parsed finite float value.

    Raises:
        ValueError: If the line is empty, has the wrong column count, or
            contains non-numeric / NaN / infinite values.
    """
    cleaned = raw_line.strip()
    if not cleaned:
        raise ValueError("Empty serial line received.")

    parts = [item.strip() for item in cleaned.split(",")]
    if len(parts) != len(expected_columns):
        raise ValueError(
            f"Expected {len(expected_columns)} columns ({expected_columns}), "
            f"but received {len(parts)} values: {cleaned!r}"
        )

    record: dict[str, float] = {}
    for col_name, raw_value in zip(expected_columns, parts):
        try:
            numeric_value = float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric value {raw_value!r} in column '{col_name}'."
            ) from exc

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"Non-finite value ({numeric_value}) in column '{col_name}'."
            )
        record[col_name] = numeric_value

    return record


def validate_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any],
    fs_tolerance_pct: float = 5.0,
    gap_factor: float = 1.5,
) -> ValidationReport:
    """Audit a sensor DataFrame for completeness and sampling-rate integrity.

    Args:
        df: Loaded sensor DataFrame.
        config: Validated project configuration dictionary.
        fs_tolerance_pct: Allowed percent deviation from target sampling rate
            before raising a warning.
        gap_factor: Multiplier above expected sample interval that counts as
            a dropped-packet gap (e.g., 1.5 * 5 ms = 7.5 ms).

    Returns:
        ValidationReport summarizing dataset health.
    """
    expected_cols = get_active_columns(config)
    ts_col = config["schema"]["timestamp_column"]
    target_fs = float(config["hardware"]["target_sampling_rate_hz"])
    expected_dt_ms = 1000.0 / target_fs

    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    num_samples = len(df)
    if num_samples < 2:
        errors.append(
            f"Dataset needs at least 2 samples for timing analysis, got {num_samples}."
        )

    if errors:
        return ValidationReport(
            is_valid=False,
            num_samples=num_samples,
            duration_sec=0.0,
            target_fs_hz=target_fs,
            estimated_fs_hz=0.0,
            missing_values_count=0,
            non_monotonic_timestamps=0,
            dropped_packet_gaps=0,
            warnings=warnings,
            errors=errors,
        )

    subset = df[expected_cols]
    missing_values_count = int(subset.isna().sum().sum())
    if missing_values_count > 0:
        errors.append(f"Found {missing_values_count} missing (NaN) values.")

    # Verify all columns are numeric
    non_numeric_cols = [
        col for col in expected_cols if not pd.api.types.is_numeric_dtype(subset[col])
    ]
    if non_numeric_cols:
        errors.append(f"Non-numeric data types in columns: {non_numeric_cols}")

    if errors:
        return ValidationReport(
            is_valid=False,
            num_samples=num_samples,
            duration_sec=0.0,
            target_fs_hz=target_fs,
            estimated_fs_hz=0.0,
            missing_values_count=missing_values_count,
            non_monotonic_timestamps=0,
            dropped_packet_gaps=0,
            warnings=warnings,
            errors=errors,
        )

    timestamps = subset[ts_col].to_numpy(dtype=float)
    dt_ms = np.diff(timestamps)

    non_monotonic = int(np.sum(dt_ms <= 0))
    if non_monotonic > 0:
        errors.append(
            f"Found {non_monotonic} duplicate or backward timestamps (dt <= 0 ms)."
        )

    positive_dt = dt_ms[dt_ms > 0]
    if len(positive_dt) > 0:
        median_dt_ms = float(np.median(positive_dt))
        estimated_fs = 1000.0 / median_dt_ms
    else:
        estimated_fs = 0.0

    duration_sec = float((timestamps[-1] - timestamps[0]) / 1000.0)
    gap_threshold_ms = expected_dt_ms * gap_factor
    dropped_gaps = int(np.sum(dt_ms > gap_threshold_ms))

    if dropped_gaps > 0:
        warnings.append(
            f"Detected {dropped_gaps} timing gap(s) exceeding {gap_threshold_ms:.2f} ms."
        )

    if estimated_fs > 0:
        drift_pct = abs(estimated_fs - target_fs) / target_fs * 100.0
        if drift_pct > fs_tolerance_pct:
            warnings.append(
                f"Measured sampling rate ({estimated_fs:.2f} Hz) differs from "
                f"target ({target_fs:.2f} Hz) by {drift_pct:.1f}%."
            )

    is_valid = len(errors) == 0
    return ValidationReport(
        is_valid=is_valid,
        num_samples=num_samples,
        duration_sec=round(duration_sec, 4),
        target_fs_hz=target_fs,
        estimated_fs_hz=round(estimated_fs, 2),
        missing_values_count=missing_values_count,
        non_monotonic_timestamps=non_monotonic,
        dropped_packet_gaps=dropped_gaps,
        warnings=warnings,
        errors=errors,
    )


if __name__ == "__main__":
    cfg = load_config()
    active_cols = get_active_columns(cfg)

    # Quick self-check using 5 synthetic rows at 200 Hz (5 ms spacing)
    sample_lines = [
        "0,0.01,-0.02,1.00,0.5,-0.3,0.1",
        "5,0.02,-0.01,0.99,0.6,-0.2,0.2",
        "10,0.01,-0.02,1.01,0.4,-0.1,0.0",
        "15,0.00,-0.03,1.00,0.5,-0.2,0.1",
        "20,0.01,-0.01,0.98,0.7,-0.4,0.2",
    ]
    parsed_rows = [parse_serial_line(line, active_cols) for line in sample_lines]
    test_df = pd.DataFrame(parsed_rows)
    report = validate_dataframe(test_df, cfg)

    print("\n--- Validator Quick Self-Check ---")
    print(f"Valid:           {report.is_valid}")
    print(f"Samples:         {report.num_samples}")
    print(f"Duration:        {report.duration_sec} s")
    print(f"Target Rate:     {report.target_fs_hz} Hz")
    print(f"Estimated Rate:  {report.estimated_fs_hz} Hz")
    print(f"Dropped Gaps:    {report.dropped_packet_gaps}")
    print(f"Warnings:        {report.warnings}")
    print(f"Errors:          {report.errors}")