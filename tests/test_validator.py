"""Unit tests for src.acquisition.validator."""

import numpy as np
import pandas as pd
import pytest

from src.acquisition.validator import parse_serial_line, validate_dataframe
from src.utils.config_loader import get_active_columns, load_config


@pytest.fixture
def project_config():
    return load_config()


def test_parse_serial_line_valid(project_config):
    cols = get_active_columns(project_config)
    line = "100,0.05,-0.02,0.98,1.2,-0.8,0.3"
    record = parse_serial_line(line, cols)

    assert len(record) == 7
    assert record["timestamp_ms"] == 100.0
    assert record["az_g"] == 0.98
    assert record["gz_dps"] == 0.3


def test_parse_serial_line_rejects_wrong_column_count(project_config):
    cols = get_active_columns(project_config)
    with pytest.raises(ValueError, match="Expected 7 columns"):
        parse_serial_line("100,0.05,-0.02,0.98", cols)


def test_parse_serial_line_rejects_corrupted_text_and_nan(project_config):
    cols = get_active_columns(project_config)
    with pytest.raises(ValueError, match="Non-numeric"):
        parse_serial_line("100,0.05,ERR,0.98,1.2,-0.8,0.3", cols)

    with pytest.raises(ValueError, match="Non-finite"):
        parse_serial_line("100,0.05,nan,0.98,1.2,-0.8,0.3", cols)


def test_validate_dataframe_clean_200hz(project_config):
    # 100 samples spaced exactly 5 ms apart = 200 Hz
    timestamps = np.arange(0, 500, 5, dtype=float)
    df = pd.DataFrame({
        "timestamp_ms": timestamps,
        "ax_g": np.zeros_like(timestamps),
        "ay_g": np.zeros_like(timestamps),
        "az_g": np.ones_like(timestamps),
        "gx_dps": np.zeros_like(timestamps),
        "gy_dps": np.zeros_like(timestamps),
        "gz_dps": np.zeros_like(timestamps),
    })

    report = validate_dataframe(df, project_config)
    assert report.is_valid is True
    assert report.estimated_fs_hz == 200.0
    assert report.dropped_packet_gaps == 0
    assert report.warnings == []
    assert report.errors == []


def test_validate_dataframe_detects_dropped_packets_and_rate_drift(project_config):
    # Spaced 10 ms apart (100 Hz instead of 200 Hz) + one 35 ms gap
    timestamps = np.array([0, 10, 20, 30, 65, 75, 85], dtype=float)
    df = pd.DataFrame({
        "timestamp_ms": timestamps,
        "ax_g": np.zeros(len(timestamps)),
        "ay_g": np.zeros(len(timestamps)),
        "az_g": np.ones(len(timestamps)),
        "gx_dps": np.zeros(len(timestamps)),
        "gy_dps": np.zeros(len(timestamps)),
        "gz_dps": np.zeros(len(timestamps)),
    })

    report = validate_dataframe(df, project_config)
    assert report.is_valid is True  # Structurally valid, but triggers timing warnings
    assert report.estimated_fs_hz == 100.0
    assert report.dropped_packet_gaps == 6
    assert len(report.warnings) == 2


def test_validate_dataframe_flags_nan_and_backward_timestamp(project_config):
    df = pd.DataFrame({
        "timestamp_ms": [0.0, 5.0, 5.0, 10.0],  # Duplicate timestamp at index 2
        "ax_g": [0.0, np.nan, 0.0, 0.0],        # Missing value
        "ay_g": [0.0, 0.0, 0.0, 0.0],
        "az_g": [1.0, 1.0, 1.0, 1.0],
        "gx_dps": [0.0, 0.0, 0.0, 0.0],
        "gy_dps": [0.0, 0.0, 0.0, 0.0],
        "gz_dps": [0.0, 0.0, 0.0, 0.0],
    })

    report = validate_dataframe(df, project_config)
    assert report.is_valid is False
    assert report.missing_values_count == 1
    assert len(report.errors) >= 1