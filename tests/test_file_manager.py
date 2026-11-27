"""Unit tests for src.storage.file_manager."""

import numpy as np
import pandas as pd
import pytest

from src.storage.file_manager import list_sessions, load_session, save_session
from src.utils.config_loader import load_config


@pytest.fixture
def project_config():
    return load_config()


@pytest.fixture
def sample_imu_df():
    timestamps = np.arange(0, 100, 5, dtype=float)  # 20 samples at 200 Hz
    return pd.DataFrame({
        "timestamp_ms": timestamps,
        "ax_g": np.linspace(0.0, 0.1, len(timestamps)),
        "ay_g": np.zeros(len(timestamps)),
        "az_g": np.ones(len(timestamps)),
        "gx_dps": np.zeros(len(timestamps)),
        "gy_dps": np.zeros(len(timestamps)),
        "gz_dps": np.zeros(len(timestamps)),
    })


def test_save_and_load_simulated_session(tmp_path, project_config, sample_imu_df):
    result = save_session(
        sample_imu_df,
        project_config,
        session_name="Test 1: 5Hz Sine!",
        data_source="simulated",
        notes="Unit test synthetic recording",
        output_dir=tmp_path,
    )

    assert result["csv_path"].exists()
    assert result["metadata_path"].exists()
    assert result["csv_path"].name.startswith("SIM_")
    assert ":" not in result["csv_path"].name

    loaded_df, metadata, report = load_session(result["csv_path"], project_config)
    pd.testing.assert_frame_equal(loaded_df, sample_imu_df)
    assert metadata["data_source"] == "simulated"
    assert metadata["is_simulated"] is True
    assert metadata["notes"] == "Unit test synthetic recording"
    assert report.is_valid is True
    assert report.estimated_fs_hz == 200.0


def test_save_session_rejects_invalid_data_source(tmp_path, project_config, sample_imu_df):
    with pytest.raises(ValueError, match="data_source must be one of"):
        save_session(
            sample_imu_df,
            project_config,
            session_name="bad_source",
            data_source="patient_unverified",
            output_dir=tmp_path,
        )


def test_save_session_never_overwrites_existing_file(tmp_path, project_config, sample_imu_df):
    first = save_session(
        sample_imu_df,
        project_config,
        session_name="resting_trial",
        data_source="hardware",
        output_dir=tmp_path,
    )
    second = save_session(
        sample_imu_df,
        project_config,
        session_name="resting_trial",
        data_source="hardware",
        output_dir=tmp_path,
    )

    assert first["csv_path"] != second["csv_path"]
    assert first["csv_path"].exists()
    assert second["csv_path"].exists()
    assert first["csv_path"].name.startswith("RAW_")


def test_load_session_without_metadata_sidecar(tmp_path, project_config, sample_imu_df):
    standalone_csv = tmp_path / "external_log.csv"
    sample_imu_df.to_csv(standalone_csv, index=False)

    loaded_df, metadata, report = load_session(standalone_csv, project_config)
    assert len(loaded_df) == len(sample_imu_df)
    assert metadata["data_source"] == "unknown"
    assert report.is_valid is True


def test_list_sessions_returns_csv_files(tmp_path, project_config, sample_imu_df):
    save_session(sample_imu_df, project_config, "trial_a", "simulated", output_dir=tmp_path)
    save_session(sample_imu_df, project_config, "trial_b", "simulated", output_dir=tmp_path)

    files = list_sessions(tmp_path)
    assert len(files) == 2
    assert all(f.suffix == ".csv" for f in files)