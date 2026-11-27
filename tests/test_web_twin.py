"""Unit and integration tests for web_twin/server.py (FastAPI + WebSocket)."""

import math
import time

from fastapi.testclient import TestClient
import pytest

from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.storage.file_manager import save_session
from src.utils.config_loader import load_config
from src.utils.simulator import generate_synthetic_data
from web_twin.server import LeakyOrientationIntegrator, create_app

REQUIRED_TELEMETRY_KEYS = {
    "timestamp_ms",
    "ax_g",
    "ay_g",
    "az_g",
    "gx_dps",
    "gy_dps",
    "gz_dps",
    "emg_v",
    "pitch_rad",
    "roll_rad",
    "yaw_rad",
    "finger_curl",
    "dominant_freq_hz",
    "accel_rms_g",
    "gyro_rms_dps",
    "intensity_tier",
    "data_source",
    "is_simulated",
}


@pytest.fixture
def project_config():
    return load_config()


@pytest.fixture
def client(project_config):
    app = create_app(config=project_config)
    with TestClient(app) as test_client:
        yield test_client


def test_root_serves_frontend_assets_and_api_status(client, project_config):
    resp_html = client.get("/")
    assert resp_html.status_code == 200
    assert "3D Hand Tremor Digital Twin" in resp_html.text
    assert "/static/hand_twin.js" in resp_html.text

    resp_js = client.get("/static/hand_twin.js")
    assert resp_js.status_code == 200
    assert "OrbitControls" in resp_js.text

    resp_status = client.get("/api/status")
    assert resp_status.status_code == 200
    data = resp_status.json()
    assert data["mode"] == "manual"
    assert data["data_source"] == "manual"
    assert data["is_simulated"] is True
    assert data["disclaimer"] == ENGINEERING_DISCLAIMER
    assert data["config_defaults"]["baud_rate"] == project_config["serial"]["baud_rate"]
    assert (
        data["config_defaults"]["target_sampling_rate_hz"]
        == project_config["hardware"]["target_sampling_rate_hz"]
    )
    assert isinstance(data["available_ports"], list)
    assert isinstance(data["saved_recordings"], list)


def test_manual_intervention_mode_and_websocket_telemetry(client):
    payload = {
        "mode": "manual",
        "manual_params": {
            "tremor_freq_hz": 6.0,
            "accel_amp_g": 0.22,
            "pattern": "pill_rolling",
            "emg_burst_v": 0.85,
            "emg_lead_ms": 30.0,
            "noise_std": 0.01,
        },
    }
    resp = client.post("/api/mode", json=payload)
    assert resp.status_code == 200
    status = resp.json()
    assert status["mode"] == "manual"
    assert status["manual_params"]["tremor_freq_hz"] == 6.0
    assert status["manual_params"]["pattern"] == "pill_rolling"

    with client.websocket_connect("/ws/telemetry") as ws:
        frames = [ws.receive_json() for _ in range(5)]

    assert len(frames) == 5
    for frame in frames:
        assert REQUIRED_TELEMETRY_KEYS.issubset(frame.keys())
        assert frame["data_source"] == "manual"
        assert frame["is_simulated"] is True
        assert 0.0 <= frame["emg_v"] <= 3.3
        assert 0.0 <= frame["finger_curl"] <= 1.0
        for num_key in (
            "timestamp_ms",
            "ax_g",
            "ay_g",
            "az_g",
            "gx_dps",
            "gy_dps",
            "gz_dps",
            "pitch_rad",
            "roll_rad",
            "yaw_rad",
        ):
            assert math.isfinite(frame[num_key])


def test_csv_replay_mode_preserves_simulated_and_hardware_provenance(
    client, tmp_path, project_config
):
    df_sim = generate_synthetic_data(
        config=project_config,
        duration_sec=3.0,
        tremor_freq_hz=5.0,
        include_emg=True,
        seed=42,
    )
    sim_saved = save_session(
        df_sim,
        project_config,
        session_name="twin_replay_sim",
        data_source="simulated",
        output_dir=tmp_path,
    )

    resp_sim = client.post(
        "/api/mode",
        json={
            "mode": "csv_replay",
            "csv_path": str(sim_saved["csv_path"]),
            "playing": True,
            "loop": True,
        },
    )
    assert resp_sim.status_code == 200
    assert resp_sim.json()["mode"] == "csv_replay"
    assert resp_sim.json()["is_simulated"] is True

    with client.websocket_connect("/ws/telemetry") as ws:
        sim_frame = ws.receive_json()
    assert REQUIRED_TELEMETRY_KEYS.issubset(sim_frame.keys())
    assert sim_frame["data_source"] == "simulated"
    assert sim_frame["is_simulated"] is True

    # Also verify hardware RAW_ CSV sets is_simulated=False
    df_raw = generate_synthetic_data(
        config=project_config,
        duration_sec=3.0,
        tremor_freq_hz=5.0,
        include_emg=False,
        seed=7,
    )
    raw_saved = save_session(
        df_raw,
        project_config,
        session_name="twin_replay_hw",
        data_source="hardware",
        output_dir=tmp_path,
    )
    resp_raw = client.post(
        "/api/mode",
        json={"mode": "csv_replay", "csv_path": str(raw_saved["csv_path"])},
    )
    assert resp_raw.status_code == 200
    assert resp_raw.json()["is_simulated"] is False

    with client.websocket_connect("/ws/telemetry") as ws:
        raw_frame = ws.receive_json()
    assert raw_frame["data_source"] == "hardware"
    assert raw_frame["is_simulated"] is False

    # Missing CSV returns HTTP 400
    bad_resp = client.post(
        "/api/mode",
        json={"mode": "csv_replay", "csv_path": str(tmp_path / "does_not_exist.csv")},
    )
    assert bad_resp.status_code == 400


def test_simulated_stream_mode_and_recording_save_workflow(client, tmp_path):
    # Switch to live simulated 200 Hz stream
    resp = client.post(
        "/api/mode",
        json={
            "mode": "simulated_stream",
            "sim_tremor_freq_hz": 5.0,
            "sim_accel_amp_g": 0.18,
            "sim_include_emg": True,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["mode"] == "simulated_stream"
    assert resp.json()["is_simulated"] is True

    # Start recording, allow background thread to emit samples, stop & save
    rec_start = client.post("/api/recording/start")
    assert rec_start.status_code == 200
    assert rec_start.json()["is_recording"] is True

    time.sleep(0.20)
    with client.websocket_connect("/ws/telemetry") as ws:
        live_frame = ws.receive_json()
    assert REQUIRED_TELEMETRY_KEYS.issubset(live_frame.keys())
    assert live_frame["data_source"] == "simulated"
    assert live_frame["is_simulated"] is True

    rec_stop = client.post("/api/recording/stop")
    assert rec_stop.status_code == 200
    assert rec_stop.json()["recorded_samples"] >= 5

    rec_save = client.post(
        "/api/recording/save",
        json={
            "session_name": "twin_sim_test",
            "notes": "TestClient capture",
            "output_dir": str(tmp_path),
        },
    )
    assert rec_save.status_code == 200
    saved_data = rec_save.json()
    assert saved_data["filename"].startswith("SIM_")
    assert saved_data["data_source"] == "simulated"
    assert saved_data["is_simulated"] is True
    assert saved_data["is_valid"] is True

    # Switch back to manual mode cleanly
    back = client.post("/api/mode", json={"mode": "manual"})
    assert back.status_code == 200
    assert back.json()["mode"] == "manual"


def test_leaky_orientation_integrator_rejects_dc_gyro_bias_drift():
    integrator = LeakyOrientationIntegrator(tau_sec=0.18, max_rad=0.85)
    # Apply a constant 2.0 deg/s MEMS bias for 10 s (500 steps @ 50 Hz):
    # Pure integration would drift to 20 deg (~0.35 rad) and grow unbounded;
    # leaky integrator settles at tiny steady-state offset (~0.006 rad) without drifting!
    for _ in range(500):
        pitch, roll, yaw = integrator.step(gx_dps=2.0, gy_dps=2.0, gz_dps=2.0, dt_sec=0.02)

    assert abs(pitch) < 0.02
    assert abs(roll) < 0.02
    assert abs(yaw) < 0.02
