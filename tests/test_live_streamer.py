"""Unit tests for src.acquisition.live_streamer and 0_Live_Monitoring.py."""

import importlib.util
import sys
import time
from typing import Any

import numpy as np
import pytest
import serial

from src.acquisition.live_streamer import LiveSerialStreamer
from src.acquisition.validator import validate_dataframe
from src.storage.file_manager import load_session
from src.utils.config_loader import PROJECT_ROOT, get_active_columns, load_config


class MockLiveSerial:
    """Thread-safe mock of serial.Serial for LiveSerialStreamer unit tests."""

    def __init__(
        self,
        lines: list[bytes | BaseException],
        port: str = "COM3",
        baudrate: int = 230400,
        timeout: float = 1.0,
    ) -> None:
        self._lines = list(lines)
        self._index = 0
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True

    def reset_input_buffer(self) -> None:
        pass

    def readline(self) -> bytes:
        if not self.is_open:
            raise serial.SerialException("Port closed")
        if self._index >= len(self._lines):
            return b""
        item = self._lines[self._index]
        self._index += 1
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self.is_open = False


def _make_200hz_lines(count: int, *, include_header: bool = False) -> list[bytes]:
    lines: list[bytes] = []
    if include_header:
        lines.append(b"timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps\r\n")
    for idx in range(count):
        ts_ms = idx * 5.0
        lines.append(f"{ts_ms:.1f},0.05,-0.02,1.00,2.1,-1.4,0.3\r\n".encode("utf-8"))
    return lines


def _wait_until(predicate, timeout_sec: float = 2.0, poll_sec: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_sec)
    return bool(predicate())


@pytest.fixture
def project_config():
    return load_config()


def test_hardware_background_streaming_and_ring_buffer_bounds(project_config):
    stream: list[bytes | BaseException] = [
        b"# ESP32 Live Stream\r\n",
        b"timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps\r\n",
        *_make_200hz_lines(40),
        b"bad,corrupted,line\r\n",
        b"200.0,0.01,nan,1.0,0.0,0.0,0.0\r\n",
        *[
            f"{(40 + i) * 5.0:.1f},0.04,-0.01,0.99,1.8,-1.1,0.2\r\n".encode("utf-8")
            for i in range(40)
        ],
    ]

    # ring_buffer_sec=0.25 @ 200 Hz -> ring_maxlen == 50 samples
    streamer = LiveSerialStreamer(
        config=project_config,
        mode="hardware",
        ring_buffer_sec=0.25,
        serial_factory=lambda **kw: MockLiveSerial(stream, **kw),
    )

    try:
        assert streamer.ring_maxlen == 50
        assert streamer.start() is True
        assert _wait_until(lambda: streamer.get_status().valid_packets >= 80)

        status = streamer.get_status()
        assert status.is_running is True
        assert status.is_connected is True
        assert status.mode == "hardware"
        assert status.valid_packets == 80
        assert status.corrupted_packets == 2
        assert status.skipped_headers == 2
        assert status.buffer_samples == 50  # Bounded strictly by deque maxlen
        assert status.estimated_fs_hz == pytest.approx(200.0, abs=1.0)
        assert status.latest_sample is not None
        assert status.last_error is None

        win_df = streamer.get_window_dataframe(window_sec=0.20)
        assert list(win_df.columns) == get_active_columns(project_config)
        assert 35 <= len(win_df) <= 50
        report = validate_dataframe(win_df, project_config)
        assert report.is_valid is True
    finally:
        streamer.stop()

    assert streamer.get_status().is_running is False
    assert streamer.get_status().is_connected is False


def test_simulated_live_streaming_produces_real_time_imu_and_emg(project_config):
    streamer = LiveSerialStreamer(
        config=project_config,
        mode="simulated",
        ring_buffer_sec=5.0,
        sim_tremor_freq_hz=5.0,
        sim_include_emg=True,
        sim_speed_factor=2.0,
        sim_seed=42,
    )

    try:
        assert streamer.start() is True
        assert _wait_until(lambda: streamer.get_status().valid_packets >= 40)

        status = streamer.get_status()
        assert status.is_running is True
        assert status.mode == "simulated"
        assert status.has_emg is True
        assert status.estimated_fs_hz == pytest.approx(200.0, abs=5.0)
        assert status.last_error is None

        win_df = streamer.get_window_dataframe(window_sec=2.0)
        assert "emg_v" in win_df.columns
        assert len(win_df) >= 40
        assert np.all(win_df["emg_v"].to_numpy() >= 0.0)
        assert np.all(win_df["emg_v"].to_numpy() <= 3.3)
    finally:
        streamer.stop()

    assert streamer.get_status().is_running is False


def test_recording_and_saving_routes_raw_and_sim_prefixes(tmp_path, project_config):
    # 1) Hardware mode -> RAW_ prefix and is_simulated=False
    hw_stream = _make_200hz_lines(25, include_header=True)
    hw_streamer = LiveSerialStreamer(
        config=project_config,
        mode="hardware",
        serial_factory=lambda **kw: MockLiveSerial(hw_stream, **kw),
    )
    try:
        hw_streamer.start_recording()
        assert hw_streamer.start() is True
        assert _wait_until(lambda: hw_streamer.get_status().recorded_samples >= 25)
        rec_df = hw_streamer.stop_recording()
        assert len(rec_df) == 25

        saved_hw = hw_streamer.save_recorded_session(
            session_name="esp32_live_bench",
            notes="MPU9250 hand rest",
            output_dir=tmp_path,
        )
        assert saved_hw["csv_path"].name.startswith("RAW_")
        assert saved_hw["metadata"]["data_source"] == "hardware"
        assert saved_hw["metadata"]["is_simulated"] is False
        assert saved_hw["report"].is_valid is True

        loaded_hw, meta_hw, rep_hw = load_session(saved_hw["csv_path"], project_config)
        assert len(loaded_hw) == 25
        assert meta_hw["is_simulated"] is False
        assert rep_hw.is_valid is True
    finally:
        hw_streamer.stop()

    # 2) Simulated mode -> SIM_ prefix and is_simulated=True
    sim_streamer = LiveSerialStreamer(
        config=project_config,
        mode="simulated",
        sim_include_emg=True,
        sim_speed_factor=3.0,
        sim_seed=7,
    )
    try:
        assert sim_streamer.start() is True
        sim_streamer.start_recording()
        assert _wait_until(lambda: sim_streamer.get_status().recorded_samples >= 30)
        rec_sim = sim_streamer.stop_recording()
        assert len(rec_sim) >= 30

        saved_sim = sim_streamer.save_recorded_session(
            session_name="sim_live_demo",
            notes="Testing simulated capture",
            output_dir=tmp_path,
        )
        assert saved_sim["csv_path"].name.startswith("SIM_")
        assert saved_sim["metadata"]["data_source"] == "simulated"
        assert saved_sim["metadata"]["is_simulated"] is True
        assert "SIMULATED" in saved_sim["metadata"]["notes"]
        assert saved_sim["metadata"]["hardware"]["emg_enabled"] is True
        assert saved_sim["report"].is_valid is True
    finally:
        sim_streamer.stop()

    # Saving without recorded samples raises ValueError
    empty_streamer = LiveSerialStreamer(config=project_config, mode="simulated")
    with pytest.raises(ValueError, match="fewer than 2 samples"):
        empty_streamer.save_recorded_session("empty_session", output_dir=tmp_path)


def test_midstream_serial_exception_and_open_failure_handled_cleanly(project_config):
    # 1) Port open failure returns False and populates last_error
    def failing_factory(**_kw: Any):
        raise serial.SerialException("COM3 not found")

    bad_streamer = LiveSerialStreamer(
        config=project_config,
        mode="hardware",
        serial_factory=failing_factory,
    )
    assert bad_streamer.start() is False
    assert bad_streamer.get_status().is_running is False
    assert bad_streamer.get_status().last_error is not None

    # 2) Mid-stream unplug raises SerialException after 10 valid packets
    disconnect_stream: list[bytes | BaseException] = [
        *_make_200hz_lines(10),
        serial.SerialException("USB device unplugged mid-stream"),
    ]
    streamer = LiveSerialStreamer(
        config=project_config,
        mode="hardware",
        serial_factory=lambda **kw: MockLiveSerial(disconnect_stream, **kw),
    )
    try:
        assert streamer.start() is True
        assert _wait_until(lambda: not streamer.get_status().is_running)

        status = streamer.get_status()
        assert status.is_running is False
        assert status.is_connected is False
        assert status.valid_packets == 10
        assert status.last_error is not None
        assert "Serial connection lost" in status.last_error
        assert len(streamer.get_window_dataframe(window_sec=5.0)) == 10
    finally:
        streamer.stop()


def test_live_monitoring_page_imports_cleanly():
    page_path = PROJECT_ROOT / "dashboard" / "pages" / "0_Live_Monitoring.py"
    assert page_path.exists()

    mod_name = "live_monitoring_page_test"
    spec = importlib.util.spec_from_file_location(mod_name, page_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)

    assert hasattr(module, "main") and callable(module.main)
