"""Unit tests for src.acquisition.serial_reader using mocked serial streams."""

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import serial

from src.acquisition.serial_reader import SerialAcquisition, list_available_ports
from src.acquisition.validator import validate_dataframe
from src.storage.file_manager import load_session
from src.utils.config_loader import get_active_columns, load_config


class MockSerial:
    """In-memory mock of serial.Serial supporting queued lines and fault injection."""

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
        self.buffer_flushed = False

    def reset_input_buffer(self) -> None:
        self.buffer_flushed = True

    def readline(self) -> bytes:
        if not self.is_open:
            raise serial.SerialException("Port is closed")
        if self._index >= len(self._lines):
            return b""
        item = self._lines[self._index]
        self._index += 1
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self.is_open = False


def _make_200hz_csv_lines(count: int, include_header: bool = False) -> list[bytes]:
    """Generate clean 6-axis 200 Hz (5 ms interval) CSV byte lines."""
    lines: list[bytes] = []
    if include_header:
        lines.append(b"timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps\r\n")
    for idx in range(count):
        ts_ms = idx * 5.0
        lines.append(
            f"{ts_ms:.1f},0.02,-0.01,1.00,1.5,-0.5,0.2\r\n".encode("utf-8")
        )
    return lines


@pytest.fixture
def project_config():
    return load_config()


def test_list_available_ports_returns_sorted_metadata(monkeypatch):
    fake_ports = [
        SimpleNamespace(
            device="COM7",
            description="USB Serial Device",
            hwid="USB VID:PID=303A:1001",
        ),
        SimpleNamespace(
            device="COM3",
            description="Silicon Labs CP210x USB to UART Bridge",
            hwid="USB VID:PID=10C4:EA60",
        ),
    ]
    monkeypatch.setattr(
        "src.acquisition.serial_reader.list_ports.comports",
        lambda: fake_ports,
    )

    ports = list_available_ports()
    assert [p["device"] for p in ports] == ["COM3", "COM7"]
    assert "CP210x" in ports[0]["description"]
    assert SerialAcquisition.list_ports() == ports


def test_config_defaults_and_overrides(project_config):
    reader = SerialAcquisition(config=project_config)
    assert reader.port == project_config["serial"]["port"]
    assert reader.baud_rate == project_config["serial"]["baud_rate"]
    assert reader.timeout_seconds == project_config["serial"]["timeout_seconds"]
    assert reader.expected_columns == get_active_columns(project_config)

    custom = SerialAcquisition(
        config=project_config,
        port="COM9",
        baud_rate=115200,
        timeout_seconds=0.5,
    )
    assert custom.port == "COM9"
    assert custom.baud_rate == 115200
    assert custom.timeout_seconds == 0.5


def test_connect_disconnect_and_open_failure_handling(project_config):
    created: list[MockSerial] = []

    def factory(**kwargs: Any) -> MockSerial:
        mock = MockSerial([], **kwargs)
        created.append(mock)
        return mock

    reader = SerialAcquisition(config=project_config, serial_factory=factory)
    assert reader.is_connected is False

    # Recording before connect should raise RuntimeError
    with pytest.raises(RuntimeError, match="not connected"):
        reader.record(max_samples=5)

    assert reader.connect() is True
    assert reader.is_connected is True
    assert created[0].buffer_flushed is True
    assert created[0].baudrate == 230400

    reader.disconnect()
    assert reader.is_connected is False
    assert created[0].is_open is False

    # Simulated port-not-found / unplugged ESP32 error
    def failing_factory(**kwargs: Any) -> MockSerial:
        raise serial.SerialException("could not open port 'COM3': FileNotFoundError")

    failed_reader = SerialAcquisition(
        config=project_config, serial_factory=failing_factory
    )
    assert failed_reader.connect() is False
    assert failed_reader.is_connected is False


def test_record_valid_200hz_stream_with_header_and_telemetry(project_config):
    stream = _make_200hz_csv_lines(count=20, include_header=True)
    reader = SerialAcquisition(
        config=project_config,
        serial_factory=lambda **kw: MockSerial(stream, **kw),
    )

    with reader:
        assert reader.is_connected is True
        df = reader.record(max_samples=20)

    assert reader.is_connected is False
    assert list(df.columns) == get_active_columns(project_config)
    assert len(df) == 20
    assert reader.stats.valid_packets == 20
    assert reader.stats.skipped_headers == 1
    assert reader.stats.corrupted_packets == 0
    assert reader.stats.estimated_fs_hz == 200.0
    assert reader.stats.stop_reason == "max_samples_reached"

    report = validate_dataframe(df, project_config)
    assert report.is_valid is True
    assert report.estimated_fs_hz == 200.0


def test_record_skips_corrupted_lines_without_crashing(project_config):
    stream: list[bytes | BaseException] = [
        b"# ESP32 IMU stream start\r\n",
        b"timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps\r\n",
        b"0.0,0.01,0.02,1.00,0.5,-0.2,0.1\r\n",
        b"rst:0x1 (POWERON_RESET),boot:0x13\r\n",        # Corrupted boot message
        b"5.0,0.02,ERR,0.99,0.4,-0.1,0.0\r\n",           # Non-numeric value
        b"10.0,0.01,0.00,1.01,0.3,-0.2,0.1\r\n",
        b"15.0,0.02,nan,1.00,0.5,-0.2,0.1\r\n",          # NaN value
        b"20.0,0.01,0.02\r\n",                           # Truncated packet
        b"\xff\xfe,bad,bytes\r\n",                       # Invalid UTF-8 bytes
        b"25.0,0.00,-0.01,0.98,0.6,-0.3,0.2\r\n",
    ]
    reader = SerialAcquisition(
        config=project_config,
        serial_factory=lambda **kw: MockSerial(stream, **kw),
    )

    with reader:
        df = reader.record(max_consecutive_empty=1)

    assert len(df) == 3
    assert list(df["timestamp_ms"]) == [0.0, 10.0, 25.0]
    assert reader.stats.valid_packets == 3
    assert reader.stats.skipped_headers == 2
    assert reader.stats.corrupted_packets == 5
    assert reader.stats.stop_reason == "stream_timeout"


def test_record_handles_midstream_disconnect_gracefully(project_config):
    stream: list[bytes | BaseException] = [
        *_make_200hz_csv_lines(count=5),
        serial.SerialException("ClearCommError failed (device unplugged)"),
    ]
    reader = SerialAcquisition(
        config=project_config,
        serial_factory=lambda **kw: MockSerial(stream, **kw),
    )

    assert reader.connect() is True
    df = reader.record(max_samples=100)

    assert len(df) == 5
    assert reader.is_connected is False
    assert reader.stats.valid_packets == 5
    assert reader.stats.disconnected_mid_stream is True
    assert reader.stats.stop_reason == "serial_disconnected"
    assert reader.stats.estimated_fs_hz == 200.0


def test_record_stops_cleanly_on_stop_flag_and_keyboard_interrupt(project_config):
    # Case 1: Stop requested via callback after 4 samples
    stream_flag = _make_200hz_csv_lines(count=20)
    reader_flag = SerialAcquisition(
        config=project_config,
        serial_factory=lambda **kw: MockSerial(stream_flag, **kw),
    )

    seen_count = 0

    def stop_after_four(_sample: dict[str, float]) -> None:
        nonlocal seen_count
        seen_count += 1
        if seen_count >= 4:
            reader_flag.request_stop()

    with reader_flag:
        df_flag = reader_flag.record(max_samples=20, on_sample=stop_after_four)

    assert len(df_flag) == 4
    assert reader_flag.stats.stop_reason == "stop_requested"

    # Case 2: KeyboardInterrupt raised mid-stream
    stream_kb: list[bytes | BaseException] = [
        *_make_200hz_csv_lines(count=3),
        KeyboardInterrupt(),
    ]
    reader_kb = SerialAcquisition(
        config=project_config,
        serial_factory=lambda **kw: MockSerial(stream_kb, **kw),
    )

    with reader_kb:
        df_kb = reader_kb.record(max_samples=20)

    assert len(df_kb) == 3
    assert reader_kb.stats.stop_reason == "keyboard_interrupt"


def test_save_recording_uses_hardware_source_and_raw_prefix(tmp_path, project_config):
    stream = _make_200hz_csv_lines(count=15, include_header=True)
    reader = SerialAcquisition(
        config=project_config,
        serial_factory=lambda **kw: MockSerial(stream, **kw),
    )

    with reader:
        df = reader.record(max_samples=15)

    saved = reader.save_recording(
        df,
        session_name="esp32_resting_trial",
        notes="Bench check with MPU9250 flat on desk",
        output_dir=tmp_path,
    )

    assert saved["csv_path"].exists()
    assert saved["metadata_path"].exists()
    assert saved["csv_path"].name.startswith("RAW_")
    assert saved["metadata"]["data_source"] == "hardware"
    assert saved["metadata"]["is_simulated"] is False
    assert "valid_packets=15" in saved["metadata"]["notes"]
    assert saved["report"].is_valid is True

    loaded_df, loaded_meta, loaded_report = load_session(
        saved["csv_path"], project_config
    )
    pd.testing.assert_frame_equal(loaded_df, df)
    assert loaded_meta["data_source"] == "hardware"
    assert loaded_meta["is_simulated"] is False
    assert loaded_report.is_valid is True
    assert loaded_report.estimated_fs_hz == 200.0
