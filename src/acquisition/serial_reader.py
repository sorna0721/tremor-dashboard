"""
ESP32 USB/UART serial data acquisition module for the Tremor Monitoring System.

Reads serial configuration and active sensor schema from config/settings.yaml,
discovers available COM ports, streams and validates incoming CSV packets using
validator.parse_serial_line, tracks live telemetry, handles disconnects and
interrupts gracefully, and saves hardware recordings via file_manager.save_session.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import serial
from serial.tools import list_ports

from src.acquisition.validator import parse_serial_line
from src.storage.file_manager import save_session
from src.utils.config_loader import get_active_columns, load_config

logger = logging.getLogger(__name__)


@dataclass
class AcquisitionStats:
    """Live and post-session telemetry for a serial acquisition run."""

    valid_packets: int = 0
    corrupted_packets: int = 0
    skipped_headers: int = 0
    empty_reads: int = 0
    estimated_fs_hz: float = 0.0
    elapsed_sec: float = 0.0
    disconnected_mid_stream: bool = False
    stop_reason: str = ""


def list_available_ports() -> list[dict[str, str]]:
    """Return all serial/COM ports detected by the OS, sorted by device name."""
    ports = sorted(list_ports.comports(), key=lambda info: info.device)
    return [
        {
            "device": port_info.device,
            "description": port_info.description or "",
            "hwid": port_info.hwid or "",
        }
        for port_info in ports
    ]


def _estimate_live_fs(timestamps_ms: list[float]) -> float:
    """Derive actual sampling rate (Hz) from median positive timestamp delta."""
    if len(timestamps_ms) < 2:
        return 0.0

    dt_ms = np.diff(np.asarray(timestamps_ms, dtype=float))
    positive_dt = dt_ms[dt_ms > 0]
    if len(positive_dt) == 0:
        return 0.0

    median_dt_ms = float(np.median(positive_dt))
    return round(1000.0 / median_dt_ms, 2)


class SerialAcquisition:
    """Manages ESP32 USB/UART connection, resilient CSV streaming, and raw saving."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        port: str | None = None,
        baud_rate: int | None = None,
        timeout_seconds: float | None = None,
        serial_factory: Callable[..., Any] | None = None,
    ) -> None:
        """Initialize acquisition settings from config/settings.yaml.

        Args:
            config: Validated configuration dict. Loads default YAML if omitted.
            port: Optional COM port override (defaults to config serial.port).
            baud_rate: Optional baud rate override (defaults to config serial.baud_rate).
            timeout_seconds: Optional read timeout override (defaults to config).
            serial_factory: Callable used to open a serial connection. Defaults to
                ``serial.Serial``; injectable for unit testing with mock streams.
        """
        self.config = config if config is not None else load_config()
        serial_cfg = self.config["serial"]

        self.port: str = port if port is not None else str(serial_cfg["port"])
        self.baud_rate: int = (
            int(baud_rate) if baud_rate is not None else int(serial_cfg["baud_rate"])
        )
        self.timeout_seconds: float = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(serial_cfg["timeout_seconds"])
        )
        self.expected_columns: list[str] = get_active_columns(self.config)
        self.timestamp_column: str = self.config["schema"]["timestamp_column"]

        self._serial_factory = serial_factory if serial_factory is not None else serial.Serial
        self._serial: Any | None = None
        self._stop_event = threading.Event()
        self.stats = AcquisitionStats()

    @staticmethod
    def list_ports() -> list[dict[str, str]]:
        """List available system COM ports."""
        return list_available_ports()

    @property
    def is_connected(self) -> bool:
        """Return True if the serial port handle is currently open."""
        return self._serial is not None and bool(getattr(self._serial, "is_open", False))

    def connect(self) -> bool:
        """Open the configured UART/USB serial port safely.

        Flushes any stale boot bytes sitting in the input buffer upon opening.

        Returns:
            True if connected successfully, False if opening the port failed.
        """
        if self.is_connected:
            logger.info("Serial port %s is already connected.", self.port)
            return True

        try:
            conn = self._serial_factory(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout_seconds,
            )
            if hasattr(conn, "reset_input_buffer"):
                conn.reset_input_buffer()
            self._serial = conn
            logger.info(
                "Connected to %s @ %d baud (timeout=%.2fs).",
                self.port,
                self.baud_rate,
                self.timeout_seconds,
            )
            return True
        except (serial.SerialException, OSError) as exc:
            logger.error("Failed to open serial port %s: %s", self.port, exc)
            self._serial = None
            return False

    def disconnect(self) -> None:
        """Close the serial port safely, tolerating abrupt USB unplugs."""
        if self._serial is None:
            return

        try:
            if getattr(self._serial, "is_open", False):
                self._serial.close()
        except (serial.SerialException, OSError) as exc:
            logger.warning("Error while closing serial port %s: %s", self.port, exc)
        finally:
            self._serial = None
            logger.info("Disconnected from serial port %s.", self.port)

    def __enter__(self) -> SerialAcquisition:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()

    def request_stop(self) -> None:
        """Signal an active ``record()`` loop to terminate cleanly."""
        self._stop_event.set()

    def _is_header_or_comment_line(self, cleaned_line: str) -> bool:
        """Return True if the line is an optional CSV header or comment line."""
        if cleaned_line.startswith("#"):
            return True

        tokens = [part.strip().lower() for part in cleaned_line.split(",")]
        expected_lower = [col.lower() for col in self.expected_columns]
        if tokens == expected_lower:
            return True

        if tokens and tokens[0] == self.timestamp_column.lower():
            return True

        return False

    def record(
        self,
        duration_sec: float | None = None,
        max_samples: int | None = None,
        max_consecutive_empty: int | None = None,
        on_sample: Callable[[dict[str, float]], None] | None = None,
    ) -> pd.DataFrame:
        """Continuously read, parse, and collect CSV packets from the ESP32.

        Stops cleanly when ``duration_sec`` elapses, ``max_samples`` valid
        packets are captured, ``request_stop()`` is called, ``KeyboardInterrupt``
        is received, or the serial port disconnects mid-stream.

        Args:
            duration_sec: Optional target acquisition duration in seconds.
            max_samples: Optional maximum number of valid samples to capture.
            max_consecutive_empty: Optional timeout guard to stop after this
                many consecutive empty ``readline()`` calls.
            on_sample: Optional callback invoked with each parsed packet dict.

        Returns:
            DataFrame containing all valid packets with active schema columns.

        Raises:
            RuntimeError: If called before connecting to the serial port.
            ValueError: If numeric limits are non-positive.
        """
        if not self.is_connected:
            raise RuntimeError(
                "Serial port is not connected. Call connect() before record()."
            )
        if duration_sec is not None and duration_sec <= 0:
            raise ValueError(f"duration_sec must be positive, got {duration_sec}")
        if max_samples is not None and max_samples <= 0:
            raise ValueError(f"max_samples must be positive, got {max_samples}")
        if max_consecutive_empty is not None and max_consecutive_empty <= 0:
            raise ValueError(
                f"max_consecutive_empty must be positive, got {max_consecutive_empty}"
            )

        self._stop_event.clear()
        self.stats = AcquisitionStats()
        records: list[dict[str, float]] = []
        timestamps_ms: list[float] = []
        consecutive_empty = 0
        start_time = time.monotonic()

        try:
            while True:
                if self._stop_event.is_set():
                    self.stats.stop_reason = "stop_requested"
                    break

                if max_samples is not None and len(records) >= max_samples:
                    self.stats.stop_reason = "max_samples_reached"
                    break

                if (
                    duration_sec is not None
                    and (time.monotonic() - start_time) >= duration_sec
                ):
                    self.stats.stop_reason = "duration_reached"
                    break

                try:
                    raw_line = self._serial.readline()
                except (serial.SerialException, OSError) as exc:
                    logger.error("Serial connection lost during acquisition: %s", exc)
                    self.stats.disconnected_mid_stream = True
                    self.stats.stop_reason = "serial_disconnected"
                    self.disconnect()
                    break

                if not raw_line:
                    self.stats.empty_reads += 1
                    consecutive_empty += 1
                    if (
                        max_consecutive_empty is not None
                        and consecutive_empty >= max_consecutive_empty
                    ):
                        logger.warning(
                            "Stopped acquisition after %d consecutive empty reads.",
                            consecutive_empty,
                        )
                        self.stats.stop_reason = "stream_timeout"
                        break
                    continue

                consecutive_empty = 0
                if isinstance(raw_line, (bytes, bytearray)):
                    decoded = raw_line.decode("utf-8", errors="replace")
                else:
                    decoded = str(raw_line)

                cleaned = decoded.strip()
                if not cleaned:
                    continue

                if self._is_header_or_comment_line(cleaned):
                    self.stats.skipped_headers += 1
                    logger.debug("Skipped header/comment line: %r", cleaned)
                    continue

                try:
                    parsed = parse_serial_line(cleaned, self.expected_columns)
                except ValueError as exc:
                    self.stats.corrupted_packets += 1
                    logger.warning("Skipped corrupted serial packet: %s", exc)
                    continue

                records.append(parsed)
                timestamps_ms.append(parsed[self.timestamp_column])
                self.stats.valid_packets += 1
                self.stats.estimated_fs_hz = _estimate_live_fs(timestamps_ms)

                if on_sample is not None:
                    on_sample(parsed)

        except KeyboardInterrupt:
            logger.info("Acquisition interrupted by user (KeyboardInterrupt).")
            self.stats.stop_reason = "keyboard_interrupt"

        self.stats.elapsed_sec = round(time.monotonic() - start_time, 4)
        self.stats.estimated_fs_hz = _estimate_live_fs(timestamps_ms)

        logger.info(
            "Acquisition finished (%s): %d valid, %d corrupted, %d headers, "
            "live_fs=%.2f Hz, elapsed=%.2fs",
            self.stats.stop_reason,
            self.stats.valid_packets,
            self.stats.corrupted_packets,
            self.stats.skipped_headers,
            self.stats.estimated_fs_hz,
            self.stats.elapsed_sec,
        )

        return pd.DataFrame(records, columns=self.expected_columns)

    def save_recording(
        self,
        df: pd.DataFrame,
        session_name: str,
        notes: str = "",
        output_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Save captured hardware data via file_manager.save_session.

        Always saves with ``data_source="hardware"`` (``RAW_`` prefix and
        ``data/raw/`` directory by default).

        Args:
            df: Captured sensor DataFrame returned by ``record()``.
            session_name: Descriptive label (e.g., "resting_hand_trial1").
            notes: Optional user notes about posture, placement, or setup.
            output_dir: Optional directory override (useful for testing).

        Returns:
            Dictionary returned by ``save_session`` containing csv_path,
            metadata_path, metadata, and report.
        """
        telemetry_summary = (
            f"port={self.port}, baud={self.baud_rate}, "
            f"valid_packets={self.stats.valid_packets}, "
            f"corrupted_packets={self.stats.corrupted_packets}, "
            f"live_fs_hz={self.stats.estimated_fs_hz}"
        )
        combined_notes = (
            f"{notes} | {telemetry_summary}" if notes.strip() else telemetry_summary
        )

        return save_session(
            df=df,
            config=self.config,
            session_name=session_name,
            data_source="hardware",
            notes=combined_notes,
            output_dir=output_dir,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ESP32 USB/UART serial acquisition utility."
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List available COM ports and exit.",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Override serial port from config/settings.yaml (e.g., COM3).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Recording duration in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional maximum valid sample count.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="esp32_recording",
        help="Session name slug for saving (default: esp32_recording).",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional experiment notes.",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    cfg = load_config()

    if args.list_ports:
        detected = list_available_ports()
        print("\n--- Available Serial Ports ---")
        if not detected:
            print("No COM ports detected.")
        else:
            for item in detected:
                print(f"  {item['device']}: {item['description']} ({item['hwid']})")
        raise SystemExit(0)

    reader = SerialAcquisition(config=cfg, port=args.port)
    if not reader.connect():
        available = [p["device"] for p in list_available_ports()]
        print(
            f"\nCould not open {reader.port} @ {reader.baud_rate} baud. "
            f"Available ports: {available or 'none detected'}."
        )
        raise SystemExit(1)

    try:
        captured_df = reader.record(duration_sec=args.duration, max_samples=args.samples)
    finally:
        reader.disconnect()

    if len(captured_df) == 0:
        print("\nNo valid packets were captured; skipping file save.")
        raise SystemExit(1)

    saved = reader.save_recording(
        captured_df,
        session_name=args.name,
        notes=args.notes,
    )
    print("\n--- ESP32 Serial Acquisition Summary ---")
    print(f"Saved CSV:         {saved['csv_path']}")
    print(f"Valid Packets:     {reader.stats.valid_packets}")
    print(f"Corrupted Packets: {reader.stats.corrupted_packets}")
    print(f"Live Rate:         {reader.stats.estimated_fs_hz} Hz")
    print(f"Validation Valid:  {saved['report'].is_valid}")
