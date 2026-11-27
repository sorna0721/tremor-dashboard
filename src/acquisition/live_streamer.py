"""
Background-thread ring-buffer serial streamer for live ESP32 monitoring.

Implements a thread-safe Producer-Consumer architecture:
- Producer: A background daemon ``threading.Thread`` continuously drains
  200 Hz packets from either a physical ESP32 COM port (``mode="hardware"``)
  or a real-time synthetic generator (``mode="simulated"``) into a bounded
  ``collections.deque`` ring buffer and an optional recording buffer guarded
  by a ``threading.Lock``.
- Consumer: The Streamlit Live Monitoring UI snapshots the latest window at
  ~4-10 Hz without ever blocking UART reads or causing Windows serial FIFO
  overflows.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import serial

from src.acquisition.serial_reader import SerialAcquisition, _estimate_live_fs
from src.acquisition.validator import parse_serial_line
from src.storage.file_manager import save_session
from src.utils.config_loader import get_active_columns, load_config

logger = logging.getLogger(__name__)

VALID_STREAM_MODES = ("hardware", "simulated")


@dataclass
class LiveStreamStatus:
    """Thread-safe snapshot of live streaming telemetry and connection state."""

    mode: str
    is_running: bool
    is_connected: bool
    is_recording: bool
    port: str
    baud_rate: int
    valid_packets: int
    corrupted_packets: int
    skipped_headers: int
    recorded_samples: int
    buffer_samples: int
    estimated_fs_hz: float
    latest_sample: dict[str, float] | None
    last_error: str | None
    has_emg: bool


class LiveSerialStreamer:
    """Thread-safe background streamer with bounded ring buffer & recording capture."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        mode: str = "hardware",
        port: str | None = None,
        baud_rate: int | None = None,
        timeout_seconds: float | None = None,
        ring_buffer_sec: float = 20.0,
        serial_factory: Callable[..., Any] | None = None,
        sim_tremor_freq_hz: float = 5.0,
        sim_accel_amp_g: float = 0.16,
        sim_gyro_amp_dps: float = 26.0,
        sim_include_emg: bool = True,
        sim_emg_lead_ms: float = 30.0,
        sim_speed_factor: float = 1.0,
        sim_seed: int | None = 42,
    ) -> None:
        """Initialize the live streamer without opening any port yet.

        Args:
            config: Validated configuration dict. Loads config/settings.yaml if omitted.
            mode: ``"hardware"`` (physical/mocked COM port) or ``"simulated"``
                (real-time synthetic 200 Hz stream for hardware-free testing).
            port: Optional COM port override (defaults to config serial.port).
            baud_rate: Optional baud rate override (defaults to config serial.baud_rate).
            timeout_seconds: Optional serial read timeout override.
            ring_buffer_sec: Rolling ring-buffer duration in seconds.
            serial_factory: Injectable serial constructor for unit tests.
            sim_tremor_freq_hz: Synthetic tremor frequency in Hz (simulated mode).
            sim_accel_amp_g: Synthetic primary accel tremor amplitude in g.
            sim_gyro_amp_dps: Synthetic primary gyro tremor amplitude in deg/s.
            sim_include_emg: Include simulated MyoWare EMG envelope (0-3.3 V).
            sim_emg_lead_ms: Simulated EMG electromechanical lead ahead of IMU (ms).
            sim_speed_factor: Wall-clock pacing multiplier for simulated mode.
            sim_seed: Random seed for reproducible simulated noise.
        """
        if mode not in VALID_STREAM_MODES:
            raise ValueError(
                f"mode must be one of {VALID_STREAM_MODES}, got {mode!r}"
            )
        if ring_buffer_sec <= 0:
            raise ValueError(f"ring_buffer_sec must be > 0, got {ring_buffer_sec}")
        if sim_speed_factor <= 0:
            raise ValueError(f"sim_speed_factor must be > 0, got {sim_speed_factor}")

        base_config = config if config is not None else load_config()
        self._config = copy.deepcopy(base_config)
        self.mode = mode

        self.target_fs_hz = float(self._config["hardware"]["target_sampling_rate_hz"])
        self.port = port if port is not None else str(self._config["serial"]["port"])
        self.baud_rate = (
            int(baud_rate)
            if baud_rate is not None
            else int(self._config["serial"]["baud_rate"])
        )
        self.timeout_seconds = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._config["serial"]["timeout_seconds"])
        )

        if self.mode == "simulated":
            self._has_emg = bool(sim_include_emg)
            self._config["hardware"]["emg_enabled"] = self._has_emg
        else:
            self._has_emg = bool(self._config["hardware"].get("emg_enabled", False))

        self.expected_columns: list[str] = get_active_columns(self._config)
        self.timestamp_column: str = self._config["schema"]["timestamp_column"]
        self.ring_maxlen: int = max(2, int(round(ring_buffer_sec * self.target_fs_hz)))

        # Simulated generator parameters
        self._sim_tremor_freq_hz = float(sim_tremor_freq_hz)
        self._sim_accel_amp_g = float(sim_accel_amp_g)
        self._sim_gyro_amp_dps = float(sim_gyro_amp_dps)
        self._sim_emg_lead_ms = float(sim_emg_lead_ms)
        self._sim_speed_factor = float(sim_speed_factor)
        self._sim_seed = sim_seed

        self._serial_factory = serial_factory
        self._serial_acq: SerialAcquisition | None = None

        # Concurrency primitives & buffers
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ring_buffer: deque[dict[str, float]] = deque(maxlen=self.ring_maxlen)
        self._recording_buffer: list[dict[str, float]] = []

        # Live telemetry state (guarded by self._lock)
        self._is_running = False
        self._is_connected = False
        self._is_recording = False
        self._valid_packets = 0
        self._corrupted_packets = 0
        self._skipped_headers = 0
        self._estimated_fs_hz = 0.0
        self._latest_sample: dict[str, float] | None = None
        self._last_error: str | None = None

    def start(self) -> bool:
        """Connect (in hardware mode) and start the background producer thread.

        Returns:
            True if the background stream started successfully, False if
            opening the hardware serial port failed (details stored in ``last_error``).
        """
        with self._lock:
            if self._is_running:
                return True
            self._last_error = None

        if self.mode == "hardware":
            acq = SerialAcquisition(
                config=self._config,
                port=self.port,
                baud_rate=self.baud_rate,
                timeout_seconds=self.timeout_seconds,
                serial_factory=self._serial_factory,
            )
            if not acq.connect():
                with self._lock:
                    self._is_connected = False
                    self._is_running = False
                    self._last_error = (
                        f"Could not open serial port {self.port} @ {self.baud_rate} baud."
                    )
                return False
            self._serial_acq = acq

        self._stop_event.clear()
        with self._lock:
            self._is_running = True
            self._is_connected = True
            self._valid_packets = 0
            self._corrupted_packets = 0
            self._skipped_headers = 0
            self._estimated_fs_hz = 0.0
            self._latest_sample = None

        target_fn = (
            self._run_hardware_loop
            if self.mode == "hardware"
            else self._run_simulated_loop
        )
        self._thread = threading.Thread(
            target=target_fn,
            name=f"LiveSerialStreamer-{self.mode}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Started LiveSerialStreamer in %s mode.", self.mode)
        return True

    def stop(self, timeout_sec: float = 2.0) -> None:
        """Stop the background thread and safely disconnect the serial port."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout_sec)
        self._thread = None

        if self._serial_acq is not None:
            self._serial_acq.disconnect()
            self._serial_acq = None

        with self._lock:
            self._is_running = False
            self._is_connected = False
            self._is_recording = False

        logger.info("Stopped LiveSerialStreamer (%s mode).", self.mode)

    def clear_buffer(self) -> None:
        """Clear the rolling display ring buffer."""
        with self._lock:
            self._ring_buffer.clear()

    def start_recording(self) -> None:
        """Begin capturing incoming packets into the session recording buffer."""
        with self._lock:
            self._recording_buffer = []
            self._is_recording = True
        logger.info("Live recording started (%s mode).", self.mode)

    def stop_recording(self) -> pd.DataFrame:
        """Stop recording and return a snapshot DataFrame of captured samples."""
        with self._lock:
            self._is_recording = False
            captured = list(self._recording_buffer)
        logger.info("Live recording stopped (%d samples captured).", len(captured))
        return pd.DataFrame(captured, columns=self.expected_columns)

    def get_recorded_dataframe(self) -> pd.DataFrame:
        """Return a thread-safe copy of the recorded buffer as a DataFrame."""
        with self._lock:
            captured = list(self._recording_buffer)
        return pd.DataFrame(captured, columns=self.expected_columns)

    def get_window_dataframe(self, window_sec: float = 5.0) -> pd.DataFrame:
        """Return the latest ``window_sec`` seconds of samples from the ring buffer."""
        if window_sec <= 0:
            raise ValueError(f"window_sec must be > 0, got {window_sec}")

        with self._lock:
            snapshot = list(self._ring_buffer)

        if not snapshot:
            return pd.DataFrame(columns=self.expected_columns)

        ts_col = self.timestamp_column
        latest_ts = snapshot[-1][ts_col]
        cutoff_ts = latest_ts - (float(window_sec) * 1000.0)
        window_rows = [row for row in snapshot if row[ts_col] >= cutoff_ts]
        return pd.DataFrame(window_rows, columns=self.expected_columns)

    def get_status(self) -> LiveStreamStatus:
        """Return a thread-safe snapshot of current telemetry and stream state."""
        with self._lock:
            return LiveStreamStatus(
                mode=self.mode,
                is_running=self._is_running,
                is_connected=self._is_connected,
                is_recording=self._is_recording,
                port=self.port if self.mode == "hardware" else "SIMULATED",
                baud_rate=self.baud_rate if self.mode == "hardware" else 0,
                valid_packets=self._valid_packets,
                corrupted_packets=self._corrupted_packets,
                skipped_headers=self._skipped_headers,
                recorded_samples=len(self._recording_buffer),
                buffer_samples=len(self._ring_buffer),
                estimated_fs_hz=self._estimated_fs_hz,
                latest_sample=dict(self._latest_sample) if self._latest_sample else None,
                last_error=self._last_error,
                has_emg=self._has_emg,
            )

    def save_recorded_session(
        self,
        session_name: str,
        notes: str = "",
        output_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Save the recorded buffer via ``file_manager.save_session``.

        Enforces strict provenance routing:
        - ``mode="hardware"`` -> ``data_source="hardware"`` (``RAW_`` prefix, ``data/raw/``)
        - ``mode="simulated"`` -> ``data_source="simulated"`` (``SIM_`` prefix, ``data/simulated/``)
        """
        df = self.get_recorded_dataframe()
        if len(df) < 2:
            raise ValueError(
                f"Cannot save recording with fewer than 2 samples (got {len(df)})."
            )

        status = self.get_status()
        telemetry_note = (
            f"live_mode={self.mode}, valid_packets={status.valid_packets}, "
            f"corrupted_packets={status.corrupted_packets}, "
            f"live_fs_hz={status.estimated_fs_hz}"
        )
        if self.mode == "simulated":
            prefix = "[SYNTHETIC / SIMULATED LIVE STREAM - NOT CLINICAL]"
            full_notes = f"{prefix} {notes} | {telemetry_note}".strip()
        else:
            full_notes = f"{notes} | {telemetry_note}".strip() if notes.strip() else telemetry_note

        return save_session(
            df=df,
            config=self._config,
            session_name=session_name,
            data_source=self.mode,
            notes=full_notes,
            output_dir=output_dir,
        )

    def _append_valid_records(self, records: list[dict[str, float]]) -> None:
        """Thread-safely push one or more validated packets into buffers & telemetry."""
        if not records:
            return
        ts_col = self.timestamp_column
        with self._lock:
            for rec in records:
                self._ring_buffer.append(rec)
                if self._is_recording:
                    self._recording_buffer.append(rec)
            self._valid_packets += len(records)
            self._latest_sample = records[-1]

            # Estimate live sampling rate from the newest <= 200 samples in ring buffer
            tail_count = min(len(self._ring_buffer), 200)
            if tail_count >= 2:
                start_idx = len(self._ring_buffer) - tail_count
                tail_ts = [
                    self._ring_buffer[i][ts_col]
                    for i in range(start_idx, len(self._ring_buffer))
                ]
                self._estimated_fs_hz = _estimate_live_fs(tail_ts)

    def _run_hardware_loop(self) -> None:
        """Background producer loop draining lines from an ESP32 UART serial handle."""
        acq = self._serial_acq
        try:
            while not self._stop_event.is_set():
                if acq is None or not acq.is_connected or acq._serial is None:
                    break

                try:
                    raw_line = acq._serial.readline()
                except (serial.SerialException, OSError) as exc:
                    logger.error("Live serial stream disconnected: %s", exc)
                    with self._lock:
                        self._last_error = f"Serial connection lost: {exc}"
                        self._is_connected = False
                        self._is_running = False
                    break

                if not raw_line:
                    # Brief yield prevents CPU spin on finite mock streams or idle timeouts
                    time.sleep(0.002)
                    continue

                decoded = (
                    raw_line.decode("utf-8", errors="replace")
                    if isinstance(raw_line, (bytes, bytearray))
                    else str(raw_line)
                )
                cleaned = decoded.strip()
                if not cleaned:
                    continue

                if acq._is_header_or_comment_line(cleaned):
                    with self._lock:
                        self._skipped_headers += 1
                    continue

                try:
                    parsed = parse_serial_line(cleaned, self.expected_columns)
                except ValueError as exc:
                    logger.warning("Live stream skipped corrupted packet: %s", exc)
                    with self._lock:
                        self._corrupted_packets += 1
                    continue

                self._append_valid_records([parsed])
        finally:
            if acq is not None:
                acq.disconnect()
            with self._lock:
                self._is_connected = False
                self._is_running = False

    def _run_simulated_loop(self) -> None:
        """Background producer streaming paced synthetic 200 Hz IMU (+ optional EMG) packets."""
        schema = self._config["schema"]
        ts_col = schema["timestamp_column"]
        ax_c, ay_c, az_c, gx_c, gy_c, gz_c = schema["required_imu_columns"]
        emg_c = schema["optional_emg_columns"][0]

        rng = np.random.default_rng(self._sim_seed)
        dt_sec = 1.0 / self.target_fs_hz
        f_tr = self._sim_tremor_freq_hz
        lead_sec = self._sim_emg_lead_ms / 1000.0
        has_tr = f_tr > 0.0

        emitted = 0
        start_wall = time.monotonic()

        try:
            while not self._stop_event.is_set():
                elapsed_wall = time.monotonic() - start_wall
                target_count = int(elapsed_wall * self.target_fs_hz * self._sim_speed_factor)
                to_emit = min(target_count - emitted, 50)

                if to_emit <= 0:
                    time.sleep(0.015)
                    continue

                idx = np.arange(emitted, emitted + to_emit, dtype=float)
                t_sec = idx * dt_sec
                ts_ms = np.round(t_sec * 1000.0, 6)

                tr_phase = 2.0 * np.pi * f_tr * t_sec
                dr_phase = 2.0 * np.pi * 0.3 * t_sec
                hf_phase = 2.0 * np.pi * 45.0 * t_sec

                ax = (
                    (self._sim_accel_amp_g * np.sin(tr_phase) if has_tr else 0.0)
                    + 0.04 * np.sin(dr_phase)
                    + 0.02 * np.sin(hf_phase)
                    + rng.normal(0.0, 0.012, to_emit)
                )
                ay = (
                    (0.6 * self._sim_accel_amp_g * np.sin(tr_phase + 0.3) if has_tr else 0.0)
                    + 0.03 * np.cos(dr_phase)
                    + rng.normal(0.0, 0.012, to_emit)
                )
                az = (
                    1.0
                    + (0.35 * self._sim_accel_amp_g * np.sin(tr_phase + 0.6) if has_tr else 0.0)
                    + 0.02 * np.sin(dr_phase + 0.5)
                    + rng.normal(0.0, 0.012, to_emit)
                )
                gx = (
                    (0.7 * self._sim_gyro_amp_dps * np.cos(tr_phase) if has_tr else 0.0)
                    + 2.0 * np.sin(dr_phase)
                    + rng.normal(0.0, 0.9, to_emit)
                )
                gy = (
                    (self._sim_gyro_amp_dps * np.cos(tr_phase + 0.25) if has_tr else 0.0)
                    + 2.5 * np.cos(dr_phase)
                    + rng.normal(0.0, 0.9, to_emit)
                )
                gz = (
                    (0.5 * self._sim_gyro_amp_dps * np.cos(tr_phase + 0.5) if has_tr else 0.0)
                    + 1.5 * np.sin(dr_phase + 0.8)
                    + rng.normal(0.0, 0.9, to_emit)
                )

                emg = None
                if self._has_emg:
                    bursts = (
                        0.50 * 0.5 * (1.0 + np.sin(2.0 * np.pi * f_tr * (t_sec + lead_sec)))
                        if has_tr
                        else 0.0
                    )
                    emg = np.clip(
                        0.25 + bursts + rng.normal(0.0, 0.025, to_emit),
                        0.0,
                        3.3,
                    )

                batch: list[dict[str, float]] = []
                for k in range(to_emit):
                    row: dict[str, float] = {
                        ts_col: float(ts_ms[k]),
                        ax_c: float(ax[k]),
                        ay_c: float(ay[k]),
                        az_c: float(az[k]),
                        gx_c: float(gx[k]),
                        gy_c: float(gy[k]),
                        gz_c: float(gz[k]),
                    }
                    if emg is not None:
                        row[emg_c] = float(emg[k])
                    batch.append(row)

                self._append_valid_records(batch)
                emitted += to_emit
        finally:
            with self._lock:
                self._is_connected = False
                self._is_running = False
