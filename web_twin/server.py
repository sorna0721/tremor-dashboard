"""
FastAPI + WebSocket backend for the 3D Hand Tremor Digital Twin Web UI.

Supports four seamless telemetry modes:
1. ``manual``: Interactive kinematic tremor simulator with live frequency,
   amplitude, anatomical pattern (flexion_extension, pill_rolling, mixed_3d),
   EMG burst voltage, electromechanical lead lag, and noise overrides.
2. ``hardware_serial``: Real-time ESP32 USB/UART acquisition at configured baud
   rate (230400) via ``LiveSerialStreamer(mode="hardware")``.
3. ``simulated_stream``: Real-time 200 Hz synthetic stream via
   ``LiveSerialStreamer(mode="simulated")``.
4. ``csv_replay``: Real-time playback of any saved ``RAW_*.csv`` or
   ``SIM_*.csv`` recording via ``load_session()`` with play/pause/loop controls.

Streams ~50 Hz telemetry over ``WS /ws/telemetry`` using a drift-free leaky
high-pass gyroscope integrator for live/CSV wrist orientation and a rolling
orientation-invariant Summed 3D spectrum for dominant frequency estimation.

Launch locally from project root:
    uvicorn web_twin.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.acquisition.live_streamer import LiveSerialStreamer
from src.acquisition.serial_reader import list_available_ports
from src.analysis.tremor_analyzer import (
    ENGINEERING_DISCLAIMER,
    compute_engineering_intensity,
)
from src.preprocessing.imu_preprocessor import estimate_sampling_rate_hz
from src.storage.file_manager import list_sessions, load_session
from src.utils.config_loader import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
TELEMETRY_HZ = 50.0
TELEMETRY_DT = 1.0 / TELEMETRY_HZ
LEAKY_INTEGRATOR_TAU_SEC = 0.18  # ~0.88 Hz high-pass corner prevents MEMS gyro drift


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------
class ManualParams(BaseModel):
    tremor_freq_hz: float = Field(default=5.0, ge=0.0, le=12.0)
    accel_amp_g: float = Field(default=0.16, ge=0.0, le=0.60)
    pattern: Literal["flexion_extension", "pill_rolling", "mixed_3d"] = "flexion_extension"
    emg_burst_v: float = Field(default=0.65, ge=0.0, le=2.8)
    emg_lead_ms: float = Field(default=30.0, ge=-120.0, le=120.0)
    noise_std: float = Field(default=0.015, ge=0.0, le=0.15)


class ModeSwitchRequest(BaseModel):
    mode: Literal["manual", "hardware_serial", "simulated_stream", "csv_replay"]
    # Manual mode options
    manual_params: ManualParams | None = None
    # Hardware serial options
    port: str | None = None
    baud_rate: int | None = None
    # Simulated live stream options
    sim_tremor_freq_hz: float = Field(default=5.0, ge=0.0, le=12.0)
    sim_accel_amp_g: float = Field(default=0.16, ge=0.0, le=0.60)
    sim_include_emg: bool = True
    # CSV replay options
    csv_path: str | None = None
    playing: bool | None = None
    loop: bool | None = None
    speed: float = Field(default=1.0, gt=0.0, le=4.0)


class SaveRecordingRequest(BaseModel):
    session_name: str = Field(default="twin_live_capture", min_length=1, max_length=120)
    notes: str = ""
    output_dir: str | None = None


# ---------------------------------------------------------------------------
# Drift-Free Leaky High-Pass Gyroscope Integrator
# ---------------------------------------------------------------------------
class LeakyOrientationIntegrator:
    """Integrates 3-axis gyroscope angular velocities (deg/s) without DC drift.

    Uses ``angle[n] = alpha * angle[n-1] + omega_rad_s[n] * dt`` with
    ``alpha = exp(-dt / tau)`` so tremor oscillations (3-12 Hz) convert smoothly
    to wrist angles while static MEMS gyro bias decays exponentially to zero.
    """

    def __init__(self, tau_sec: float = LEAKY_INTEGRATOR_TAU_SEC, max_rad: float = 0.85) -> None:
        self.tau_sec = tau_sec
        self.max_rad = max_rad
        self.pitch_rad = 0.0
        self.roll_rad = 0.0
        self.yaw_rad = 0.0

    def reset(self) -> None:
        self.pitch_rad = 0.0
        self.roll_rad = 0.0
        self.yaw_rad = 0.0

    def step(
        self,
        gx_dps: float,
        gy_dps: float,
        gz_dps: float,
        dt_sec: float,
    ) -> tuple[float, float, float]:
        dt = max(1e-4, min(0.1, float(dt_sec)))
        alpha = math.exp(-dt / self.tau_sec)
        # Map gyro axes to anatomical wrist angles (gy->pitch flexion, gx->roll pronation, gz->yaw)
        self.roll_rad = float(
            np.clip(alpha * self.roll_rad + math.radians(gx_dps) * dt, -self.max_rad, self.max_rad)
        )
        self.pitch_rad = float(
            np.clip(alpha * self.pitch_rad + math.radians(gy_dps) * dt, -self.max_rad, self.max_rad)
        )
        self.yaw_rad = float(
            np.clip(alpha * self.yaw_rad + math.radians(gz_dps) * dt, -self.max_rad, self.max_rad)
        )
        return self.pitch_rad, self.roll_rad, self.yaw_rad


# ---------------------------------------------------------------------------
# Core Digital Twin State Engine
# ---------------------------------------------------------------------------
class DigitalTwinEngine:
    """Manages active telemetry source, kinematics, rolling spectrum, and recording."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        serial_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        self._serial_factory = serial_factory
        self._lock = threading.Lock()

        self.mode: str = "manual"
        self.manual_params = ManualParams()
        self._rng = np.random.default_rng(42)

        # Live streamer (used in hardware_serial and simulated_stream modes)
        self._streamer: LiveSerialStreamer | None = None

        # CSV replay state
        self._replay_df: pd.DataFrame | None = None
        self._replay_meta: dict[str, Any] = {}
        self._replay_fs_hz: float = float(self.config["hardware"]["target_sampling_rate_hz"])
        self._replay_cursor: float = 0.0
        self._replay_playing: bool = True
        self._replay_loop: bool = True
        self._replay_speed: float = 1.0
        self._replay_path: str | None = None

        # Kinematics & rolling analysis buffers (~5 s at 50 Hz = 256 samples)
        self._integrator = LeakyOrientationIntegrator()
        self._start_wall = time.monotonic()
        self._last_step_wall = self._start_wall
        self._rolling_imu: deque[tuple[float, float, float, float, float, float]] = deque(
            maxlen=256
        )
        self._frame_counter = 0

    def shutdown(self) -> None:
        """Stop any running background streamer thread cleanly."""
        with self._lock:
            streamer = self._streamer
            self._streamer = None
        if streamer is not None:
            streamer.stop()

    def _stop_active_streamer_locked(self) -> None:
        streamer = self._streamer
        self._streamer = None
        if streamer is not None:
            streamer.stop()

    def _list_saved_recordings(self) -> list[dict[str, Any]]:
        """List all saved CSV sessions in data/raw/ and data/simulated/."""
        raw_dir = PROJECT_ROOT / self.config["paths"]["raw_data_dir"]
        sim_dir = PROJECT_ROOT / self.config["paths"]["simulated_data_dir"]

        items: list[tuple[float, dict[str, Any]]] = []
        for source, folder in (("hardware", raw_dir), ("simulated", sim_dir)):
            for path in list_sessions(folder):
                items.append(
                    (
                        path.stat().st_mtime,
                        {
                            "filename": path.name,
                            "path": str(path),
                            "data_source": source,
                            "is_simulated": source == "simulated",
                        },
                    )
                )
        items.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in items]

    def get_status(self) -> dict[str, Any]:
        """Return full status payload for GET /api/status."""
        with self._lock:
            mode = self.mode
            manual_dict = self.manual_params.model_dump()
            streamer = self._streamer
            replay_state = {
                "csv_path": self._replay_path,
                "playing": self._replay_playing,
                "loop": self._replay_loop,
                "speed": self._replay_speed,
                "total_samples": len(self._replay_df) if self._replay_df is not None else 0,
                "cursor": int(self._replay_cursor),
                "is_simulated": bool(self._replay_meta.get("is_simulated", True)),
            }

        stream_status: dict[str, Any] | None = None
        if streamer is not None:
            st_obj = streamer.get_status()
            stream_status = {
                "mode": st_obj.mode,
                "is_running": st_obj.is_running,
                "is_connected": st_obj.is_connected,
                "is_recording": st_obj.is_recording,
                "port": st_obj.port,
                "baud_rate": st_obj.baud_rate,
                "valid_packets": st_obj.valid_packets,
                "corrupted_packets": st_obj.corrupted_packets,
                "recorded_samples": st_obj.recorded_samples,
                "estimated_fs_hz": st_obj.estimated_fs_hz,
                "last_error": st_obj.last_error,
                "has_emg": st_obj.has_emg,
            }

        data_source, is_simulated = self._current_provenance(mode, replay_state)

        return {
            "mode": mode,
            "data_source": data_source,
            "is_simulated": is_simulated,
            "manual_params": manual_dict,
            "stream_status": stream_status,
            "replay_state": replay_state,
            "available_ports": list_available_ports(),
            "saved_recordings": self._list_saved_recordings(),
            "config_defaults": {
                "port": self.config["serial"]["port"],
                "baud_rate": self.config["serial"]["baud_rate"],
                "target_sampling_rate_hz": self.config["hardware"]["target_sampling_rate_hz"],
                "emg_enabled": self.config["hardware"]["emg_enabled"],
                "tremor_band_low_hz": self.config["features"]["tremor_band_low_hz"],
                "tremor_band_high_hz": self.config["features"]["tremor_band_high_hz"],
            },
            "disclaimer": ENGINEERING_DISCLAIMER,
        }

    @staticmethod
    def _current_provenance(mode: str, replay_state: dict[str, Any]) -> tuple[str, bool]:
        if mode == "manual":
            return "manual", True
        if mode == "hardware_serial":
            return "hardware", False
        if mode == "simulated_stream":
            return "simulated", True
        # csv_replay
        is_sim = bool(replay_state.get("is_simulated", True))
        return ("simulated" if is_sim else "hardware"), is_sim

    def switch_mode(self, req: ModeSwitchRequest) -> dict[str, Any]:
        """Switch active mode or update parameters of the active mode."""
        if req.mode == "manual":
            with self._lock:
                switching_from_other = self.mode != "manual"
                if switching_from_other:
                    self._stop_active_streamer_locked()
                    self._integrator.reset()
                    self._rolling_imu.clear()
                self.mode = "manual"
                if req.manual_params is not None:
                    self.manual_params = req.manual_params
            return self.get_status()

        if req.mode == "hardware_serial":
            port = req.port or str(self.config["serial"]["port"])
            baud = int(req.baud_rate or self.config["serial"]["baud_rate"])
            new_streamer = LiveSerialStreamer(
                config=self.config,
                mode="hardware",
                port=port,
                baud_rate=baud,
                ring_buffer_sec=20.0,
                serial_factory=self._serial_factory,
            )
            if not new_streamer.start():
                err = new_streamer.get_status().last_error or f"Failed to open {port}"
                raise HTTPException(status_code=400, detail=err)

            with self._lock:
                self._stop_active_streamer_locked()
                self._streamer = new_streamer
                self.mode = "hardware_serial"
                self._integrator.reset()
                self._rolling_imu.clear()
            return self.get_status()

        if req.mode == "simulated_stream":
            new_streamer = LiveSerialStreamer(
                config=self.config,
                mode="simulated",
                ring_buffer_sec=20.0,
                sim_tremor_freq_hz=req.sim_tremor_freq_hz,
                sim_accel_amp_g=req.sim_accel_amp_g,
                sim_include_emg=req.sim_include_emg,
                sim_emg_lead_ms=30.0,
                sim_seed=42,
            )
            new_streamer.start()
            with self._lock:
                self._stop_active_streamer_locked()
                self._streamer = new_streamer
                self.mode = "simulated_stream"
                self._integrator.reset()
                self._rolling_imu.clear()
            return self.get_status()

        # csv_replay
        if req.csv_path is None:
            # Allow toggling play/pause/loop/speed on already-loaded CSV
            with self._lock:
                if self._replay_df is None:
                    raise HTTPException(
                        status_code=400,
                        detail="csv_path is required when entering csv_replay mode.",
                    )
                if req.playing is not None:
                    self._replay_playing = req.playing
                if req.loop is not None:
                    self._replay_loop = req.loop
                self._replay_speed = req.speed
                self.mode = "csv_replay"
            return self.get_status()

        csv_file = Path(req.csv_path)
        if not csv_file.exists() or csv_file.suffix.lower() != ".csv":
            raise HTTPException(
                status_code=400,
                detail=f"CSV recording not found or invalid file: {req.csv_path}",
            )

        try:
            df, metadata, report = load_session(csv_file, self.config)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not load CSV: {exc}") from exc

        if len(df) < 2:
            raise HTTPException(
                status_code=400,
                detail="CSV recording must contain at least 2 samples for replay.",
            )

        is_sim = (
            bool(metadata.get("is_simulated"))
            if metadata.get("is_simulated") is not None
            else (csv_file.name.upper().startswith("SIM_") or "simulated" in str(csv_file).lower())
        )
        metadata["is_simulated"] = is_sim
        metadata["data_source"] = "simulated" if is_sim else "hardware"

        ts_col = self.config["schema"]["timestamp_column"]
        est_fs = (
            float(report.estimated_fs_hz)
            if report.estimated_fs_hz > 0
            else estimate_sampling_rate_hz(df, timestamp_col=ts_col)
        )

        with self._lock:
            self._stop_active_streamer_locked()
            self._replay_df = df.reset_index(drop=True)
            self._replay_meta = metadata
            self._replay_fs_hz = est_fs
            self._replay_cursor = 0.0
            self._replay_playing = True if req.playing is None else req.playing
            self._replay_loop = True if req.loop is None else req.loop
            self._replay_speed = req.speed
            self._replay_path = str(csv_file)
            self.mode = "csv_replay"
            self._integrator.reset()
            self._rolling_imu.clear()

        return self.get_status()

    def start_recording(self) -> dict[str, Any]:
        with self._lock:
            streamer = self._streamer
        if streamer is None:
            raise HTTPException(
                status_code=400,
                detail="Recording is only available in hardware_serial or simulated_stream mode.",
            )
        streamer.start_recording()
        return {"is_recording": True, "mode": streamer.mode}

    def stop_recording(self) -> dict[str, Any]:
        with self._lock:
            streamer = self._streamer
        if streamer is None:
            raise HTTPException(
                status_code=400,
                detail="No active live stream to stop recording.",
            )
        df = streamer.stop_recording()
        return {"is_recording": False, "recorded_samples": len(df), "mode": streamer.mode}

    def save_recording(self, req: SaveRecordingRequest) -> dict[str, Any]:
        with self._lock:
            streamer = self._streamer
        if streamer is None:
            raise HTTPException(
                status_code=400,
                detail="No active live stream available to save.",
            )
        try:
            saved = streamer.save_recorded_session(
                session_name=req.session_name,
                notes=req.notes,
                output_dir=req.output_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "csv_path": str(saved["csv_path"]),
            "filename": saved["csv_path"].name,
            "metadata_path": str(saved["metadata_path"]),
            "data_source": saved["metadata"]["data_source"],
            "is_simulated": saved["metadata"]["is_simulated"],
            "num_samples": saved["report"].num_samples,
            "is_valid": saved["report"].is_valid,
        }

    def _compute_rolling_metrics(
        self,
    ) -> tuple[float, float, float, str, list[float], list[float]]:
        """Compute rolling 3D RMS, orientation-invariant Summed 3D spectrum, and tier."""
        if len(self._rolling_imu) < 8:
            return 0.0, 0.0, 0.0, "None", [], []

        arr = np.asarray(self._rolling_imu, dtype=float)
        # Remove per-axis mean to strip static ~1 g gravity and DC bias
        acc_c = arr[:, :3] - np.mean(arr[:, :3], axis=0, keepdims=True)
        gyro_c = arr[:, 3:6] - np.mean(arr[:, 3:6], axis=0, keepdims=True)

        accel_rms = float(np.sqrt(np.mean(np.sum(acc_c**2, axis=1))))
        gyro_rms = float(np.sqrt(np.mean(np.sum(gyro_c**2, axis=1))))

        # Summed 3D one-sided Hann-windowed spectrum (orientation-invariant, NO 2x doubling)
        n = len(acc_c)
        win = np.hanning(n)
        win_norm = float(np.sum(win**2)) * TELEMETRY_HZ
        freqs = np.fft.rfftfreq(n, d=TELEMETRY_DT)

        psd_3d = np.zeros_like(freqs)
        for col_i in range(3):
            fft_vals = np.fft.rfft(acc_c[:, col_i] * win)
            psd_3d += (np.abs(fft_vals) ** 2) / max(win_norm, 1e-12)
        if len(psd_3d) > 2:
            psd_3d[1:-1] *= 2.0

        disp_mask = freqs <= 20.0
        spec_freqs = [round(float(f), 2) for f in freqs[disp_mask]]
        spec_power = [round(float(p), 6) for p in psd_3d[disp_mask]]

        an_mask = (freqs >= 1.5) & (freqs <= 20.0)
        tr_mask = (freqs >= 3.0) & (freqs <= 12.0)

        dom_freq = 0.0
        power_ratio = 0.0
        if np.any(an_mask) and float(np.sum(psd_3d[an_mask])) > 1e-12:
            an_f = freqs[an_mask]
            an_p = psd_3d[an_mask]
            dom_freq = float(an_f[int(np.argmax(an_p))])
            total_an = float(np.trapezoid(an_p, an_f)) if len(an_p) >= 2 else float(np.sum(an_p))
            tr_p = (
                float(np.trapezoid(psd_3d[tr_mask], freqs[tr_mask]))
                if np.sum(tr_mask) >= 2
                else 0.0
            )
            power_ratio = float(np.clip(tr_p / max(total_an, 1e-12), 0.0, 1.0))

        det = self.config["analysis"]["detection"]
        tremor_detected = (
            (accel_rms >= float(det["min_accel_rms_g"]) or gyro_rms >= float(det["min_gyro_rms_dps"]))
            and (3.0 <= dom_freq <= 12.0)
            and (power_ratio >= float(det["min_tremor_power_ratio"]) * 0.85)
        )
        _, tier = compute_engineering_intensity(
            accel_rms_g=accel_rms,
            gyro_rms_dps=gyro_rms,
            tremor_detected=tremor_detected,
            config=self.config,
        )
        return (
            round(dom_freq, 2),
            round(accel_rms, 4),
            round(gyro_rms, 2),
            tier,
            spec_freqs,
            spec_power,
        )

    def next_telemetry_frame(self) -> dict[str, Any]:
        """Generate or sample the next ~50 Hz telemetry payload for WebSocket push."""
        now = time.monotonic()
        with self._lock:
            dt = max(0.005, min(0.05, now - self._last_step_wall))
            self._last_step_wall = now
            self._frame_counter += 1
            mode = self.mode

            if mode == "manual":
                frame = self._step_manual_locked(now - self._start_wall)
            elif mode in ("hardware_serial", "simulated_stream"):
                frame = self._step_live_stream_locked(dt)
            else:
                frame = self._step_csv_replay_locked(dt)

            self._rolling_imu.append(
                (
                    frame["ax_g"],
                    frame["ay_g"],
                    frame["az_g"],
                    frame["gx_dps"],
                    frame["gy_dps"],
                    frame["gz_dps"],
                )
            )
            (
                dom_freq,
                acc_rms,
                gyro_rms,
                tier,
                spec_freqs,
                spec_power,
            ) = self._compute_rolling_metrics()

            frame["dominant_freq_hz"] = dom_freq
            frame["accel_rms_g"] = acc_rms
            frame["gyro_rms_dps"] = gyro_rms
            frame["intensity_tier"] = tier
            frame["mode"] = mode
            frame["spectrum_freqs"] = spec_freqs
            frame["spectrum_power"] = spec_power
            return frame

    def _step_manual_locked(self, elapsed_sec: float) -> dict[str, Any]:
        p = self.manual_params
        f = p.tremor_freq_hz
        amp = p.accel_amp_g
        omega = 2.0 * math.pi * f
        phi = omega * elapsed_sec
        has_tr = f > 0.0 and amp > 0.0

        # Anatomically realistic angular excursion scaled from accel amplitude
        base_rad = min(0.45, amp * 1.45) if has_tr else 0.0

        if p.pattern == "flexion_extension":
            pitch_rad = base_rad * math.sin(phi)
            roll_rad = 0.12 * base_rad * math.sin(phi + 0.3)
            yaw_rad = 0.08 * base_rad * math.sin(phi + 0.5)
            finger_curl = 0.16 + (0.14 * 0.5 * (1.0 + math.sin(phi + 0.4)) if has_tr else 0.0)
            ax_amp, ay_amp, az_amp = amp, 0.25 * amp, 0.35 * amp
            dpitch = omega * base_rad * math.cos(phi)
            droll = omega * 0.12 * base_rad * math.cos(phi + 0.3)
            dyaw = omega * 0.08 * base_rad * math.cos(phi + 0.5)
        elif p.pattern == "pill_rolling":
            pitch_rad = 0.25 * base_rad * math.sin(phi + 0.4)
            roll_rad = 1.15 * base_rad * math.sin(phi)
            yaw_rad = 0.20 * base_rad * math.cos(phi)
            finger_curl = 0.32 + (0.50 * 0.5 * (1.0 + math.sin(phi)) if has_tr else 0.0)
            ax_amp, ay_amp, az_amp = 0.45 * amp, amp, 0.30 * amp
            dpitch = omega * 0.25 * base_rad * math.cos(phi + 0.4)
            droll = omega * 1.15 * base_rad * math.cos(phi)
            dyaw = -omega * 0.20 * base_rad * math.sin(phi)
        else:  # mixed_3d
            pitch_rad = 0.85 * base_rad * math.sin(phi)
            roll_rad = 0.75 * base_rad * math.sin(phi + 0.55)
            yaw_rad = 0.55 * base_rad * math.sin(phi + 1.1)
            finger_curl = 0.24 + (0.28 * 0.5 * (1.0 + math.sin(phi + 0.3)) if has_tr else 0.0)
            ax_amp, ay_amp, az_amp = amp, 0.75 * amp, 0.55 * amp
            dpitch = omega * 0.85 * base_rad * math.cos(phi)
            droll = omega * 0.75 * base_rad * math.cos(phi + 0.55)
            dyaw = omega * 0.55 * base_rad * math.cos(phi + 1.1)

        noise = p.noise_std
        drift = 0.025 * math.sin(2.0 * math.pi * 0.3 * elapsed_sec)
        ax_g = (ax_amp * math.sin(phi) if has_tr else 0.0) + drift + float(self._rng.normal(0.0, noise))
        ay_g = (ay_amp * math.sin(phi + 0.35) if has_tr else 0.0) + 0.8 * drift + float(self._rng.normal(0.0, noise))
        az_g = 1.0 + (az_amp * math.sin(phi + 0.7) if has_tr else 0.0) + float(self._rng.normal(0.0, noise))

        gyro_noise = max(0.3, noise * 50.0)
        gx_dps = math.degrees(droll) + float(self._rng.normal(0.0, gyro_noise))
        gy_dps = math.degrees(dpitch) + float(self._rng.normal(0.0, gyro_noise))
        gz_dps = math.degrees(dyaw) + float(self._rng.normal(0.0, gyro_noise))

        lead_sec = p.emg_lead_ms / 1000.0
        emg_burst = (
            p.emg_burst_v * 0.5 * (1.0 + math.sin(2.0 * math.pi * f * (elapsed_sec + lead_sec)))
            if has_tr
            else 0.0
        )
        emg_v = float(np.clip(0.25 + emg_burst + float(self._rng.normal(0.0, 0.02)), 0.0, 3.3))

        return {
            "timestamp_ms": round(elapsed_sec * 1000.0, 2),
            "ax_g": round(ax_g, 4),
            "ay_g": round(ay_g, 4),
            "az_g": round(az_g, 4),
            "gx_dps": round(gx_dps, 2),
            "gy_dps": round(gy_dps, 2),
            "gz_dps": round(gz_dps, 2),
            "emg_v": round(emg_v, 4),
            "pitch_rad": round(pitch_rad, 4),
            "roll_rad": round(roll_rad, 4),
            "yaw_rad": round(yaw_rad, 4),
            "finger_curl": round(float(np.clip(finger_curl, 0.0, 1.0)), 4),
            "data_source": "manual",
            "is_simulated": True,
        }

    def _step_live_stream_locked(self, dt_sec: float) -> dict[str, Any]:
        streamer = self._streamer
        is_sim = self.mode == "simulated_stream"
        data_source = "simulated" if is_sim else "hardware"

        if streamer is None:
            return self._idle_frame(data_source=data_source, is_simulated=is_sim)

        status = streamer.get_status()
        sample = status.latest_sample
        if sample is None:
            return self._idle_frame(data_source=data_source, is_simulated=is_sim)

        ax_g = float(sample.get("ax_g", 0.0))
        ay_g = float(sample.get("ay_g", 0.0))
        az_g = float(sample.get("az_g", 1.0))
        gx_dps = float(sample.get("gx_dps", 0.0))
        gy_dps = float(sample.get("gy_dps", 0.0))
        gz_dps = float(sample.get("gz_dps", 0.0))
        emg_v = float(np.clip(sample.get("emg_v", 0.0), 0.0, 3.3)) if status.has_emg else 0.0

        pitch_rad, roll_rad, yaw_rad = self._integrator.step(gx_dps, gy_dps, gz_dps, dt_sec)
        curl_drive = (emg_v / 1.5) if status.has_emg else (abs(roll_rad) * 1.4)
        finger_curl = float(np.clip(0.15 + 0.55 * curl_drive, 0.10, 0.90))

        return {
            "timestamp_ms": round(float(sample.get("timestamp_ms", 0.0)), 2),
            "ax_g": round(ax_g, 4),
            "ay_g": round(ay_g, 4),
            "az_g": round(az_g, 4),
            "gx_dps": round(gx_dps, 2),
            "gy_dps": round(gy_dps, 2),
            "gz_dps": round(gz_dps, 2),
            "emg_v": round(emg_v, 4),
            "pitch_rad": round(pitch_rad, 4),
            "roll_rad": round(roll_rad, 4),
            "yaw_rad": round(yaw_rad, 4),
            "finger_curl": round(finger_curl, 4),
            "data_source": data_source,
            "is_simulated": is_sim,
        }

    def _step_csv_replay_locked(self, dt_sec: float) -> dict[str, Any]:
        is_sim = bool(self._replay_meta.get("is_simulated", True))
        data_source = "simulated" if is_sim else "hardware"
        df = self._replay_df
        if df is None or len(df) == 0:
            return self._idle_frame(data_source=data_source, is_simulated=is_sim)

        n = len(df)
        if self._replay_playing:
            advance = dt_sec * self._replay_fs_hz * self._replay_speed
            self._replay_cursor += advance
            if self._replay_cursor >= n:
                if self._replay_loop:
                    self._replay_cursor %= n
                else:
                    self._replay_cursor = float(n - 1)
                    self._replay_playing = False

        idx = int(min(n - 1, max(0, math.floor(self._replay_cursor))))
        row = df.iloc[idx]

        ax_g = float(row.get("ax_g", 0.0))
        ay_g = float(row.get("ay_g", 0.0))
        az_g = float(row.get("az_g", 1.0))
        gx_dps = float(row.get("gx_dps", 0.0))
        gy_dps = float(row.get("gy_dps", 0.0))
        gz_dps = float(row.get("gz_dps", 0.0))
        has_emg = "emg_v" in df.columns
        emg_v = float(np.clip(row["emg_v"], 0.0, 3.3)) if has_emg else 0.0

        pitch_rad, roll_rad, yaw_rad = self._integrator.step(gx_dps, gy_dps, gz_dps, dt_sec)
        curl_drive = (emg_v / 1.5) if has_emg else (abs(roll_rad) * 1.4)
        finger_curl = float(np.clip(0.15 + 0.55 * curl_drive, 0.10, 0.90))

        return {
            "timestamp_ms": round(float(row.get("timestamp_ms", idx * 5.0)), 2),
            "ax_g": round(ax_g, 4),
            "ay_g": round(ay_g, 4),
            "az_g": round(az_g, 4),
            "gx_dps": round(gx_dps, 2),
            "gy_dps": round(gy_dps, 2),
            "gz_dps": round(gz_dps, 2),
            "emg_v": round(emg_v, 4),
            "pitch_rad": round(pitch_rad, 4),
            "roll_rad": round(roll_rad, 4),
            "yaw_rad": round(yaw_rad, 4),
            "finger_curl": round(finger_curl, 4),
            "data_source": data_source,
            "is_simulated": is_sim,
        }

    def _idle_frame(self, *, data_source: str, is_simulated: bool) -> dict[str, Any]:
        return {
            "timestamp_ms": round((time.monotonic() - self._start_wall) * 1000.0, 2),
            "ax_g": 0.0,
            "ay_g": 0.0,
            "az_g": 1.0,
            "gx_dps": 0.0,
            "gy_dps": 0.0,
            "gz_dps": 0.0,
            "emg_v": 0.0,
            "pitch_rad": 0.0,
            "roll_rad": 0.0,
            "yaw_rad": 0.0,
            "finger_curl": 0.16,
            "data_source": data_source,
            "is_simulated": is_simulated,
        }


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------
def create_app(
    config: dict[str, Any] | None = None,
    *,
    serial_factory: Callable[..., Any] | None = None,
) -> FastAPI:
    """Create and configure the 3D Hand Tremor Digital Twin FastAPI app."""
    engine = DigitalTwinEngine(config=config, serial_factory=serial_factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        engine.shutdown()

    fastapi_app = FastAPI(
        title="3D Hand Tremor Digital Twin",
        version="1.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.engine = engine

    if STATIC_DIR.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @fastapi_app.get("/")
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @fastapi_app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return engine.get_status()

    @fastapi_app.post("/api/mode")
    async def post_mode(req: ModeSwitchRequest) -> dict[str, Any]:
        return engine.switch_mode(req)

    @fastapi_app.post("/api/recording/start")
    async def post_recording_start() -> dict[str, Any]:
        return engine.start_recording()

    @fastapi_app.post("/api/recording/stop")
    async def post_recording_stop() -> dict[str, Any]:
        return engine.stop_recording()

    @fastapi_app.post("/api/recording/save")
    async def post_recording_save(req: SaveRecordingRequest) -> dict[str, Any]:
        return engine.save_recording(req)

    @fastapi_app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                frame = engine.next_telemetry_frame()
                await websocket.send_json(frame)
                await asyncio.sleep(TELEMETRY_DT)
        except WebSocketDisconnect:
            logger.debug("WebSocket telemetry client disconnected cleanly.")
        except Exception as exc:
            logger.warning("WebSocket telemetry loop ended: %s", exc)

    return fastapi_app


app = create_app()
