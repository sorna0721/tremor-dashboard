# Tremor Monitoring & Analysis System — Project Rules

## Hardware & Signal Ground Truth (Do Not Assume Otherwise)
- IMU: MPU9250 / ICM-20948, starting with 6-axis (ax_g, ay_g, az_g in g; gx_dps, gy_dps, gz_dps in deg/s).
- EMG: MyoWare 1.0/2.0 hardware **rectified envelope** output (emg_v in volts, 0–3.3 V ESP32 ADC), currently `emg_enabled: false` in `config/settings.yaml`.
- NEVER apply raw-EMG 20–450 Hz band-pass filtering or software rectification to MyoWare envelope signals; that destroys 3–12 Hz tremor modulation.
- Microcontroller & Link: ESP32 over USB/UART Serial on Windows (230400 baud target).
- Target sampling rate: 200 Hz (5 ms interval), NOT YET VERIFIED on hardware (`sampling_rate_verified: false`). Always derive actual sampling rate from `timestamp_ms`.

## Scientific & Engineering Integrity
- Strictly separate simulated data (`data/simulated/`, `SIM_` prefix, `is_simulated: true`) from hardware recordings (`data/raw/`, `RAW_` prefix).
- NEVER label simulated data as patient/clinical data.
- NEVER claim the system diagnoses Parkinson's disease; this is an engineering monitoring and signal-analysis prototype.
- Do not add machine learning until real labeled multi-session data is audited for sufficiency; enforce subject-wise splits if ML is built.

## Environment & Testing Standards
- OS: Windows PowerShell. Virtual environment: `.\.venv\Scripts\python.exe`.
- Always run modules with `python -m src.<package>.<module>` and verify with `pytest -v` (configured via `pytest.ini`).
- Read settings from `config/settings.yaml` via `src/utils/config_loader.py`; never hardcode COM ports, baud rates, sampling rates, or column lists.

## Mentor & Incremental Workflow Rules
- Work ONE module at a time. Never scaffold multiple future phases in one turn.
- Keep the agent in Planning / confirm-before-run mode for terminal commands.
- Before writing code for any module, briefly explain: what we are building, why we need it, and the underlying signal-processing/engineering theory.
- After writing a module + its `tests/test_<module>.py`, run `pytest -v` and provide a short verification question to check understanding.

## Completed Modules (Do Not Break Existing 11 Tests)
1. `config/settings.yaml` & `src/utils/config_loader.py`
2. `src/acquisition/validator.py` + `tests/test_validator.py` (6 tests passing)
3. `src/storage/file_manager.py` + `tests/test_file_manager.py` (5 tests passing)

4. src/utils/simulator.py + 	ests/test_simulator.py (6 tests passing — 17 total)

5. src/acquisition/serial_reader.py + 	ests/test_serial_reader.py (8 tests passing — 25 total)

6. src/preprocessing/imu_preprocessor.py + 	ests/test_imu_preprocessor.py (7 tests passing — 32 total)

7. `src/preprocessing/emg_preprocessor.py` + `tests/test_emg_preprocessor.py` (7 tests passing — 39 total)

8. `src/features/imu_features.py` + `tests/test_imu_features.py` (6 tests passing — 45 total)

9. `src/features/emg_features.py` + `tests/test_emg_features.py` (6 tests passing — 51 total)

10. `src/analysis/tremor_analyzer.py` + `tests/test_tremor_analyzer.py` (7 tests passing — 58 total)

11. `src/fusion/sensor_fusion.py` + `tests/test_sensor_fusion.py` (7 tests passing — 65 total)

12. `src/visualization/plots.py`, `src/visualization/report_generator.py` + `tests/test_visualization.py` (6 tests passing — 71 total)

13. `dashboard/pipeline.py`, `dashboard/app.py`, `dashboard/pages/` + `tests/test_dashboard_pipeline.py` (5 tests passing — 76 total)

14. `src/acquisition/live_streamer.py`, `dashboard/pages/0_Live_Monitoring.py` + `tests/test_live_streamer.py` (5 tests passing — 81 total)

15. `src/ml/dataset_audit.py`, `src/ml/trainer.py`, `dashboard/pages/5_ML_Analysis.py` + `tests/test_ml_pipeline.py` (5 tests passing — 86 total)

16. `.gitignore`, `README.md`, `docs/ARCHITECTURE.md`, `docs/VIVA_GUIDE.md` (86/86 tests passing)

17. web_twin/ (server.py, static/index.html, static/hand_twin.js) + 	ests/test_web_twin.py (5 tests passing — 91 total)

## Project Status
- All 17 modules complete and verified (91/91 tests passing).