# Tremor Monitoring & Analysis System

An end-to-end, modular Python engineering software platform for acquiring, validating, preprocessing, analyzing, fusing, and visualizing **6-axis IMU** and **MyoWare EMG envelope** tremor signals from an **ESP32** microcontroller over USB/UART Serial.

> **Engineering Prototype Disclaimer:** This software is an **engineering monitoring and signal-analysis prototype**. It is **NOT** a medical or diagnostic device and does **NOT** diagnose Parkinson's disease or any neurological condition. All frequency-band categories and intensity tiers represent relative engineering signal metrics (not clinical UPDRS/TETRAS scores).

---

## Key Capabilities

- **Hardware-First & Config-Driven**: All serial ports, baud rates, sampling rates, schemas, filter cutoffs, window sizes, detection thresholds, and fusion gates live in [`config/settings.yaml`](config/settings.yaml) and are validated on load by [`src/utils/config_loader.py`](src/utils/config_loader.py).
- **Strict Data Provenance Separation**: Simulated verification files (`data/simulated/`, `SIM_` prefix, `is_simulated: true`, `[SIMULATED DATA]` banners) are strictly separated from hardware captures (`data/raw/`, `RAW_` prefix, `is_simulated: false`).
- **Physically Accurate DSP**:
  - **IMU**: Zero-phase order-4 Butterworth SOS band-pass (`1.5–20.0 Hz`) + orientation-invariant **Summed 3D Welch PSD** ($P_x + P_y + P_z$) and signed **1st-PCA projection** (explicitly avoiding 2× frequency-doubling artifacts from vector-magnitude FFT/correlation).
  - **MyoWare EMG Envelope**: Respects MyoWare's hardware-rectified analog output (`0–3.3 V`)—never applies raw-EMG 20–450 Hz band-pass filtering or double software rectification. Uses 15 Hz zero-phase low-pass smoothing, 10th-percentile baseline correction, ADC saturation/flatline auditing, and 1.5–20 Hz tremor-modulation extraction.
- **Multimodal Sensor Fusion**: Synchronizes IMU and EMG windows 1-to-1, estimates electromechanical EMG lead lag (`emg_lead_ms`), and classifies sessions into 6 engineering states (distinguishing confirmed neuro-mechanical tremor from passive external vibration, sustained isometric contractions, restrained-limb bursts, and uncoupled rhythms).
- **Real-Time & Offline Streamlit Dashboard**: 6-page interactive Plotly dashboard featuring background-thread 200 Hz live monitoring (`0_Live_Monitoring.py`), interactive filter controls, PSD/feature exploration, report export (`.md` + `.json`), recording history, and a gated ML readiness audit.
- **Scientifically Gated Machine Learning**: Audits real labeled multi-subject recordings in `data/raw/` before permitting ML training, refuses simulated data by default, and enforces leakage-free subject-wise cross-validation (`LeaveOneGroupOut` / `GroupKFold`) inside `StandardScaler` pipelines.

---

## Confirmed Hardware & Signal Specifications

| Component | Ground-Truth Specification | Config Key (`config/settings.yaml`) |
| :--- | :--- | :--- |
| **IMU Sensor** | MPU9250 / ICM-20948, 6-axis (`ax_g, ay_g, az_g` in `g`; `gx_dps, gy_dps, gz_dps` in `deg/s`) | `hardware.imu_model`, `schema.required_imu_columns` |
| **EMG Sensor** | MyoWare 1.0/2.0 **hardware-rectified envelope** (`emg_v`, `0.0–3.3 V` ESP32 ADC) | `hardware.emg_model`, `hardware.emg_enabled: false` |
| **Microcontroller Link** | ESP32 over USB/UART Serial on Windows (`230400 baud` target for 2× headroom at 200 Hz) | `serial.port`, `serial.baud_rate` |
| **Sampling Rate** | `200 Hz` target (`5 ms` interval); **always derived from `timestamp_ms`** (`sampling_rate_verified: false` until verified on hardware) | `hardware.target_sampling_rate_hz` |

---

## Project Structure

```text
tremor_project/
├── config/
│   └── settings.yaml                 # Single source of truth for hardware, DSP, analysis & fusion
├── data/
│   ├── raw/                          # Real ESP32 hardware recordings (RAW_*.csv + .meta.json)
│   ├── simulated/                    # Synthetic offline test datasets (SIM_*.csv + .meta.json)
│   └── processed/                    # Extracted windowed & fused feature CSVs
├── reports/                          # Exported comparison plots, HTML previews, .md/.json reports
├── docs/
│   ├── ARCHITECTURE.md               # Mermaid block diagrams, DSP flowcharts & module reference
│   └── VIVA_GUIDE.md                 # 2-minute summary, key formulas & top 12 viva Q&As
├── src/
│   ├── utils/
│   │   ├── config_loader.py          # YAML loader & strict Nyquist/threshold validator
│   │   └── simulator.py              # Offline 6-axis IMU + MyoWare EMG envelope simulator
│   ├── acquisition/
│   │   ├── validator.py              # Serial packet parser & DataFrame timing/gap auditor
│   │   ├── serial_reader.py          # Resilient ESP32 USB/UART serial acquisition class
│   │   └── live_streamer.py          # Thread-safe Producer-Consumer ring-buffer live streamer
│   ├── storage/
│   │   └── file_manager.py           # Collision-safe CSV + .meta.json storage (RAW_ vs SIM_)
│   ├── preprocessing/
│   │   ├── imu_preprocessor.py       # Zero-phase Butterworth SOS bandpass & 3D vector norms
│   │   └── emg_preprocessor.py       # MyoWare quality audit, LP smoothing, baseline & modulation
│   ├── features/
│   │   ├── imu_features.py           # Sliding windows, 3D time features & Summed 3D Welch PSD
│   │   └── emg_features.py           # Envelope activation (MAV/RMS/iEMG/WL) & modulation PSD
│   ├── analysis/
│   │   └── tremor_analyzer.py        # Detection, characterization, bands, intensity & trends
│   ├── fusion/
│   │   └── sensor_fusion.py          # 1-to-1 sync, PCA cross-correlation lag & 6-state fusion
│   ├── visualization/
│   │   ├── plots.py                  # 5 reusable interactive Plotly figure builders
│   │   └── report_generator.py       # Markdown/JSON report exporter & HTML preview builder
│   └── ml/
│       ├── dataset_audit.py          # Real multi-subject data sufficiency gate (data/raw/)
│       └── trainer.py                # Leakage-free subject-wise LOSO/GroupKFold baseline CV
├── dashboard/
│   ├── pipeline.py                   # UI-independent offline pipeline + @st.cache_data wrappers
│   ├── ui_helpers.py                 # Shared sidebar selector & simulated/disclaimer banners
│   ├── app.py                        # Page 1: Overview
│   └── pages/
│       ├── 0_Live_Monitoring.py      # Page 0: Live ESP32 & Simulated Real-Time Monitoring
│       ├── 1_Signal_Processing.py    # Page 2: Interactive IMU Filters & EMG Envelope Quality
│       ├── 2_Feature_Analysis.py     # Page 3: Summed 3D PSD & Sliding-Window Feature Trends
│       ├── 3_Tremor_and_Fusion.py    # Page 4: Tremor Assessment, Fusion Coupling & Report Export
│       ├── 4_Recording_History.py    # Page 5: Hardware & Simulated Session Browser
│       └── 5_ML_Analysis.py          # Page 6: ML Readiness Audit & Simulated CV Smoke Test
├── tests/                            # 86 automated pytest unit & integration tests
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Module Summary

| # | Module | Core Responsibility | Unit Tests |
| :-: | :--- | :--- | :-: |
| 1 | `src/utils/config_loader.py` | Load & validate `config/settings.yaml` (Nyquist, ADC, band & fusion checks) | covered across suite |
| 2 | `src/acquisition/validator.py` | Parse serial CSV packets & audit DataFrames for NaNs, monotonicity, rate & gaps | 6 (`test_validator.py`) |
| 3 | `src/storage/file_manager.py` | Collision-safe `RAW_` / `SIM_` CSV + `.meta.json` persistence | 5 (`test_file_manager.py`) |
| 4 | `src/utils/simulator.py` | Offline 200 Hz 6-axis IMU + clamped 0–3.3 V MyoWare envelope generator | 6 (`test_simulator.py`) |
| 5 | `src/acquisition/serial_reader.py` | ESP32 COM port discovery, resilient packet reading & mid-stream disconnect recovery | 8 (`test_serial_reader.py`) |
| 6 | `src/preprocessing/imu_preprocessor.py` | Zero-phase Butterworth SOS `1.5–20 Hz` filtering & 3D vector magnitudes | 7 (`test_imu_preprocessor.py`) |
| 7 | `src/preprocessing/emg_preprocessor.py` | MyoWare saturation/flatline audit, 15 Hz LP smoothing, baseline & modulation | 7 (`test_emg_preprocessor.py`) |
| 8 | `src/features/imu_features.py` | Sliding windows, 3D RMS/energy/SMA & orientation-invariant Summed 3D Welch PSD | 6 (`test_imu_features.py`) |
| 9 | `src/features/emg_features.py` | Aligned EMG activation (MAV, RMS, VAR, peak, iEMG, WL) & modulation PSD | 6 (`test_emg_features.py`) |
| 10 | `src/analysis/tremor_analyzer.py` | Tremor detection, bands, monotonic engineering intensity, trends & EMG pattern | 7 (`test_tremor_analyzer.py`) |
| 11 | `src/fusion/sensor_fusion.py` | Feature sync, signed 1st-PCA cross-correlation lag & 6-state fusion verdicts | 7 (`test_sensor_fusion.py`) |
| 12 | `src/visualization/plots.py`, `report_generator.py` | 5 reusable Plotly figures + `.md` / `.json` / `.html` session reporting | 6 (`test_visualization.py`) |
| 13 | `dashboard/pipeline.py`, `app.py`, `pages/1..4` | Core offline multipage Streamlit dashboard with `@st.cache_data` | 5 (`test_dashboard_pipeline.py`) |
| 14 | `src/acquisition/live_streamer.py`, `pages/0_Live_Monitoring.py` | Background daemon thread + `deque` ring buffer & 4 Hz live Streamlit fragment | 5 (`test_live_streamer.py`) |
| 15 | `src/ml/dataset_audit.py`, `trainer.py`, `pages/5_ML_Analysis.py` | Real multi-subject ML readiness gate & leakage-free subject-wise CV | 5 (`test_ml_pipeline.py`) |
| **Total** | **15 Engineering Modules + Docs** | **Full Offline, Real-Time & Gated-ML Architecture** | **86 Tests Passing** |

---

## Installation & Quick Start (Windows PowerShell)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verify Full Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Expected result: **`86 passed`**.

### 3. Launch the Interactive Streamlit Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
Open the URL printed in the terminal (default `http://localhost:8501`). Even without a physical ESP32 attached, you can click **Generate 5 Hz Simulated Demo (IMU+EMG)** in the sidebar or try **Simulated Live Stream (Testing Mode)** on the **Live Monitoring** page.

### 4. Useful CLI Module Commands
Run any module directly from the project root using `python -m`:
```powershell
# Inspect validated configuration
.\.venv\Scripts\python.exe -m src.utils.config_loader

# List detected Windows COM ports
.\.venv\Scripts\python.exe -m src.acquisition.serial_reader --list-ports

# Generate a synthetic 6 Hz tremor session into data/simulated/
.\.venv\Scripts\python.exe -m src.utils.simulator --freq 6.0 --duration 10.0

# Verify IMU & EMG preprocessing (exports comparison plots to reports/)
.\.venv\Scripts\python.exe -m src.preprocessing.imu_preprocessor
.\.venv\Scripts\python.exe -m src.preprocessing.emg_preprocessor

# Run IMU & EMG feature extraction demos (exports to data/processed/)
.\.venv\Scripts\python.exe -m src.features.imu_features
.\.venv\Scripts\python.exe -m src.features.emg_features

# Run 3-scenario tremor analysis & 4-scenario IMU+EMG fusion benchmarks
.\.venv\Scripts\python.exe -m src.analysis.tremor_analyzer
.\.venv\Scripts\python.exe -m src.fusion.sensor_fusion

# Build interactive HTML preview & Markdown/JSON session report
.\.venv\Scripts\python.exe -m src.visualization.report_generator

# Audit real hardware recordings in data/raw/ for ML readiness
.\.venv\Scripts\python.exe -m src.ml.dataset_audit
```

---

## Summary of Verified Engineering Results (Simulated Benchmarks)

> *Note: All benchmark results below were generated on offline synthetic waveforms (`is_simulated=True`) for algorithmic verification prior to hardware data collection.*

### 1. Zero-Phase Butterworth IMU Filter Attenuation (`1.5–20.0 Hz`, Order 4, 200 Hz)
| Signal Component | Raw Amplitude | Filtered Amplitude | Attenuation / Gain |
| :--- | ---: | ---: | ---: |
| `0.0 Hz` Static Gravity (`az_g`) | `1.00021 g` | `0.00048 g` | **-66.42 dB** |
| `0.3 Hz` Posture Drift (`ax_g`) | `0.05031 g` | `0.00018 g` | **-48.70 dB** |
| `6.0 Hz` Tremor (`ax_g`) | `0.15002 g` | `0.15008 g` | **0.00 dB** *(0-sample phase lag, $r > 0.999$)* |
| `45.0 Hz` High-Freq Noise (`ax_g`) | `0.03015 g` | `0.00001 g` | **-69.34 dB** |

### 2. Sliding-Window Feature Separation (`6.0 Hz` Tremor vs. Resting Baseline)
| Metric | `6.0 Hz` Tremor | No-Tremor Baseline |
| :--- | ---: | ---: |
| Accel 3D RMS (`g`) | **0.1556** | 0.0109 |
| Accel Tremor Power Ratio (`3–12 / 1.5–20 Hz`) | **0.9977** | 0.5237 |
| Accel Spectral Entropy (`0–1`) | **0.2490** | 0.9789 |
| Gyro 3D RMS (`deg/s`) | **26.2874** | 0.7862 |
| EMG MAV Above Baseline (`V`) | **0.2346** | 0.0322 |
| EMG Mod Tremor Power Ratio | **0.9979** | 0.5905 |
| EMG Mod Spectral Entropy | **0.2499** | 0.9485 |

### 3. IMU + EMG Sensor Fusion 4-Scenario Benchmark
| Benchmark Scenario | IMU-Only | EMG-Only | Fused | Peak Corr | EMG Lead (`ms`) | Coupling | Fusion Classification |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **1. 5 Hz Tremor (+30 ms EMG lead)** | `True` | `True` | `True` | **0.99** | **+25.0** *(+30.0 in-phase)* | **1.00** | `confirmed_neuro_mechanical_tremor` |
| **2. 5 Hz Passive Vibration (Resting EMG)** | `True` | `False` | `False` | 0.12 | +63.0 | 0.27 | `mechanical_motion_without_emg_bursts` |
| **3. Sustained Isometric Fist (1.5 s rest cal)** | `False` | `False` | `False` | 0.15 | +0.0 | 0.30 | `voluntary_tonic_contraction_no_tremor` |
| **4. Restrained Limb (5 Hz EMG, Weak IMU)** | `False` | `True` | `False` | 0.12 | +28.0 | 0.28 | `emg_bursts_without_imu_motion` |

### 4. ML Sufficiency Audit Status (`data/raw/`)
- Current status: **`is_ready_for_ml = False`** (`0` labeled real multi-subject recordings vs. minimum `5` subjects, `5` sessions/class, `20` windows/class). ML training remains intentionally gated until real ESP32 multi-subject data is collected and tagged.

---

## Further Documentation

- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**: System block diagrams, IMU vs. MyoWare signal-processing flowcharts, and module-by-module interface reference.
- **[`docs/VIVA_GUIDE.md`](docs/VIVA_GUIDE.md)**: 2-minute viva pitch, core DSP formulas, and answers to the top 12 likely panel questions.
