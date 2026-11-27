# System Architecture & Signal-Processing Design

This document describes the end-to-end software architecture, data provenance boundaries, signal-processing flow, and module interfaces of the **Tremor Monitoring & Analysis System**. It is structured so sections can be adapted directly into an engineering final-year project report.

---

## 1. High-Level Software Block Diagram

```mermaid
flowchart TD
    CFG["config/settings.yaml\n+ src/utils/config_loader.py"]

    subgraph ACQ["Acquisition & Simulation Layer"]
        HW["ESP32 + MPU9250 + Optional MyoWare\n(USB/UART @ 230400 baud, ~200 Hz)"]
        SR["src/acquisition/serial_reader.py\n(Batch UART Capture)"]
        LS["src/acquisition/live_streamer.py\n(Background Thread + Deque Ring Buffer)"]
        SIM["src/utils/simulator.py\n(Offline Synthetic 6-Axis IMU + EMG)"]
        VAL["src/acquisition/validator.py\n(Packet Parser + Timing/Gap Auditor)"]
    end

    subgraph STORE["Provenance-Separated Storage"]
        FM["src/storage/file_manager.py\n(Collision-Safe CSV + .meta.json)"]
        RAW["data/raw/\n(RAW_* Hardware Recordings)"]
        SIMDATA["data/simulated/\n(SIM_* Simulated Recordings)"]
    end

    subgraph DSP["Signal Preprocessing Layer"]
        IMUP["src/preprocessing/imu_preprocessor.py\n(Zero-Phase Butterworth SOS 1.5-20 Hz)"]
        EMGP["src/preprocessing/emg_preprocessor.py\n(MyoWare Quality + 15 Hz LP + 1.5-20 Hz Mod)"]
    end

    subgraph FEAT["Aligned Feature Extraction Layer"]
        IMUF["src/features/imu_features.py\n(4 s / 50% Windows + Summed 3D Welch PSD)"]
        EMGF["src/features/emg_features.py\n(Aligned Windows + MAV/RMS/iEMG/WL + Mod PSD)"]
    end

    subgraph INTEL["Engineering Analysis & Fusion"]
        ANA["src/analysis/tremor_analyzer.py\n(Detection, Bands, Intensity, Trends, EMG Pattern)"]
        FUS["src/fusion/sensor_fusion.py\n(1-to-1 Sync, Signed 1st-PCA Lag, 6-State Fusion)"]
    end

    subgraph UI["Visualization, Reporting & Gated ML"]
        PLOTS["src/visualization/plots.py\n(5 Reusable Plotly Figure Builders)"]
        REP["src/visualization/report_generator.py\n(SIM_REPORT_ / RAW_REPORT_ .md + .json)"]
        DASH["dashboard/app.py + pages/0..5\n(Multipage Streamlit App + @st.cache_data)"]
        ML["src/ml/dataset_audit.py + trainer.py\n(Real-Data Gate + Subject-Wise LOSO/GroupKFold)"]
    end

    CFG --> ACQ
    CFG --> DSP
    CFG --> FEAT
    CFG --> INTEL
    CFG --> UI

    HW --> SR
    HW --> LS
    SR --> VAL
    LS --> VAL
    SIM --> VAL
    VAL --> FM
    FM --> RAW
    FM --> SIMDATA

    RAW --> IMUP
    SIMDATA --> IMUP
    RAW --> EMGP
    SIMDATA --> EMGP

    IMUP --> IMUF
    EMGP --> EMGF

    IMUF --> ANA
    EMGF --> ANA
    IMUF --> FUS
    EMGF --> FUS
    IMUP --> FUS
    EMGP --> FUS

    ANA --> PLOTS
    FUS --> PLOTS
    ANA --> REP
    FUS --> REP
    PLOTS --> DASH
    REP --> DASH
    LS --> DASH

    RAW --> ML
    ML --> DASH
```

---

## 2. Data & Signal-Processing Flowchart (IMU vs. MyoWare Envelope & Provenance)

```mermaid
flowchart LR
    subgraph SRC["Data Provenance Separation"]
        H["Hardware Capture\ndata/raw/RAW_*.csv\nis_simulated: false"]
        S["Simulated Verification\ndata/simulated/SIM_*.csv\nis_simulated: true"]
    end

    VAL["Validate Schema & Timestamps\nDerive actual fs_hz = 1000 / median(dt_ms)"]
    H --> VAL
    S --> VAL

    subgraph IMU_PATH["6-Axis IMU Branch (ax, ay, az, gx, gy, gz)"]
        I1["Linear Detrend & DC Removal\n(Strips ~1 g static gravity offset)"]
        I2["Zero-Phase Butterworth SOS\nOrder 4, 1.5-20.0 Hz (sosfiltfilt)"]
        I3["3D Euclidean Norms\naccel_mag_filt_g & gyro_mag_filt_dps\n(For time-domain intensity ONLY)"]
        I4["Signed Filtered Axes -> Summed 3D Welch PSD\nP_total(f) = Px(f) + Py(f) + Pz(f)\n(Orientation-invariant, NO 2x doubling)"]
        I5["Signed 1st-PCA Axis Projection (SVD)\n(Preserves phase & sign for coupling)"]
        I1 --> I2 --> I3
        I2 --> I4
        I2 --> I5
    end

    subgraph EMG_PATH["Optional MyoWare Envelope Branch (emg_v, 0-3.3 V)"]
        E0["Hardware Quality Audit\n(3.3 V saturation %, flatline std, 10th-pct baseline)"]
        E1["Zero-Phase Butterworth Low-Pass\n15.0 Hz SOS, Clamped >= 0 V\n(NO 20-450 Hz raw-EMG bandpass)"]
        E2["10th-Percentile Baseline Removal\n+ 95th-Pct Normalization\n(MAV, RMS, VAR, Peak, iEMG, WL)"]
        E3["Zero-Phase Butterworth Band-Pass\n1.5-20.0 Hz SOS (emg_v_tremor_mod)\n(Zero-mean AC bursts for Welch PSD & Lag)"]
        E0 --> E1 --> E2
        E0 --> E3
    end

    VAL --> I1
    VAL --> E0

    subgraph FUSION["Synchronized Windowed Analysis & Fusion (4.0 s, 50% Overlap)"]
        W["1-to-1 Aligned Sliding Windows\n(window_index, start_ms, end_ms)"]
        TA["Tremor Analyzer\n(Amplitude + Power Ratio + Entropy Gates,\n3-6 / 6-12 Hz Bands, Tonic vs. Rhythmic EMG)"]
        XC["Cross-Modal Coupling\n(Frequency Lock + Normalized Cross-Corr\nPositive lag = EMG leads IMU motion)"]
        OUT["6-State Engineering Verdict\n+ Plotly Dashboard + .md/.json Reports\n(Stamped SIMULATED when is_simulated=true)"]
    end

    I3 --> W
    I4 --> W
    E2 --> W
    E3 --> W
    W --> TA
    W --> XC
    I5 --> XC
    E3 --> XC
    TA --> OUT
    XC --> OUT
```

---

## 3. Module-by-Module Interface & Engineering Justification

### Configuration & Synthetic Ground Truth
- **`config/settings.yaml` & `src/utils/config_loader.py`**
  - *Inputs*: YAML configuration file.
  - *Outputs*: Validated config dictionary + `get_active_columns(config)`.
  - *Justification*: Centralizes all hardware parameters (`COM3`, `230400 baud`, `200 Hz`), filter cutoffs, window lengths, detection gates, and fusion thresholds while validating Nyquist safety ($0 < f_{\text{low}} < f_{\text{high}} < f_s / 2$) before any processing runs.
- **`src/utils/simulator.py`**
  - *Inputs*: Config, tremor frequency/amplitude, gravity offset, 0.3 Hz drift, 45 Hz noise, white noise, optional MyoWare envelope parameters.
  - *Outputs*: Validated `DataFrame` saved strictly via `save_session(..., data_source="simulated")`.
  - *Justification*: Provides known ground-truth waveforms so filter attenuation, zero-phase lag, rotation invariance, and electromechanical delay recovery can be verified objectively before hardware deployment.

### Acquisition, Validation & Storage
- **`src/acquisition/validator.py`**
  - *Inputs*: Raw CSV line (`parse_serial_line`) or sensor `DataFrame` (`validate_dataframe`).
  - *Outputs*: Parsed finite `dict[str, float]` or `ValidationReport`.
  - *Justification*: Enforces finite numeric parsing and derives actual $f_s = 1000 / \text{median}(\Delta t_{\text{ms}})$ directly from `timestamp_ms`, flagging dropped-packet gaps (`> 1.5 × expected_dt`) and rate drift rather than assuming nominal 200 Hz.
- **`src/storage/file_manager.py`**
  - *Inputs*: Sensor `DataFrame`, config, `session_name`, `data_source` (`"hardware"` or `"simulated"`).
  - *Outputs*: Collision-safe timestamped `.csv` + `.meta.json` sidecar in `data/raw/` (`RAW_`) or `data/simulated/` (`SIM_`).
  - *Justification*: Guarantees zero accidental file overwrites and embeds hardware configuration, provenance (`is_simulated`), and full `ValidationReport` alongside every recording.
- **`src/acquisition/serial_reader.py` & `src/acquisition/live_streamer.py`**
  - *Inputs*: Windows COM port, `230400 baud`, timeout, active schema (or real-time simulated mode for live testing).
  - *Outputs*: Resilient batch `DataFrame` (`SerialAcquisition`) or thread-safe rolling `deque` ring buffer + recording buffer (`LiveSerialStreamer`).
  - *Justification*: Isolates malformed UART lines without aborting sessions, recovers captured samples on mid-stream USB unplugs, and uses a Producer–Consumer background daemon thread so Streamlit's 4 Hz UI redraws never overflow the 200 Hz Windows serial buffer.

### Signal Preprocessing
- **`src/preprocessing/imu_preprocessor.py`**
  - *Inputs*: Raw 6-axis IMU `DataFrame` + timestamp-derived `fs_hz`.
  - *Outputs*: Enriched `DataFrame` with `<axis>_filt` (all 6 axes) and raw/filtered 3D vector norms (`accel_mag_*`, `gyro_mag_*`).
  - *Justification*: Order-4 Butterworth in Second-Order Sections (`sos`) applied via `sosfiltfilt` removes static 1 g gravity, 0.3 Hz posture drift, and 45 Hz noise with zero phase distortion and high numerical stability.
- **`src/preprocessing/emg_preprocessor.py`**
  - *Inputs*: DataFrame containing `emg_v` (`0.0–3.3 V` MyoWare envelope) + `fs_hz`.
  - *Outputs*: `(processed_df, EmgQualityReport)` adding `emg_v_smooth`, `emg_v_baseline_corrected`, `emg_v_norm`, and `emg_v_tremor_mod`.
  - *Justification*: Respects MyoWare's hardware rectification; flags 3.3 V rail clipping and detached/flatline electrodes; preserves 3–12 Hz burst modulation while matching the IMU filter's zero-phase response for Phase 8 lag analysis.

### Feature Extraction
- **`src/features/imu_features.py`**
  - *Inputs*: Preprocessed 6-axis IMU `DataFrame`, window duration (`4.0 s`), overlap (`50%`).
  - *Outputs*: Per-window 20-feature `DataFrame` (6 time + 4 spectral features for both accel and gyro) + session summary with frequency stability std.
  - *Justification*: Computes Summed 3D Welch PSD ($P_x + P_y + P_z$) on signed filtered axes (integrated via NumPy 2.1 `np.trapezoid`) so dominant frequency, tremor power ratio, and spectral entropy are strictly invariant to 3D sensor rotation and free of magnitude-rectification frequency doubling.
- **`src/features/emg_features.py`**
  - *Inputs*: Preprocessed EMG `DataFrame`, reusing `segment_windows` from `imu_features.py`.
  - *Outputs*: 1-to-1 aligned per-window EMG feature `DataFrame` (MAV, RMS, VAR, peak, iEMG, WL, optional tonic baseline, and 6 Welch modulation spectral features).
  - *Justification*: Selects only envelope-valid metrics (excluding raw-EMG ZC, SSC, and 20–450 Hz fatigue median frequency) while separating amplitude (`MAV`, `iEMG`) from burst oscillation (`VAR`, `WL`, `mod_tremor_power`).

### Engineering Tremor Analysis & Sensor Fusion
- **`src/analysis/tremor_analyzer.py`**
  - *Inputs*: Windowed IMU features + optional aligned EMG features.
  - *Outputs*: `SessionTremorReport` (detection + persistence, characterization + temporal slope/CV trend, engineering frequency sub-band, monotonic engineering intensity tier, 3-state EMG pattern classifier, and explicit non-diagnostic disclaimer).
  - *Justification*: Requiring both RMS amplitude above floor AND rhythmic spectral focus (high tremor power ratio, low spectral entropy) rejects broadband bumps/noise; checking EMG variance + modulation separates sustained isometric fists from rhythmic tremor bursts.
- **`src/fusion/sensor_fusion.py`**
  - *Inputs*: Aligned IMU & EMG feature tables + preprocessed signals.
  - *Outputs*: Unified `fused_features_df` (with coupling metrics) + `FusionSessionReport` comparing IMU-only vs. EMG-only vs. Fused verdicts across 6 engineering states.
  - *Justification*: Projects signed 3D IMU onto its 1st PCA axis (`svd_flip` sign convention) to measure normalized cross-correlation and electromechanical EMG lead (`emg_lead_ms > 0`), rejecting passive external vibrations and frequency-mismatched artifacts.

### Visualization, Streamlit Dashboard & Gated ML
- **`src/visualization/plots.py` & `src/visualization/report_generator.py`**: 5 interactive Plotly builders (`[SIMULATED DATA]` tagged) and collision-safe `SIM_REPORT_` / `RAW_REPORT_` `.md` + `.json` + `.html` exporters.
- **`dashboard/pipeline.py`, `ui_helpers.py`, `app.py`, `pages/0..5`**: Clean separation between cached DSP backend (`@st.cache_data`) and multipage UI, preserving non-mutating filter overrides and consistent provenance/disclaimer banners on every view.
- **`src/ml/dataset_audit.py` & `src/ml/trainer.py`**: Gates ML strictly on real multi-subject hardware recordings (`data/raw/`), ignores simulated data, and runs `LogisticRegression`, `SVC (RBF)`, and `RandomForestClassifier` inside `StandardScaler` pipelines under subject-wise `LeaveOneGroupOut` / `GroupKFold`.
