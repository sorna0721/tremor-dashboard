# Viva Defense & Engineering Review Guide

This guide prepares you to present and defend the **Tremor Monitoring & Analysis System** clearly, concisely, and with strong biomedical and signal-processing rigor.

---

## 1. Two-Minute Executive Summary (Viva Pitch)

> "Our project is a modular Python engineering prototype for acquiring, analyzing, and visualizing hand-tremor signals from an ESP32 connected to a 6-axis IMU (MPU9250/ICM-20948) and an optional MyoWare surface EMG envelope sensor.
>
> Rather than treating sensor data as a black box, we designed the software around hardware and biomedical ground truth. First, all parameters live in a validated YAML configuration, and every session derives its true sampling rate directly from ESP32 millisecond timestamps while strictly separating simulated verification files (`SIM_`) from hardware captures (`RAW_`). Second, for IMU preprocessing we use a zero-phase order-4 Butterworth band-pass filter (`1.5–20 Hz`) in second-order sections to eliminate static 1 g gravity, 0.3 Hz posture drift, and 45 Hz noise with zero phase lag—achieving over 48 dB rejection of drift/noise while preserving 6 Hz tremor at 0.00 dB. For MyoWare EMG, because the board outputs a hardware-rectified 0–3.3 V envelope rather than raw bipolar EMG, we intentionally avoid raw 20–450 Hz filtering and instead audit rail saturation/flatlines, apply 15 Hz zero-phase smoothing, subtract a 10th-percentile resting baseline, and extract 1.5–20 Hz burst modulation.
>
> For feature extraction, we avoid running FFTs on 3D vector magnitude—which causes 2× frequency doubling—and instead compute an orientation-invariant Summed 3D Welch PSD ($P_x + P_y + P_z$). Our tremor analyzer requires both amplitude above floor and rhythmic spectral concentration (high power ratio and low entropy), rejecting broadband noise and separating sustained isometric fists from rhythmic bursts. At the sensor-fusion layer, we correlate the signed 1st-PCA IMU axis with EMG modulation to measure frequency lock and physiological electromechanical EMG lead (+20 to +50 ms), separating confirmed neuro-mechanical tremor from passive external vibration or restrained-limb bursts.
>
> Finally, everything is wired into a 6-page interactive Streamlit dashboard—including a multithreaded 200 Hz live-monitoring page—and a strictly gated machine-learning audit that refuses to train on simulated or single-subject data, enforcing subject-wise cross-validation inside `StandardScaler` pipelines once real multi-subject hardware data is collected. The entire 15-module codebase is verified by 86 automated `pytest` unit tests, and is strictly framed as an engineering monitoring prototype—not a medical diagnostic device."

---

## 2. Core Engineering Formulas Quick Reference

| Concept | Formula | Key Engineering Note |
| :--- | :--- | :--- |
| **UART Throughput (8N1)** | $B_{\max} = \frac{\text{baud}}{10}\text{ bytes/s}$ | At `230400 baud`: `23,040 B/s` vs. `~55 B × 200 Hz ≈ 11,000 B/s` (~2× safety headroom). |
| **Derived Sampling Rate** | $f_s = \frac{1000}{\text{median}(\Delta t_{\text{ms}})}$ | Computed over positive `timestamp_ms` deltas; never blindly assumes nominal 200 Hz. |
| **Nyquist Limit** | $f_{\text{Nyquist}} = \frac{f_s}{2}$ | At 200 Hz, $f_{\text{Nyquist}} = 100\text{ Hz}$; all filter cutoffs & analysis bands strictly satisfy $f < f_s / 2$. |
| **Zero-Phase Filtering (`sosfiltfilt`)** | $H_{\text{eff}}(f) = \|H(f)\|^2,\; \angle H_{\text{eff}}(f) = 0$ | Forward + backward SOS pass cancels phase shift (0-sample lag) and doubles effective roll-off (8th-order magnitude from order-4 Butterworth). |
| **3D Euclidean Norm & Rotation Invariance** | $\|R\mathbf{v}\|_2^2 = \mathbf{v}^T R^T R \mathbf{v} = x^2 + y^2 + z^2$ | Orthogonal 3D rotations preserve 3D RMS, energy, and Summed 3D PSD; they do **not** preserve $L_1$ SMA or single-axis peak-to-peak. |
| **Summed 3D Welch PSD** | $P_{\text{total}}(f) = P_x(f) + P_y(f) + P_z(f)$ | Orientation-invariant 3D spectrum without full-wave rectification frequency doubling. |
| **Tremor Power Ratio** | $R_{\text{tremor}} = \frac{\int_{3}^{12} P(f)\,df}{\int_{1.5}^{20} P(f)\,df} \in [0, 1]$ | Integrated via `np.trapezoid`; `~1.0` for periodic tremor vs. `~0.5` for flat noise. |
| **Normalized Spectral Entropy** | $H_{\text{norm}} = -\frac{1}{\ln M}\sum_{k=1}^{M} p_k \ln p_k \in [0, 1]$ | Low (`~0.25`) for a narrow rhythmic peak; high (`~0.95+`) for broadband random motion. |
| **Normalized Cross-Correlation Lag** | $r[k] = \frac{\sum_n \text{imu}[n+k]\,\text{emg}[n]}{\sqrt{\sum \text{imu}^2 \sum \text{emg}^2}},\; \tau = \frac{1000k}{f_s}\text{ ms}$ | Positive $\tau$ (`emg_lead_ms > 0`) means EMG bursts precede mechanical IMU acceleration (electromechanical delay). |
| **Engineering Intensity Score** | $S_{\text{eng}} = \frac{1}{2}\left(\frac{\text{RMS}_{\text{accel}}}{0.25\text{ g}} + \frac{\text{RMS}_{\text{gyro}}}{40.0\text{ deg/s}}\right)$ | Continuous, strictly monotonic relative engineering index (not clinical UPDRS/TETRAS). |

---

## 3. Top 12 Likely Viva Questions & Model Answers

### Q1. Why didn't you apply standard raw-EMG 20–450 Hz band-pass filtering and software rectification?
**Answer:** The MyoWare 1.0/2.0 sensor outputs an analog **hardware-rectified envelope** (`0–3.3 V`), not raw bipolar motor-unit action potentials. Tremor-related muscle recruitment appears in this envelope as low-frequency `3–12 Hz` burst modulation. Applying a `20–450 Hz` band-pass filter would completely erase the `3–12 Hz` tremor rhythm (and 450 Hz exceeds our 100 Hz Nyquist limit at 200 Hz sampling). Double software rectification is redundant on a non-negative signal—or destructive if applied after DC removal, where it doubles frequency. For the same reason, we excluded raw-EMG Zero Crossings (ZC), Slope Sign Changes (SSC), and 20–450 Hz fatigue median frequency.

### Q2. Why did you choose 230400 baud instead of the standard 115200 baud for ESP32 serial streaming?
**Answer:** Under 8N1 UART framing (10 bits/byte), 115200 baud provides `11,520 bytes/s`. Streaming 7–8 ASCII CSV columns (~55–65 bytes/line including `\r\n`) at 200 Hz requires `11,000–13,000 bytes/s`, saturating 115200 baud and causing dropped packets during OS jitter. Switching to `230400 baud` (`23,040 bytes/s`) provides ~2× bandwidth headroom while staying well within ESP32 USB-UART bridge stability.

### Q3. Why do you derive the sampling rate from `timestamp_ms` instead of assuming 200 Hz?
**Answer:** Microcontroller loop delays, I2C IMU read latency, and serial print overhead can cause the true sampling interval to drift from `5.0 ms` (e.g., 185 Hz instead of 200 Hz). Because digital filter cutoffs (Butterworth `fs`) and FFT/Welch frequency bins scale directly with $f_s$, hardcoding 200 Hz would shift all measured tremor frequencies proportionally. Deriving $f_s = 1000 / \text{median}(\Delta t_{\text{ms}})$ directly from ESP32 timestamps keeps filter cutoffs and frequency estimates accurate even if hardware timing drifts.

### Q4. Why did you use `scipy.signal.butter(..., output="sos")` with `sosfiltfilt` instead of `(b, a)` with `lfilter`?
**Answer:** Two reasons:
1. **Zero phase distortion**: A causal one-pass filter (`lfilter`) introduces frequency-dependent phase delay that distorts waveform timing and corrupts IMU–EMG electromechanical lag estimates. `sosfiltfilt` filters forward and backward, yielding exact zero phase shift (verified at 0-sample lag in `test_imu_preprocessor.py`).
2. **Numerical stability**: At low normalized cutoffs ($1.5 / 100 = 0.015$), high-order `(b, a)` transfer-function polynomials suffer floating-point pole drift, whereas cascaded Second-Order Sections (`sos`) remain numerically stable.

### Q5. Why must you NOT run an FFT or cross-correlation directly on `accel_mag_filt_g` ($\sqrt{a_x^2 + a_y^2 + a_z^2}$)?
**Answer:** Because the filtered axes are zero-mean signed oscillations ($\sin(\omega t)$), taking the Euclidean norm $\sqrt{a_x^2 + a_y^2 + a_z^2}$ acts like a full-wave rectifier, folding negative half-cycles upward into positive lobes. For a 6.0 Hz tremor, `accel_mag_filt_g` oscillates at **12.0 Hz** (2× frequency doubling), causing an FFT to report double the true frequency and causing cross-correlation against a 6.0 Hz EMG burst to collapse toward `~0.0` (since 6 Hz and 12 Hz are orthogonal). We solve this by using **Summed 3D Welch PSD** ($P_x + P_y + P_z$) for spectra and **signed 1st-PCA projection** for cross-correlation.

### Q6. Which IMU features are rotation-invariant and which are not?
**Answer:** Features built on the $L_2$ Euclidean norm and squared Fourier magnitudes—`accel_rms_g`, `accel_peak_g`, `accel_energy_g2`, `accel_dom_freq_hz`, `accel_tremor_power_g2`, `accel_tremor_power_ratio`, and `accel_spectral_entropy` (and gyro equivalents)—are mathematically invariant under any 3D orthogonal sensor rotation ($R^T R = I$), verified to `1e-9` at 45° in our unit tests. By contrast, `accel_sma_g` uses the $L_1$ norm ($|x|+|y|+|z|$), which inflates by $\sqrt{2}$ (+41.4%) at 45°, and `accel_p2p_max_axis_g` projects onto a single axis, dropping by $1/\sqrt{2}$ (-29.3%) at 45°.

### Q7. How does your system distinguish a sustained voluntary isometric fist from rhythmic tremor bursts?
**Answer:** During a steady isometric fist (e.g., constant `+1.0 V` above baseline), amplitude features (`emg_mav_v` and `emg_iemg_vs`) are high, but oscillation features (`emg_var_v2`, `emg_wl_v`, and `emg_mod_tremor_power_v2`) remain near zero and spectral entropy stays high. Our analyzer requires BOTH elevated activation AND rhythmic 3–12 Hz oscillation (`emg_var_v2 >= 0.005`, `emg_mod_tremor_power_ratio >= 0.60`, `entropy <= 0.75`) to label `"rhythmic_tremor_bursts"`, classifying steady holds accurately as `"sustained_tonic_contraction"`.

### Q8. Why is a brief 2–3 second relaxed calibration segment important at the start of EMG recordings?
**Answer:** Our within-session resting baseline estimator uses the **10th percentile** of `emg_v_smooth`. In a 12-second recording, the 10th percentile corresponds to the quietest 1.2 seconds. If a subject starts relaxed for 1.5–3 seconds before clenching a sustained fist, the 10th percentile accurately captures resting tone (~0.25 V). Without a relaxed segment, a 100%-sustained fist would make the 10th percentile equal the contraction voltage itself, subtracting away the contraction and misclassifying it as resting baseline.

### Q9. What happens if the MyoWare gain potentiometer is set too high and clips at the 3.3 V ESP32 ADC rail?
**Answer:** Flat-topping smooth 6 Hz bursts at `3.3 V` turns them into trapezoidal/square-like waveforms, injecting artificial higher-order harmonics (`12 Hz, 18 Hz, 24 Hz...`) into the PSD. That leaks power out of the 3–12 Hz band, lowers tremor power ratio, inflates spectral entropy, and underestimates peak RMS amplitude. Our `assess_emg_quality()` module detects samples `>= 3.25 V`, warns the user to turn the MyoWare gain potentiometer counter-clockwise, and marks heavy clipping (`>= 5%`) as `is_usable = False`.

### Q10. How does IMU + EMG sensor fusion improve reliability over using IMU alone, and what are its limitations?
**Answer:**
- **Strengths**: IMU-only systems can be fooled by passive external vibrations (e.g., resting on a vibrating table or vehicle); fusion flags `"mechanical_motion_without_emg_bursts"` because no frequency-locked muscle bursts accompany the motion. Conversely, if a limb is physically restrained, fusion still catches `"emg_bursts_without_imu_motion"`, and uncoupled artifacts (e.g., 4 Hz limb sway + 9 Hz EMG) are rejected as `"uncoupled_imu_and_emg_activity"`.
- **Limitations**: Single-channel surface EMG only monitors one superficial muscle group (poor electrode placement or deep-muscle tremor can miss bursts), requires solid skin preparation/reference placement, and assumes shared ESP32 timestamp synchronization.

### Q11. Why does the Live Monitoring Streamlit page use a background `threading.Thread` and `collections.deque` ring buffer instead of calling `serial.readline()` in a loop?
**Answer:** Streamlit reruns the Python script top-to-bottom on every widget click, and redrawing Plotly charts takes 50–200 ms. At 200 Hz, the ESP32 emits a new packet every 5 ms—calling `readline()` inside a Streamlit loop would freeze Stop buttons and overflow the Windows UART buffer. Our Producer–Consumer design drains the COM port continuously in a daemon `threading.Thread` into a `Lock`-guarded bounded `deque` (plus separate recording buffer) stored in `st.session_state`, while `@st.fragment(run_every=0.25)` snapshots the latest window at 4 Hz without blocking serial I/O.

### Q12. Why did you gate machine learning instead of training a classifier on simulated data, and why must you never claim Parkinson's diagnosis?
**Answer:**
1. **Why ML is gated**: Training a model on our own synthetic sine-based simulator would only learn the simulator's clean equations—not real human tremor variability—and random window-level splits on few subjects suffer from both **temporal overlap leakage** (50% overlapping windows share 2 s of identical samples) and **subject-identity leakage** (memorizing individual biomechanics). Therefore, `audit_ml_dataset()` blocks ML training until `data/raw/` contains real, valid, labeled recordings from at least 5 distinct subjects (`>= 5` sessions and `>= 20` windows per class), and `evaluate_models_subject_wise()` enforces `LeaveOneGroupOut` / `GroupKFold` grouped strictly by `subject_id` inside `StandardScaler` pipelines (preventing fold-to-fold scaling leakage).
2. **Why non-diagnostic framing**: Parkinson's disease diagnosis is a clinical neurological determination based on comprehensive examination (bradykinesia, rigidity, clinical history, imaging)—not just hand oscillation frequency (many benign or essential tremors overlap in frequency). Framing this system honestly as an **engineering monitoring and signal-analysis prototype** demonstrates mature biomedical engineering ethics and scientific integrity.
