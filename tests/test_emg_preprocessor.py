"""Unit tests for src.preprocessing.emg_preprocessor and EMG config validation."""

import copy

import numpy as np
import pytest

from src.preprocessing.emg_preprocessor import (
    assess_emg_quality,
    design_butterworth_lowpass_sos,
    extract_emg_tremor_modulation,
    normalize_emg_envelope,
    plot_emg_preprocessing_comparison,
    preprocess_emg_dataframe,
    remove_emg_baseline,
    smooth_emg_envelope,
)
from src.preprocessing.imu_preprocessor import measure_frequency_amplitude
from src.utils.config_loader import _validate_config, load_config
from src.utils.simulator import generate_synthetic_data


@pytest.fixture
def project_config():
    return load_config()


def test_config_loader_validates_emg_preprocessing_section(project_config):
    emg_cfg = project_config["preprocessing"]["emg"]
    assert emg_cfg["adc_min_v"] == 0.0
    assert emg_cfg["adc_max_v"] == 3.3
    assert emg_cfg["envelope_smooth_cutoff_hz"] == 15.0
    assert emg_cfg["tremor_mod_low_hz"] == 1.5
    assert emg_cfg["tremor_mod_high_hz"] == 20.0
    assert emg_cfg["filter_order"] == 4
    assert emg_cfg["baseline_percentile"] == 10.0

    # Invalid ADC bounds
    bad_adc = copy.deepcopy(project_config)
    bad_adc["preprocessing"]["emg"]["adc_min_v"] = 3.5
    with pytest.raises(ValueError, match="adc_min_v"):
        _validate_config(bad_adc)

    # Invalid low-pass cutoff >= Nyquist
    bad_lp = copy.deepcopy(project_config)
    bad_lp["preprocessing"]["emg"]["envelope_smooth_cutoff_hz"] = 100.0
    with pytest.raises(ValueError, match="Nyquist"):
        _validate_config(bad_lp)

    # Invalid modulation band-pass cutoffs (low >= high)
    bad_bp = copy.deepcopy(project_config)
    bad_bp["preprocessing"]["emg"]["tremor_mod_low_hz"] = 25.0
    with pytest.raises(ValueError, match="tremor_mod_low_hz"):
        _validate_config(bad_bp)

    # Invalid filter order
    bad_order = copy.deepcopy(project_config)
    bad_order["preprocessing"]["emg"]["filter_order"] = 12
    with pytest.raises(ValueError, match="filter_order"):
        _validate_config(bad_order)


def test_smoothing_and_modulation_remove_hf_noise_with_zero_phase_at_6hz():
    fs_hz = 200.0
    t = np.arange(0.0, 10.0, 1.0 / fs_hz)

    pure_6hz_ac = 0.25 * np.sin(2.0 * np.pi * 6.0 * t + 0.2)
    clean_envelope = 0.35 + (0.25 + pure_6hz_ac)  # Non-negative [0.35, 0.85] V
    hf_noise = 0.12 * np.sin(2.0 * np.pi * 50.0 * t)
    noisy_envelope = np.clip(clean_envelope + hf_noise, 0.0, 3.3)

    smoothed = smooth_emg_envelope(
        noisy_envelope, fs_hz=fs_hz, cutoff_hz=15.0, order=4, adc_min_v=0.0, adc_max_v=3.3
    )
    tremor_mod = extract_emg_tremor_modulation(
        noisy_envelope, fs_hz=fs_hz, lowcut_hz=1.5, highcut_hz=20.0, order=4
    )

    # Smoothed envelope stays strictly non-negative
    assert np.all(smoothed >= 0.0)
    assert np.all(smoothed <= 3.3)

    # 50 Hz high-frequency noise strongly attenuated (> 95%)
    raw_50 = measure_frequency_amplitude(noisy_envelope, fs_hz, 50.0)
    smooth_50 = measure_frequency_amplitude(smoothed, fs_hz, 50.0)
    mod_50 = measure_frequency_amplitude(tremor_mod, fs_hz, 50.0)
    assert smooth_50 < raw_50 * 0.05
    assert mod_50 < raw_50 * 0.05

    # 6.0 Hz modulation amplitude preserved within 5%
    raw_6 = measure_frequency_amplitude(noisy_envelope, fs_hz, 6.0)
    smooth_6 = measure_frequency_amplitude(smoothed, fs_hz, 6.0)
    mod_6 = measure_frequency_amplitude(tremor_mod, fs_hz, 6.0)
    assert smooth_6 == pytest.approx(raw_6, rel=0.05)
    assert mod_6 == pytest.approx(raw_6, rel=0.05)

    # Zero-phase verification: 0-sample cross-correlation lag in interior window
    ref_mid = pure_6hz_ac[200:-200]
    mod_mid = tremor_mod[200:-200]
    corr = np.correlate(mod_mid, ref_mid, mode="full")
    lags = np.arange(-len(ref_mid) + 1, len(ref_mid))
    assert int(lags[int(np.argmax(corr))]) == 0
    assert float(np.corrcoef(ref_mid, mod_mid)[0, 1]) > 0.999


def test_baseline_correction_and_robust_normalization():
    fs_hz = 200.0
    t = np.arange(0.0, 6.0, 1.0 / fs_hz)
    tonic_baseline = 0.60
    bursts = 0.40 * 0.5 * (1.0 + np.sin(2.0 * np.pi * 6.0 * t))
    envelope = tonic_baseline + bursts

    corrected = remove_emg_baseline(envelope, baseline_percentile=10.0)
    assert np.all(corrected >= 0.0)
    assert float(np.percentile(corrected, 10.0)) == pytest.approx(0.0, abs=1e-6)
    # Burst peak height (~0.40 V above baseline) should remain prominent
    assert corrected.max() == pytest.approx(0.40, abs=0.04)

    # Robust 95th percentile normalization resists a single giant artifact spike
    with_spike = corrected.copy()
    with_spike[50] = 5.0
    normalized = normalize_emg_envelope(with_spike, percentile=95.0)
    assert np.all(normalized >= 0.0)
    assert np.all(normalized <= 1.0)
    assert float(np.median(normalized)) > 0.3  # Normal bursts not crushed by spike

    # Flatline normalization must return zeros safely without NaN/Inf
    flat_norm = normalize_emg_envelope(np.zeros(200), percentile=95.0)
    assert np.all(flat_norm == 0.0)
    assert np.all(np.isfinite(flat_norm))


def test_assess_emg_quality_flags_saturation_and_flatline(project_config):
    # 1) Clean realistic MyoWare envelope
    clean_df = generate_synthetic_data(
        config=project_config,
        duration_sec=5.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        emg_baseline_v=0.25,
        emg_tremor_amp_v=0.45,
        seed=7,
    )
    clean_report = assess_emg_quality(clean_df["emg_v"], project_config)
    assert clean_report.is_usable is True
    assert clean_report.is_saturated is False
    assert clean_report.is_flatline is False
    assert clean_report.high_rail_saturation_pct == 0.0
    assert clean_report.warnings == []

    # 2) ADC high-rail saturation (gain too high, clipped at 3.3 V)
    t = np.arange(0.0, 5.0, 1.0 / 200.0)
    saturated = np.clip(2.8 + 1.2 * np.sin(2.0 * np.pi * 6.0 * t), 0.0, 3.3)
    sat_report = assess_emg_quality(saturated, project_config)
    assert sat_report.is_saturated is True
    assert sat_report.high_rail_saturation_pct > 20.0
    assert sat_report.is_usable is False
    assert any("saturation" in w.lower() for w in sat_report.warnings)

    # 3) Flatline / detached electrode (near-zero variance)
    flatline = np.full(1000, 0.01) + np.random.default_rng(0).normal(0.0, 0.0005, 1000)
    flat_report = assess_emg_quality(flatline, project_config)
    assert flat_report.is_flatline is True
    assert flat_report.is_usable is False
    assert any("flatline" in w.lower() for w in flat_report.warnings)


def test_preprocess_emg_dataframe_derives_fs_and_preserves_input(project_config):
    # Use a 100 Hz stream (not 200 Hz) to verify timestamp-derived fs_hz
    df_100hz = generate_synthetic_data(
        config=project_config,
        duration_sec=8.0,
        fs_hz=100.0,
        tremor_freq_hz=6.0,
        high_freq_noise_hz=35.0,
        include_emg=True,
        seed=15,
    )
    original_cols = list(df_100hz.columns)

    processed_df, quality = preprocess_emg_dataframe(df_100hz, project_config)

    # Input DataFrame must not be mutated
    assert list(df_100hz.columns) == original_cols
    assert quality.is_usable is True
    assert processed_df.attrs["emg_preprocessing"]["fs_hz"] == pytest.approx(100.0, abs=0.01)

    for col in (
        "emg_v_smooth",
        "emg_v_baseline_corrected",
        "emg_v_norm",
        "emg_v_tremor_mod",
    ):
        assert col in processed_df.columns

    assert np.all(processed_df["emg_v_smooth"] >= 0.0)
    assert np.all(processed_df["emg_v_baseline_corrected"] >= 0.0)
    assert np.all((processed_df["emg_v_norm"] >= 0.0) & (processed_df["emg_v_norm"] <= 1.0))

    # Modulation FFT peaks cleanly at 6.0 Hz
    mod = processed_df["emg_v_tremor_mod"].to_numpy(dtype=float)
    freqs = np.fft.rfftfreq(len(mod), d=1.0 / 100.0)
    spec = np.abs(np.fft.rfft(mod))
    spec[0] = 0.0
    assert freqs[int(np.argmax(spec))] == pytest.approx(6.0, abs=0.2)


def test_missing_emg_column_and_invalid_cutoffs_raise_value_error(project_config):
    imu_only_df = generate_synthetic_data(
        config=project_config, duration_sec=3.0, include_emg=False, seed=1
    )
    with pytest.raises(ValueError, match="emg_v"):
        preprocess_emg_dataframe(imu_only_df, project_config)

    with pytest.raises(ValueError, match="Nyquist"):
        design_butterworth_lowpass_sos(cutoff_hz=100.0, fs_hz=200.0)

    with pytest.raises(ValueError, match="cutoff_hz"):
        design_butterworth_lowpass_sos(cutoff_hz=0.0, fs_hz=200.0)

    with pytest.raises(ValueError, match="too short"):
        smooth_emg_envelope(np.ones(8), fs_hz=200.0, cutoff_hz=15.0)

    with pytest.raises(ValueError, match="NaN"):
        bad = np.ones(100)
        bad[5] = np.nan
        assess_emg_quality(bad, project_config)


def test_plot_emg_preprocessing_comparison_writes_png(tmp_path, project_config):
    df = generate_synthetic_data(
        config=project_config,
        duration_sec=5.0,
        tremor_freq_hz=6.0,
        include_emg=True,
        seed=9,
    )
    processed_df, quality = preprocess_emg_dataframe(df, project_config)
    out_file = plot_emg_preprocessing_comparison(
        processed_df,
        quality,
        output_path=tmp_path / "SIM_emg_test.png",
        config=project_config,
        is_simulated=True,
    )
    assert out_file.exists()
    assert out_file.stat().st_size > 10_000
