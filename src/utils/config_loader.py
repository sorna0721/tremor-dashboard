"""
Configuration loader and validator for the Tremor Monitoring System.

Reads project settings from config/settings.yaml, checks required fields,
and builds the active CSV column schema based on enabled sensors.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

# Configure a clean logger for this module
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Automatically locate the project root directory (tremor_project/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

REQUIRED_SECTIONS = (
    "project",
    "hardware",
    "serial",
    "schema",
    "paths",
    "preprocessing",
    "features",
    "analysis",
    "fusion",
)


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Optional custom path to a YAML file. Defaults to
            config/settings.yaml in the project root.

    Returns:
        A validated dictionary containing project settings.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If required sections or values are missing or invalid.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration file is empty or improperly formatted.")

    _validate_config(config)
    logger.info("Loaded configuration successfully from %s", path)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Verify that mandatory sections and basic engineering limits are valid."""
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    fs = config["hardware"].get("target_sampling_rate_hz", 0)
    if not isinstance(fs, (int, float)) or fs <= 0:
        raise ValueError(
            f"hardware.target_sampling_rate_hz must be a positive number, got {fs!r}"
        )

    baud = config["serial"].get("baud_rate", 0)
    if not isinstance(baud, int) or baud <= 0:
        raise ValueError(
            f"serial.baud_rate must be a positive integer, got {baud!r}"
        )

    _validate_preprocessing_config(config["preprocessing"], float(fs))
    _validate_features_config(config["features"], float(fs))
    _validate_analysis_config(config["analysis"], float(fs))
    _validate_fusion_config(config["fusion"])


def _validate_preprocessing_config(
    preprocessing_cfg: Any, target_fs_hz: float
) -> None:
    """Validate IMU preprocessing filter cutoffs and order against Nyquist."""
    if not isinstance(preprocessing_cfg, dict) or not isinstance(
        preprocessing_cfg.get("imu"), dict
    ):
        raise ValueError("preprocessing.imu section must be a mapping.")

    imu_cfg = preprocessing_cfg["imu"]
    low = imu_cfg.get("bandpass_low_hz")
    high = imu_cfg.get("bandpass_high_hz")
    order = imu_cfg.get("filter_order")
    detrend = imu_cfg.get("detrend_before_filter", True)

    if isinstance(low, bool) or not isinstance(low, (int, float)):
        raise ValueError(
            f"preprocessing.imu.bandpass_low_hz must be a number, got {low!r}"
        )
    if isinstance(high, bool) or not isinstance(high, (int, float)):
        raise ValueError(
            f"preprocessing.imu.bandpass_high_hz must be a number, got {high!r}"
        )

    nyquist_hz = target_fs_hz / 2.0
    if not (0.0 < float(low) < float(high) < nyquist_hz):
        raise ValueError(
            "preprocessing.imu cutoffs must satisfy "
            f"0 < bandpass_low_hz ({low}) < bandpass_high_hz ({high}) "
            f"< Nyquist ({nyquist_hz} Hz)."
        )

    if isinstance(order, bool) or not isinstance(order, int) or not (1 <= order <= 10):
        raise ValueError(
            f"preprocessing.imu.filter_order must be an integer between 1 and 10, got {order!r}"
        )

    if not isinstance(detrend, bool):
        raise ValueError(
            f"preprocessing.imu.detrend_before_filter must be a boolean, got {detrend!r}"
        )

    _validate_emg_preprocessing_config(preprocessing_cfg.get("emg"), nyquist_hz)


def _validate_emg_preprocessing_config(emg_cfg: Any, nyquist_hz: float) -> None:
    """Validate MyoWare EMG envelope preprocessing settings against ADC & Nyquist bounds."""
    if not isinstance(emg_cfg, dict):
        raise ValueError("preprocessing.emg section must be a mapping.")

    def _check_number(key: str) -> float:
        val = emg_cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"preprocessing.emg.{key} must be a number, got {val!r}")
        return float(val)

    adc_min = _check_number("adc_min_v")
    adc_max = _check_number("adc_max_v")
    sat_margin = _check_number("saturation_margin_v")
    smooth_cutoff = _check_number("envelope_smooth_cutoff_hz")
    mod_low = _check_number("tremor_mod_low_hz")
    mod_high = _check_number("tremor_mod_high_hz")
    baseline_pct = _check_number("baseline_percentile")
    flatline_std = _check_number("flatline_std_threshold_v")

    if adc_min >= adc_max:
        raise ValueError(
            f"preprocessing.emg.adc_min_v ({adc_min}) must be < adc_max_v ({adc_max})."
        )
    if not (0.0 <= sat_margin < (adc_max - adc_min) / 2.0):
        raise ValueError(
            f"preprocessing.emg.saturation_margin_v ({sat_margin}) must be in "
            f"[0, {(adc_max - adc_min) / 2.0})."
        )
    if not (0.0 < smooth_cutoff < nyquist_hz):
        raise ValueError(
            f"preprocessing.emg.envelope_smooth_cutoff_hz ({smooth_cutoff}) must be "
            f"strictly between 0 and Nyquist ({nyquist_hz} Hz)."
        )
    if not (0.0 < mod_low < mod_high < nyquist_hz):
        raise ValueError(
            "preprocessing.emg tremor modulation cutoffs must satisfy "
            f"0 < tremor_mod_low_hz ({mod_low}) < tremor_mod_high_hz ({mod_high}) "
            f"< Nyquist ({nyquist_hz} Hz)."
        )

    order = emg_cfg.get("filter_order")
    if isinstance(order, bool) or not isinstance(order, int) or not (1 <= order <= 10):
        raise ValueError(
            f"preprocessing.emg.filter_order must be an integer between 1 and 10, got {order!r}"
        )

    if not (0.0 <= baseline_pct < 100.0):
        raise ValueError(
            f"preprocessing.emg.baseline_percentile ({baseline_pct}) must be in [0, 100)."
        )

    if "normalization_percentile" in emg_cfg:
        norm_pct = _check_number("normalization_percentile")
        if not (baseline_pct < norm_pct <= 100.0):
            raise ValueError(
                f"preprocessing.emg.normalization_percentile ({norm_pct}) must be "
                f"in ({baseline_pct}, 100]."
            )

    if flatline_std < 0.0:
        raise ValueError(
            f"preprocessing.emg.flatline_std_threshold_v must be >= 0, got {flatline_std}"
        )


def _validate_features_config(features_cfg: Any, target_fs_hz: float) -> None:
    """Validate sliding-window and spectral band parameters for feature extraction."""
    if not isinstance(features_cfg, dict):
        raise ValueError("features section must be a mapping.")

    def _check_number(key: str) -> float:
        val = features_cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"features.{key} must be a number, got {val!r}")
        return float(val)

    window_sec = _check_number("window_sec")
    overlap_ratio = _check_number("overlap_ratio")
    tremor_low = _check_number("tremor_band_low_hz")
    tremor_high = _check_number("tremor_band_high_hz")
    analysis_low = _check_number("analysis_band_low_hz")
    analysis_high = _check_number("analysis_band_high_hz")

    if window_sec <= 0.0:
        raise ValueError(f"features.window_sec must be > 0, got {window_sec}")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(
            f"features.overlap_ratio must satisfy 0.0 <= overlap_ratio < 1.0, "
            f"got {overlap_ratio}"
        )

    nyquist_hz = target_fs_hz / 2.0
    if not (0.0 < analysis_low < analysis_high < nyquist_hz):
        raise ValueError(
            "features analysis band must satisfy "
            f"0 < analysis_band_low_hz ({analysis_low}) < "
            f"analysis_band_high_hz ({analysis_high}) < Nyquist ({nyquist_hz} Hz)."
        )
    if not (analysis_low <= tremor_low < tremor_high <= analysis_high):
        raise ValueError(
            "features tremor band must lie inside analysis band: "
            f"analysis_low ({analysis_low}) <= tremor_low ({tremor_low}) < "
            f"tremor_high ({tremor_high}) <= analysis_high ({analysis_high})."
        )


def _validate_analysis_config(analysis_cfg: Any, target_fs_hz: float) -> None:
    """Validate tremor detection, frequency sub-band, and intensity thresholds."""
    if not isinstance(analysis_cfg, dict):
        raise ValueError("analysis section must be a mapping.")

    for sub in ("detection", "frequency_bands", "intensity"):
        if not isinstance(analysis_cfg.get(sub), dict):
            raise ValueError(f"analysis.{sub} section must be a mapping.")

    def _num(section: dict[str, Any], name: str, path_prefix: str) -> float:
        val = section.get(name)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{path_prefix}.{name} must be a number, got {val!r}")
        return float(val)

    det = analysis_cfg["detection"]
    min_acc = _num(det, "min_accel_rms_g", "analysis.detection")
    min_gyro = _num(det, "min_gyro_rms_dps", "analysis.detection")
    min_ratio = _num(det, "min_tremor_power_ratio", "analysis.detection")
    max_ent = _num(det, "max_spectral_entropy", "analysis.detection")
    min_emg_mav = _num(det, "min_emg_mav_v", "analysis.detection")
    min_emg_ratio = _num(det, "min_emg_mod_power_ratio", "analysis.detection")
    min_emg_var = _num(det, "min_emg_var_v2", "analysis.detection")
    min_persist = _num(det, "min_session_persistence_ratio", "analysis.detection")

    if min_acc <= 0.0:
        raise ValueError(f"analysis.detection.min_accel_rms_g must be > 0, got {min_acc}")
    if min_gyro <= 0.0:
        raise ValueError(f"analysis.detection.min_gyro_rms_dps must be > 0, got {min_gyro}")
    if not (0.0 < min_ratio <= 1.0):
        raise ValueError(
            f"analysis.detection.min_tremor_power_ratio must be in (0, 1], got {min_ratio}"
        )
    if not (0.0 < max_ent <= 1.0):
        raise ValueError(
            f"analysis.detection.max_spectral_entropy must be in (0, 1], got {max_ent}"
        )
    if min_emg_mav <= 0.0:
        raise ValueError(f"analysis.detection.min_emg_mav_v must be > 0, got {min_emg_mav}")
    if not (0.0 < min_emg_ratio <= 1.0):
        raise ValueError(
            f"analysis.detection.min_emg_mod_power_ratio must be in (0, 1], got {min_emg_ratio}"
        )
    if min_emg_var < 0.0:
        raise ValueError(f"analysis.detection.min_emg_var_v2 must be >= 0, got {min_emg_var}")
    if not (0.0 < min_persist <= 1.0):
        raise ValueError(
            f"analysis.detection.min_session_persistence_ratio must be in (0, 1], got {min_persist}"
        )

    nyquist_hz = target_fs_hz / 2.0
    bands = analysis_cfg["frequency_bands"]
    for key in ("low_freq_band_hz", "high_freq_band_hz"):
        pair = bands.get(key)
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pair)
        ):
            raise ValueError(f"analysis.frequency_bands.{key} must be a [low, high] numeric pair.")
        lo, hi = float(pair[0]), float(pair[1])
        if not (0.0 < lo < hi < nyquist_hz):
            raise ValueError(
                f"analysis.frequency_bands.{key} ({pair}) must satisfy 0 < low < high < Nyquist ({nyquist_hz} Hz)."
            )

    low_band = [float(v) for v in bands["low_freq_band_hz"]]
    high_band = [float(v) for v in bands["high_freq_band_hz"]]
    if low_band[1] > high_band[0]:
        raise ValueError(
            f"analysis.frequency_bands low_freq_band_hz ({low_band}) must not overlap "
            f"past high_freq_band_hz ({high_band})."
        )

    inten = analysis_cfg["intensity"]
    acc_ref = _num(inten, "accel_reference_g", "analysis.intensity")
    gyro_ref = _num(inten, "gyro_reference_dps", "analysis.intensity")
    mild_t = _num(inten, "mild_threshold", "analysis.intensity")
    mod_t = _num(inten, "moderate_threshold", "analysis.intensity")
    high_t = _num(inten, "high_threshold", "analysis.intensity")

    if acc_ref <= 0.0 or gyro_ref <= 0.0:
        raise ValueError(
            "analysis.intensity accel_reference_g and gyro_reference_dps must be > 0."
        )
    if not (0.0 < mild_t < mod_t < high_t):
        raise ValueError(
            "analysis.intensity thresholds must satisfy "
            f"0 < mild ({mild_t}) < moderate ({mod_t}) < high ({high_t})."
        )


def _validate_fusion_config(fusion_cfg: Any) -> None:
    """Validate IMU + EMG sensor fusion coupling thresholds and reference modality."""
    if not isinstance(fusion_cfg, dict):
        raise ValueError("fusion section must be a mapping.")

    def _num(key: str) -> float:
        val = fusion_cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"fusion.{key} must be a number, got {val!r}")
        return float(val)

    max_mismatch = _num("max_freq_mismatch_hz")
    max_lag = _num("max_lag_ms")
    min_corr = _num("min_cross_corr")
    min_score = _num("min_coupling_score")
    ref_mod = fusion_cfg.get("imu_reference_modality")

    if max_mismatch <= 0.0:
        raise ValueError(
            f"fusion.max_freq_mismatch_hz must be > 0, got {max_mismatch}"
        )
    if max_lag <= 0.0:
        raise ValueError(f"fusion.max_lag_ms must be > 0, got {max_lag}")
    if not (0.0 < min_corr <= 1.0):
        raise ValueError(
            f"fusion.min_cross_corr must be in (0, 1], got {min_corr}"
        )
    if not (0.0 < min_score <= 1.0):
        raise ValueError(
            f"fusion.min_coupling_score must be in (0, 1], got {min_score}"
        )
    if ref_mod not in ("accel", "gyro"):
        raise ValueError(
            f"fusion.imu_reference_modality must be 'accel' or 'gyro', got {ref_mod!r}"
        )


def get_active_columns(config: dict[str, Any]) -> list[str]:
    """Return the ordered list of expected CSV columns for currently enabled sensors."""
    schema = config["schema"]
    hardware = config["hardware"]

    columns = [schema["timestamp_column"]]
    columns.extend(schema["required_imu_columns"])

    if hardware.get("magnetometer_enabled", False):
        columns.extend(schema["optional_mag_columns"])

    if hardware.get("emg_enabled", False):
        columns.extend(schema["optional_emg_columns"])

    return columns


if __name__ == "__main__":
    cfg = load_config()
    active_cols = get_active_columns(cfg)

    print("\n--- Tremor Project Configuration Summary ---")
    print(f"Project:       {cfg['project']['name']} (v{cfg['project']['version']})")
    print(f"IMU Sensor:    {cfg['hardware']['imu_model']}")
    print(f"EMG Enabled:   {cfg['hardware']['emg_enabled']}")
    print(
        f"Target Rate:   {cfg['hardware']['target_sampling_rate_hz']} Hz "
        f"(Verified: {cfg['hardware']['sampling_rate_verified']})"
    )
    print(f"Serial Config: {cfg['serial']['port']} @ {cfg['serial']['baud_rate']} baud")
    print(f"Active Schema: {', '.join(active_cols)}")