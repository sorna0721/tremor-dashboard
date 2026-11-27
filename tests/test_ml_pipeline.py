"""Unit tests for src.ml.dataset_audit, src.ml.trainer, and 5_ML_Analysis.py."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.ml.dataset_audit import audit_ml_dataset
from src.ml.trainer import (
    DEFAULT_IMU_ML_FEATURES,
    ModelEvaluationResult,
    build_simulated_smoke_test_dataset,
    evaluate_models_subject_wise,
)
from src.utils.config_loader import PROJECT_ROOT, load_config


@pytest.fixture
def project_config():
    return load_config()


def _write_mock_recording_pair(
    directory: Path,
    stem: str,
    *,
    is_simulated: bool,
    is_valid: bool = True,
    subject_id: str | None = None,
    label: str | None = None,
    num_samples: int = 2400,
    estimated_fs_hz: float = 200.0,
) -> None:
    """Create a minimal CSV + .meta.json pair for dataset audit tests."""
    csv_path = directory / f"{stem}.csv"
    csv_path.write_text("timestamp_ms,ax_g\n0,0.0\n5,0.0\n", encoding="utf-8")

    meta: dict = {
        "session_name": stem,
        "data_source": "simulated" if is_simulated else "hardware",
        "is_simulated": is_simulated,
        "validation": {
            "is_valid": is_valid,
            "num_samples": num_samples,
            "estimated_fs_hz": estimated_fs_hz,
        },
    }
    if subject_id is not None:
        meta["subject_id"] = subject_id
    if label is not None:
        meta["label"] = label

    csv_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def test_audit_ml_dataset_empty_and_simulated_only_are_not_ready(tmp_path, project_config):
    # 1) Empty directory
    empty_audit = audit_ml_dataset(tmp_path, config=project_config)
    assert empty_audit.is_ready_for_ml is False
    assert empty_audit.labeled_real_recordings == 0
    assert empty_audit.unique_subjects == 0
    assert len(empty_audit.blocking_reasons) >= 1

    # 2) Simulated-only files placed inside raw_data_dir must be strictly ignored
    for idx in range(6):
        _write_mock_recording_pair(
            tmp_path,
            f"SIM_20261127_00000{idx}_fake_tremor",
            is_simulated=True,
            subject_id=f"SUBJ_{idx:02d}",
            label="tremor" if idx % 2 == 0 else "non_tremor",
        )

    sim_audit = audit_ml_dataset(tmp_path, config=project_config)
    assert sim_audit.is_ready_for_ml is False
    assert sim_audit.ignored_simulated_files == 6
    assert sim_audit.valid_real_recordings == 0
    assert sim_audit.labeled_real_recordings == 0
    assert sim_audit.unique_subjects == 0


def test_audit_ml_dataset_ready_with_sufficient_real_multi_subject_data(
    tmp_path, project_config
):
    # 5 real subjects x 2 classes (12 s = 2400 samples @ 200 Hz -> 5 windows each = 25/class)
    for subj_idx in range(1, 6):
        subj = f"SUBJ_{subj_idx:02d}"
        _write_mock_recording_pair(
            tmp_path,
            f"RAW_20261127_1000{subj_idx:02d}_{subj}_tremor",
            is_simulated=False,
            subject_id=subj,
            label="tremor",
            num_samples=2400,
        )
        _write_mock_recording_pair(
            tmp_path,
            f"RAW_20261127_1001{subj_idx:02d}_{subj}_rest",
            is_simulated=False,
            subject_id=subj,
            label="non_tremor",
            num_samples=2400,
        )

    ready_audit = audit_ml_dataset(
        tmp_path,
        config=project_config,
        min_subjects=5,
        min_sessions_per_class=5,
        min_windows_per_class=20,
    )
    assert ready_audit.is_ready_for_ml is True
    assert ready_audit.blocking_reasons == []
    assert ready_audit.valid_real_recordings == 10
    assert ready_audit.labeled_real_recordings == 10
    assert ready_audit.unique_subjects == 5
    assert ready_audit.sessions_per_class == {"non_tremor": 5, "tremor": 5}
    assert ready_audit.estimated_windows_per_class == {"non_tremor": 25, "tremor": 25}
    assert "LeaveOneGroupOut" in ready_audit.recommended_cv_strategy

    # Raising min_subjects above 5 must gate training cleanly
    strict_audit = audit_ml_dataset(tmp_path, config=project_config, min_subjects=8)
    assert strict_audit.is_ready_for_ml is False
    assert any("subjects" in r.lower() for r in strict_audit.blocking_reasons)


def test_evaluate_models_rejects_simulated_by_default_and_single_subject(project_config):
    smoke_df = build_simulated_smoke_test_dataset(
        config=project_config, num_subjects=3, duration_sec=8.0, seed=42
    )

    # 1) Refuses simulated data unless allow_simulated_smoke_test=True
    with pytest.raises(ValueError, match="Refusing to train or evaluate ML models on simulated data"):
        evaluate_models_subject_wise(
            features_df=smoke_df,
            feature_cols=DEFAULT_IMU_ML_FEATURES,
            is_simulated=True,
            allow_simulated_smoke_test=False,
        )

    # 2) Refuses single-subject dataset (prevents subject-identity leakage)
    single_subj = smoke_df[smoke_df["subject_id"] == "SIM_SUBJ_01"].copy()
    with pytest.raises(ValueError, match="at least 2 unique subjects"):
        evaluate_models_subject_wise(
            features_df=single_subj,
            feature_cols=DEFAULT_IMU_ML_FEATURES,
            is_simulated=True,
            allow_simulated_smoke_test=True,
        )

    # 3) Refuses single-class dataset
    single_class = smoke_df[smoke_df["label"] == "tremor"].copy()
    with pytest.raises(ValueError, match="at least 2 distinct classes"):
        evaluate_models_subject_wise(
            features_df=single_class,
            feature_cols=DEFAULT_IMU_ML_FEATURES,
            is_simulated=True,
            allow_simulated_smoke_test=True,
        )


def test_evaluate_models_subject_wise_smoke_test_runs_with_valid_metrics(project_config):
    smoke_df = build_simulated_smoke_test_dataset(
        config=project_config, num_subjects=4, duration_sec=8.0, seed=7
    )

    results = evaluate_models_subject_wise(
        features_df=smoke_df,
        feature_cols=DEFAULT_IMU_ML_FEATURES,
        label_col="label",
        subject_col="subject_id",
        is_simulated=True,
        allow_simulated_smoke_test=True,
    )

    assert len(results) == 3
    model_names = [r.model_name for r in results]
    assert model_names == ["LogisticRegression", "SVC (RBF)", "RandomForestClassifier"]

    for res in results:
        assert isinstance(res, ModelEvaluationResult)
        assert res.is_simulated_smoke_test is True
        assert res.disclaimer == ENGINEERING_DISCLAIMER
        assert res.cv_strategy.startswith("LeaveOneGroupOut")
        assert res.num_folds == 4
        assert res.num_subjects == 4
        assert res.num_samples == len(smoke_df)
        assert res.class_labels == ["non_tremor", "tremor"]

        for metric in (res.accuracy, res.precision, res.recall, res.f1_score):
            assert np.isfinite(metric)
            assert 0.0 <= metric <= 1.0

        cm_total = sum(sum(row) for row in res.confusion_matrix)
        assert cm_total == len(smoke_df)
        # Simulated tremor vs. quiet noise should separate cleanly across subjects
        assert res.f1_score >= 0.80


def test_ml_analysis_page_imports_cleanly():
    page_path = PROJECT_ROOT / "dashboard" / "pages" / "5_ML_Analysis.py"
    assert page_path.exists()

    mod_name = "ml_analysis_page_test"
    spec = importlib.util.spec_from_file_location(mod_name, page_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)

    assert hasattr(module, "main") and callable(module.main)
