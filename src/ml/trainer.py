"""
Conditional subject-wise ML signal-pattern evaluation pipeline.

SCIENTIFIC & ENGINEERING GUARDRAILS:
1. Refuses to run on simulated data unless ``allow_simulated_smoke_test=True``
   is explicitly passed (and stamps ``is_simulated_smoke_test=True`` on every
   result so synthetic smoke tests are never mistaken for real validation).
2. Enforces strict subject-wise cross-validation (``LeaveOneGroupOut`` or
   ``GroupKFold`` grouped strictly by ``subject_id``), preventing both temporal
   window-overlap leakage and subject-identity leakage.
3. Wraps every classifier inside ``Pipeline([StandardScaler, Classifier])`` so
   feature scaling fits strictly inside each training fold (zero scaling leakage).
4. Framed strictly as engineering signal-pattern classification (e.g.,
   ``tremor`` vs. ``non_tremor``)—NEVER medical/Parkinson's diagnosis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER

logger = logging.getLogger(__name__)

DEFAULT_IMU_ML_FEATURES = [
    "accel_rms_g",
    "accel_peak_g",
    "accel_mag_std_g",
    "accel_energy_g2",
    "accel_dom_freq_hz",
    "accel_tremor_power_g2",
    "accel_tremor_power_ratio",
    "accel_spectral_entropy",
    "gyro_rms_dps",
    "gyro_peak_dps",
    "gyro_mag_std_dps",
    "gyro_energy_dps2",
    "gyro_dom_freq_hz",
    "gyro_tremor_power_dps2",
    "gyro_tremor_power_ratio",
    "gyro_spectral_entropy",
]


@dataclass
class ModelEvaluationResult:
    """Out-of-subject cross-validation metrics for one interpretable baseline model."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    class_labels: list[str]
    cv_strategy: str
    num_folds: int
    num_samples: int
    num_subjects: int
    is_simulated_smoke_test: bool
    disclaimer: str = ENGINEERING_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to a JSON-compatible dictionary."""
        return asdict(self)


def _build_baseline_models(random_state: int = 42) -> list[tuple[str, Any]]:
    """Return 3 interpretable baseline classifiers inside leakage-free Pipelines."""
    return [
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
                ]
            ),
        ),
        (
            "SVC (RBF)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            probability=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        ),
        (
            "RandomForestClassifier",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=100,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        ),
    ]


def evaluate_models_subject_wise(
    features_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label",
    subject_col: str = "subject_id",
    is_simulated: bool = False,
    allow_simulated_smoke_test: bool = False,
    *,
    random_state: int = 42,
) -> list[ModelEvaluationResult]:
    """Evaluate 3 baseline classifiers using strict subject-wise cross-validation.

    All windows sharing the same ``subject_col`` stay strictly together in
    either the training fold or the held-out test fold, eliminating both
    temporal overlap leakage and subject-identity leakage.

    Args:
        features_df: Windowed feature DataFrame containing features, labels, and
            subject identifiers.
        feature_cols: Ordered list of numeric feature column names.
        label_col: Column containing engineering signal-pattern labels
            (e.g., ``"tremor"`` / ``"non_tremor"``).
        subject_col: Column containing unique subject identifiers for grouping.
        is_simulated: Must be True if ``features_df`` comes from synthetic data.
        allow_simulated_smoke_test: Explicit opt-in required when
            ``is_simulated=True`` solely to verify pipeline execution.
        random_state: Random seed for reproducible baseline estimators.

    Returns:
        List of ``ModelEvaluationResult`` objects (one per baseline model).

    Raises:
        ValueError: If simulated data is passed without explicit smoke-test
            opt-in, if fewer than 2 unique subjects or 2 classes exist, or if
            required columns / finite numeric features are missing.
    """
    if is_simulated and not allow_simulated_smoke_test:
        raise ValueError(
            "Refusing to train or evaluate ML models on simulated data. "
            "Simulated datasets cannot establish clinical or real-world validity. "
            "Set allow_simulated_smoke_test=True ONLY for engineering pipeline smoke tests."
        )

    if len(features_df) == 0:
        raise ValueError("Cannot evaluate models on an empty features_df.")
    if not feature_cols:
        raise ValueError("feature_cols must contain at least one feature column.")

    missing_cols = [
        c for c in (*feature_cols, label_col, subject_col) if c not in features_df.columns
    ]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in features_df: {missing_cols}"
        )

    X = features_df[feature_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix contains NaN or infinite values.")

    y = features_df[label_col].astype(str).to_numpy()
    groups = features_df[subject_col].astype(str).to_numpy()

    class_labels = sorted(set(y))
    if len(class_labels) < 2:
        raise ValueError(
            f"Classification requires at least 2 distinct classes, got {class_labels}."
        )

    unique_subjects = sorted(set(groups))
    n_subjects = len(unique_subjects)
    if n_subjects < 2:
        raise ValueError(
            f"Subject-wise cross-validation requires at least 2 unique subjects "
            f"in '{subject_col}', got {n_subjects} ({unique_subjects})."
        )

    if n_subjects <= 10:
        splitter = LeaveOneGroupOut()
        cv_strategy = f"LeaveOneGroupOut (LOSO, {n_subjects} subjects)"
    else:
        n_splits = 5
        splitter = GroupKFold(n_splits=n_splits)
        cv_strategy = f"GroupKFold ({n_splits} folds, {n_subjects} subjects)"

    splits = list(splitter.split(X, y, groups=groups))
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        # Verify strict zero-overlap of subjects between train and test folds
        train_subjects = set(groups[train_idx])
        test_subjects = set(groups[test_idx])
        assert train_subjects.isdisjoint(test_subjects), (
            f"Subject leakage detected in fold {fold_idx}!"
        )
        if len(set(y[train_idx])) < 2:
            raise ValueError(
                f"Training split in subject-wise fold {fold_idx} contains only "
                f"one class ({set(y[train_idx])}); ensure at least 2 subjects "
                "represent each class."
            )

    results: list[ModelEvaluationResult] = []
    for model_name, pipeline in _build_baseline_models(random_state=random_state):
        y_true_all: list[str] = []
        y_pred_all: list[str] = []

        for train_idx, test_idx in splits:
            pipeline.fit(X[train_idx], y[train_idx])
            preds = pipeline.predict(X[test_idx])
            y_true_all.extend(y[test_idx].tolist())
            y_pred_all.extend(preds.tolist())

        acc = float(accuracy_score(y_true_all, y_pred_all))
        prec = float(
            precision_score(
                y_true_all,
                y_pred_all,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        )
        rec = float(
            recall_score(
                y_true_all,
                y_pred_all,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        )
        f1 = float(
            f1_score(
                y_true_all,
                y_pred_all,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        )
        cm = confusion_matrix(
            y_true_all, y_pred_all, labels=class_labels
        ).tolist()

        results.append(
            ModelEvaluationResult(
                model_name=model_name,
                accuracy=round(acc, 4),
                precision=round(prec, 4),
                recall=round(rec, 4),
                f1_score=round(f1, 4),
                confusion_matrix=cm,
                class_labels=class_labels,
                cv_strategy=cv_strategy,
                num_folds=len(splits),
                num_samples=len(X),
                num_subjects=n_subjects,
                is_simulated_smoke_test=bool(is_simulated),
            )
        )

    logger.info(
        "Completed subject-wise evaluation (%s, n=%d, simulated_smoke_test=%s) across %d models.",
        cv_strategy,
        len(X),
        bool(is_simulated),
        len(results),
    )
    return results


def build_simulated_smoke_test_dataset(
    config: dict[str, Any] | None = None,
    *,
    num_subjects: int = 5,
    duration_sec: float = 10.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic multi-subject IMU feature table ONLY for pipeline smoke testing.

    Each simulated subject contributes one rhythmic tremor session (varying
    between 4.5 and 7.5 Hz) and one non-tremor baseline session (including
    varying noise levels) processed through our real IMU preprocessing and
    feature extraction pipeline.
    """
    from src.features.imu_features import extract_imu_features
    from src.preprocessing.imu_preprocessor import preprocess_imu_dataframe
    from src.utils.config_loader import load_config
    from src.utils.simulator import generate_synthetic_data

    active_config = config if config is not None else load_config()
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []

    for subj_idx in range(num_subjects):
        subj_id = f"SIM_SUBJ_{subj_idx + 1:02d}"
        subj_freq = float(rng.uniform(4.5, 7.5))
        subj_acc_amp = float(rng.uniform(0.08, 0.22))
        subj_gyro_amp = float(rng.uniform(14.0, 34.0))

        # Tremor session
        raw_tr = generate_synthetic_data(
            config=active_config,
            duration_sec=duration_sec,
            tremor_freq_hz=subj_freq,
            accel_tremor_amp_g=subj_acc_amp,
            gyro_tremor_amp_dps=subj_gyro_amp,
            include_emg=False,
            seed=seed + subj_idx * 10 + 1,
        )
        feats_tr = extract_imu_features(
            preprocess_imu_dataframe(raw_tr, active_config), active_config
        )
        feats_tr["subject_id"] = subj_id
        feats_tr["label"] = "tremor"
        frames.append(feats_tr)

        # Non-tremor session
        raw_nt = generate_synthetic_data(
            config=active_config,
            duration_sec=duration_sec,
            tremor_freq_hz=0.0,
            white_noise_std_g=float(rng.uniform(0.015, 0.05)),
            white_noise_std_dps=float(rng.uniform(1.0, 4.0)),
            include_emg=False,
            seed=seed + subj_idx * 10 + 2,
        )
        feats_nt = extract_imu_features(
            preprocess_imu_dataframe(raw_nt, active_config), active_config
        )
        feats_nt["subject_id"] = subj_id
        feats_nt["label"] = "non_tremor"
        frames.append(feats_nt)

    return pd.concat(frames, ignore_index=True)
