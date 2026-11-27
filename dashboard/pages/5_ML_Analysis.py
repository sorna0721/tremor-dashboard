"""
Page 6 — ML Sufficiency Audit & Conditional Subject-Wise Classifier:
Audits real hardware recordings in data/raw/ for multi-subject ML readiness,
blocks premature training on insufficient or simulated data, and offers a
clearly labeled engineering smoke test to verify subject-wise CV code.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.pipeline import load_config_cached
from src.analysis.tremor_analyzer import ENGINEERING_DISCLAIMER
from src.ml.dataset_audit import audit_ml_dataset
from src.ml.trainer import (
    DEFAULT_IMU_ML_FEATURES,
    build_simulated_smoke_test_dataset,
    evaluate_models_subject_wise,
)


def main() -> None:
    st.set_page_config(
        page_title="ML Readiness & Analysis — Tremor Monitoring",
        page_icon="🧪",
        layout="wide",
    )

    config = load_config_cached()
    st.title("Machine Learning Readiness Audit & Subject-Wise Classification")
    st.caption(
        "Engineering signal-pattern classification (`tremor` vs. `non_tremor`) "
        "gated strictly on real labeled multi-subject hardware data."
    )
    st.info(f"**Engineering Scope Notice:** {ENGINEERING_DISCLAIMER}")

    # 1) Live Sufficiency Audit on data/raw/
    c_head, c_btn = st.columns([4, 1])
    c_head.subheader("1. Real Hardware Dataset Sufficiency Audit (`data/raw/`)")
    if c_btn.button("Re-Run Audit", use_container_width=True):
        st.rerun()

    audit = audit_ml_dataset(config=config)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "ML Training Readiness",
        "READY" if audit.is_ready_for_ml else "GATED",
        delta="Sufficient real data" if audit.is_ready_for_ml else "Insufficient real data",
    )
    k2.metric(
        "Real Unique Subjects",
        f"{audit.unique_subjects} / {audit.min_subjects_required}",
    )
    k3.metric(
        "Labeled Real Sessions",
        str(audit.labeled_real_recordings),
        delta=f"Valid real CSVs: {audit.valid_real_recordings}",
    )
    k4.metric(
        "Ignored Simulated Files",
        str(audit.ignored_simulated_files),
        delta="Excluded by policy",
    )

    if not audit.is_ready_for_ml:
        st.warning(
            "**ML Model Training Is Intentionally Gated.**\n\n"
            "Real multi-subject labeled hardware recordings in `data/raw/` do not "
            "yet meet minimum engineering thresholds. Training a classifier on "
            "simulated waveforms or single-subject data would produce misleading "
            "metrics due to synthetic bias and subject-identity leakage."
        )
        st.markdown("**Blocking Reasons:**")
        for reason in audit.blocking_reasons:
            st.markdown(f"- {reason}")
    else:
        st.success(
            f"Real hardware dataset passed sufficiency audit! "
            f"Recommended validation: **{audit.recommended_cv_strategy}**."
        )

    if audit.sessions_per_class:
        st.markdown("**Per-Class Real Hardware Breakdown:**")
        class_rows = [
            {
                "Class Label": cls_name,
                "Unique Subjects": audit.subjects_per_class.get(cls_name, 0),
                "Real Sessions": audit.sessions_per_class.get(cls_name, 0),
                "Est. Sliding Windows": audit.estimated_windows_per_class.get(cls_name, 0),
            }
            for cls_name in sorted(audit.sessions_per_class)
        ]
        st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

    if audit.warnings:
        with st.expander(f"Audit Warnings ({len(audit.warnings)})", expanded=False):
            for warn in audit.warnings:
                st.write(f"- {warn}")

    # 2) How to collect and tag real ESP32 recordings
    st.divider()
    with st.expander("How to Prepare Real ESP32 Recordings for ML Readiness", expanded=not audit.is_ready_for_ml):
        st.markdown(
            f"""
To unlock real subject-wise ML evaluation on hardware recordings in `data/raw/`:

1. **Collect real ESP32 sessions** across at least **{audit.min_subjects_required} distinct subjects**,
   with at least **{audit.min_sessions_per_class_required} recordings** and
   **{audit.min_windows_per_class_required} sliding windows** per signal-pattern class
   (e.g., `tremor` and `non_tremor`).
2. **Tag each recording's `.meta.json` sidecar** (in `data/raw/RAW_*.meta.json`) with
   anonymized subject IDs and signal-pattern labels:
   ```json
   {{
     "subject_id": "SUBJ_01",
     "label": "tremor"
   }}
   ```
3. **Subject-Wise Splits Only:** Our trainer strictly uses `LeaveOneGroupOut` (LOSO)
   or `GroupKFold` grouped by `subject_id` inside `StandardScaler` pipelines, preventing
   both 50%-window overlap leakage and subject-identity memorization.
            """.strip()
        )

    # 3) Optional Engineering Pipeline Smoke Test (Simulated — Strictly Labeled)
    st.divider()
    with st.expander(
        "Engineering Pipeline Smoke Test (Simulated — NOT Validated)",
        expanded=False,
    ):
        st.error(
            "**[SIMULATED SMOKE TEST ONLY — NOT CLINICAL / NOT VALIDATED]** "
            "This test runs synthetic multi-subject waveforms strictly to verify "
            "that the subject-wise `LeaveOneGroupOut` + `StandardScaler` pipeline "
            "executes without errors. These numbers do NOT represent real-world "
            "or clinical classifier accuracy."
        )
        n_sim_subj = st.slider(
            "Number of Simulated Subjects (LOSO Folds)",
            min_value=3,
            max_value=8,
            value=5,
            step=1,
        )
        if st.button("Run Subject-Wise CV Smoke Test (Simulated)", type="secondary"):
            with st.spinner("Running subject-wise LeaveOneGroupOut smoke test..."):
                smoke_df = build_simulated_smoke_test_dataset(
                    config=config,
                    num_subjects=n_sim_subj,
                    duration_sec=10.0,
                    seed=42,
                )
                results = evaluate_models_subject_wise(
                    features_df=smoke_df,
                    feature_cols=DEFAULT_IMU_ML_FEATURES,
                    label_col="label",
                    subject_col="subject_id",
                    is_simulated=True,
                    allow_simulated_smoke_test=True,
                )

            st.caption(
                f"Smoke-test dataset: `{len(smoke_df)}` windows across "
                f"`{n_sim_subj}` simulated subjects | CV: `{results[0].cv_strategy}`"
            )
            metrics_df = pd.DataFrame(
                [
                    {
                        "Model": r.model_name,
                        "Accuracy (Sim Smoke)": r.accuracy,
                        "Macro Precision": r.precision,
                        "Macro Recall": r.recall,
                        "Macro F1": r.f1_score,
                        "CV Strategy": r.cv_strategy,
                        "Simulated Smoke Test": r.is_simulated_smoke_test,
                    }
                    for r in results
                ]
            )
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

            st.markdown("**Confusion Matrices (Rows = True, Cols = Predicted):**")
            cols = st.columns(len(results))
            for col_ui, res in zip(cols, results):
                cm_df = pd.DataFrame(
                    res.confusion_matrix,
                    index=[f"True: {c}" for c in res.class_labels],
                    columns=[f"Pred: {c}" for c in res.class_labels],
                )
                col_ui.markdown(f"**{res.model_name}**")
                col_ui.dataframe(cm_df, use_container_width=True)


if __name__ == "__main__":
    main()
