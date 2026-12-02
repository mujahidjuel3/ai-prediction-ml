"""Institutional prediction targets, leakage checks, and governance.

This module does not train or activate a production model. Synthetic demo
artifacts stay on the existing /v1/predict path and are never returned here.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

TARGET_IDS = (
    "next_semester_course_failure",
    "academic_performance_decline",
    "student_dropout_risk",
    "future_gpa",
)

TARGET_DEFINITIONS: dict[str, dict[str, Any]] = {
    "next_semester_course_failure": {
        "label": "Next-semester course failure probability",
        "kind": "classification",
        "definition": "Probability that a student receives a stored failing result in a later semester, using only records available before that semester starts.",
        "requiredLabels": ["a later-term stored failing course result"],
        "requiredHistory": ["at least one prior term of marks or GPA before the cutoff"],
    },
    "academic_performance_decline": {
        "label": "Academic performance decline probability",
        "kind": "classification",
        "definition": "Probability that the next stored term GPA is lower than the current term GPA by a predeclared margin.",
        "requiredLabels": ["paired current-term and next-term GPA values"],
        "requiredHistory": ["two or more terms of GPA for the same student"],
    },
    "student_dropout_risk": {
        "label": "Student dropout risk",
        "kind": "classification",
        "definition": "Probability that a student does not continue after the prediction cutoff, using an explicit continuation or dropout label.",
        "requiredLabels": ["an explicit dropout or continuation label observed after the cutoff"],
        "requiredHistory": ["enrollment history that distinguishes continuation from a missing record"],
    },
    "future_gpa": {
        "label": "Future GPA prediction",
        "kind": "regression",
        "definition": "Predicted next-term GPA from records available before that term.",
        "requiredLabels": ["a stored next-term GPA that is not used as an input"],
        "requiredHistory": ["at least one prior GPA and the later GPA held out as the label"],
    },
}

FUTURE_FEATURE_MARKERS = ("future_", "next_", "label", "outcome", "dropout", "target")


def assert_cutoff_features(features: list[str], target: str) -> None:
    """Reject features that are the label or that name a future outcome."""
    normalized = [feature.strip() for feature in features]
    if target in normalized:
        raise ValueError("The prediction target cannot be an input feature")
    leaked = [feature for feature in normalized if feature.lower().startswith(FUTURE_FEATURE_MARKERS) or feature.lower() in {"outcome", "dropout", "label"}]
    if leaked:
        raise ValueError(f"Features observed after the cutoff cannot be used: {leaked}")


def student_ids_are_disjoint(train_ids: list[str], test_ids: list[str]) -> bool:
    return set(train_ids).isdisjoint(set(test_ids))


def temporal_holdout_is_later(train_times: list[int], test_times: list[int]) -> bool:
    if not train_times or not test_times:
        return False
    return max(train_times) <= min(test_times)


def regression_errors(actual: list[float], predicted: list[float]) -> dict[str, float]:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Regression evaluation needs paired actual and predicted values")
    error = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
    }


def assess_sources(sources: dict[str, int]) -> dict[str, Any]:
    """Turn counted source records into a per-target readiness report. Does not invent labels."""
    marks = int(sources.get("markRows", 0))
    attendance = int(sources.get("attendanceRows", 0))
    prior_gpa = int(sources.get("priorGpaRows", 0))
    later_gpa = int(sources.get("laterGpaLabels", 0))
    later_failures = int(sources.get("laterFailureLabels", 0))
    dropout_labels = int(sources.get("dropoutLabels", 0))
    terms = int(sources.get("distinctTerms", 0))
    targets = []
    for target_id, definition in TARGET_DEFINITIONS.items():
        missing: list[str] = []
        if target_id == "next_semester_course_failure":
            if later_failures <= 0:
                missing.append("later-term failing course labels")
            if marks <= 0 and prior_gpa <= 0:
                missing.append("prior marks or GPA before the cutoff")
        elif target_id == "academic_performance_decline":
            if later_gpa <= 0 or prior_gpa <= 0 or terms < 2:
                missing.append("paired GPA values across two terms")
        elif target_id == "student_dropout_risk":
            if dropout_labels <= 0:
                missing.append("explicit dropout or continuation labels")
        elif target_id == "future_gpa":
            if later_gpa <= 0:
                missing.append("held-out next-term GPA labels")
            if prior_gpa <= 0 and marks <= 0 and attendance <= 0:
                missing.append("prior academic features")
        targets.append({
            "predictionTarget": target_id,
            "label": definition["label"],
            "kind": definition["kind"],
            "definition": definition["definition"],
            "modelStatus": "insufficient_data" if missing else "validated",
            "missing": missing,
        })
    any_ready = any(item["modelStatus"] == "validated" for item in targets)
    return {
        "modelStatus": "validated" if any_ready else "insufficient_data",
        "sources": {
            "rosterRows": int(sources.get("rosterRows", 0)),
            "catalogCourses": int(sources.get("catalogCourses", 0)),
            "markRows": marks,
            "attendanceRows": attendance,
            "priorGpaRows": prior_gpa,
            "laterGpaLabels": later_gpa,
            "laterFailureLabels": later_failures,
            "dropoutLabels": dropout_labels,
            "distinctTerms": terms,
            "syntheticRowsExcluded": int(sources.get("syntheticRowsExcluded", 0)),
            "citedExtractPresent": bool(sources.get("citedExtractPresent", False)),
        },
        "targets": targets,
        "note": "Counts come from files in this workspace. Missing labels are not filled in.",
    }


def unavailable_prediction(target: str, student_id: str, missing: list[str]) -> dict[str, Any]:
    if target not in TARGET_DEFINITIONS:
        raise ValueError(f"Unknown prediction target: {target}")
    return {
        "modelStatus": "insufficient_data",
        "modelVersion": None,
        "predictionTarget": target,
        "studentId": student_id,
        "predictedOutcome": None,
        "probability": None,
        "confidence": None,
        "explanation": [],
        "topFactors": [],
        "dataQuality": {"status": "insufficient", "missingFeatures": missing},
        "generatedAt": None,
    }


def governance(readiness: dict[str, Any], activation_requested: bool) -> dict[str, Any]:
    """Training success is not activation. Activation also requires a validated model."""
    validated = readiness.get("modelStatus") == "validated"
    approved = bool(activation_requested) and validated
    return {
        "datasetPrepared": validated,
        "trainingCompleted": False,
        "validationCompleted": validated,
        "evaluationReviewed": False,
        "adminApproval": approved,
        "modelActivated": False,
        "predictionsEnabled": False,
        "lastTrainingAt": None,
        "modelVersion": None,
        "metrics": None,
        "reason": "No validated institutional model is approved for activation.",
    }


def activation_requested() -> bool:
    return os.environ.get("ML_MODEL_ACTIVATION_APPROVED", "").lower() == "true"


def workspace_source_counts(root: Any) -> dict[str, int]:
    """Count records that can be used as labels. Does not read cell values into the report."""
    from pathlib import Path

    base = Path(root)
    roster = base / "test-data" / "ist-cse-10-students.csv"
    catalog = base / "ai-prediction-backend" / "prisma" / "data" / "ist-cse-2017-2018-catalog.json"
    synthetic = base / "ai-prediction-ml" / "data" / "synthetic_demo.csv"
    dry_run = base / "ai-prediction-backend" / "reports" / "ist-cse-demo-dry-run.json"
    roster_rows = 0
    if roster.exists():
        roster_rows = max(0, sum(1 for _ in roster.open(encoding="utf-8")) - 1)
    catalog_courses = 0
    if catalog.exists():
        import json
        catalog_courses = len(json.loads(catalog.read_text(encoding="utf-8")).get("courses", []))
    synthetic_rows = 0
    if synthetic.exists():
        synthetic_rows = max(0, sum(1 for _ in synthetic.open(encoding="utf-8")) - 1)
    mark_rows = 0
    if dry_run.exists():
        import json
        report = json.loads(dry_run.read_text(encoding="utf-8"))
        mark_rows = int(report.get("existing", {}).get("demoScoreCount") or 0)
    return {
        "rosterRows": roster_rows,
        "catalogCourses": catalog_courses,
        "markRows": mark_rows,
        "attendanceRows": 0,
        "priorGpaRows": 0,
        "laterGpaLabels": 0,
        "laterFailureLabels": 0,
        "dropoutLabels": 0,
        "distinctTerms": 0,
        "syntheticRowsExcluded": synthetic_rows,
        "citedExtractPresent": False,
    }


def frame_without_leakage(frame: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    assert_cutoff_features(features, target)
    return frame.loc[:, features].copy()
