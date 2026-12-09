from __future__ import annotations

from argparse import Namespace
from importlib import reload

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.institutional import (
    assert_cutoff_features,
    assess_sources,
    governance,
    regression_errors,
    student_ids_are_disjoint,
    temporal_holdout_is_later,
    unavailable_prediction,
    workspace_source_counts,
)
from train import split


def test_workspace_sources_have_no_outcome_labels():
    counts = workspace_source_counts(__import__("pathlib").Path(__file__).resolve().parents[2])
    assert counts["citedExtractPresent"] is False
    assert counts["laterFailureLabels"] == 0
    assert counts["laterGpaLabels"] == 0
    assert counts["dropoutLabels"] == 0
    roster_path = (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "test-data"
        / "ist-cse-10-students.csv"
    )
    assert counts["rosterRows"] == (10 if roster_path.exists() else 0)
    workspace_root = __import__("pathlib").Path(__file__).resolve().parents[2]
    synthetic_path = workspace_root / "ai-prediction-ml" / "data" / "synthetic_demo.csv"
    assert counts["syntheticRowsExcluded"] == (200 if synthetic_path.exists() else 0)
    report = assess_sources(counts)
    assert report["modelStatus"] == "insufficient_data"
    assert {item["modelStatus"] for item in report["targets"]} == {"insufficient_data"}


def test_missing_labels_stay_insufficient_and_do_not_invent_outcomes():
    report = assess_sources({"rosterRows": 103, "markRows": 174, "laterFailureLabels": 0, "dropoutLabels": 0, "laterGpaLabels": 0, "priorGpaRows": 0, "distinctTerms": 1})
    assert report["modelStatus"] == "insufficient_data"
    assert all(item["missing"] for item in report["targets"])


def test_future_columns_and_the_label_cannot_be_features():
    with pytest.raises(ValueError, match="cutoff"):
        assert_cutoff_features(["attendance", "future_gpa"], "failed")
    with pytest.raises(ValueError, match="cannot be an input"):
        assert_cutoff_features(["failed", "attendance"], "failed")


def test_student_split_does_not_share_students_and_temporal_split_holds_out_later_terms():
    frame = pd.DataFrame({
        "student": [f"s{index % 10}" for index in range(40)],
        "term": [1] * 20 + [2] * 20,
        "outcome": [0, 1] * 20,
        "attendance": list(range(40)),
    })
    labels = frame["outcome"].to_numpy()
    train_idx, test_idx, name = split(frame, Namespace(time_column=None, student_column="student", test_size=0.3, seed=1), labels)
    assert name == "student_group_holdout"
    assert student_ids_are_disjoint(frame.iloc[train_idx]["student"].tolist(), frame.iloc[test_idx]["student"].tolist())
    train_idx, test_idx, name = split(frame, Namespace(time_column="term", student_column=None, test_size=0.5, seed=1), labels)
    assert name == "temporal_holdout"
    assert temporal_holdout_is_later(frame.iloc[train_idx]["term"].tolist(), frame.iloc[test_idx]["term"].tolist())


def test_regression_errors_are_calculated_only_from_supplied_pairs():
    assert regression_errors([3.0, 2.0], [2.0, 2.0]) == {"mae": 0.5, "rmse": pytest.approx(0.70710678118, rel=1e-6)}
    with pytest.raises(ValueError):
        regression_errors([], [])


def test_unavailable_prediction_has_no_probability_and_activation_stays_off():
    body = unavailable_prediction("future_gpa", "student-1", ["held-out next-term GPA labels"])
    assert body["probability"] is None
    assert body["predictedOutcome"] is None
    assert body["modelVersion"] is None
    state = governance(assess_sources({}), activation_requested=True)
    assert state["modelActivated"] is False
    assert state["predictionsEnabled"] is False
    assert state["metrics"] is None


def test_institutional_api_refuses_training_and_does_not_return_synthetic_predictions(service_token, artifact_dir, synthetic_csv, monkeypatch):
    from train import train

    train(Namespace(
        csv=synthetic_csv,
        target="outcome",
        target_definition="synthetic fixture",
        features="attendance,prior_gpa,assessment_avg",
        positive_label="1",
        student_column="student",
        time_column="term",
        unique_key="student,term",
        output=artifact_dir,
        seed=2026,
        test_size=0.25,
        data_mode="synthetic_demo",
        i_confirm_university_approvals=False,
    ))
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    monkeypatch.setenv("ML_MODEL_ACTIVATION_APPROVED", "true")
    import app.main as main
    reload(main)
    client = TestClient(main.app)
    headers = {"X-ML-Service-Token": service_token}
    readiness = client.get("/v1/institutional/readiness", headers=headers)
    assert readiness.status_code == 200
    assert readiness.json()["data"]["modelStatus"] == "insufficient_data"
    assert readiness.json()["data"]["governance"]["predictionsEnabled"] is False
    predicted = client.post("/v1/institutional/predict", headers=headers, json={"studentId": "student-1", "predictionTarget": "future_gpa"})
    assert predicted.status_code == 200
    payload = predicted.json()["data"]["predictions"][0]
    assert payload["probability"] is None
    assert payload["modelStatus"] == "insufficient_data"
    assert "prediction" not in payload
    trained = client.post("/v1/institutional/train", headers=headers)
    assert trained.status_code == 409
    assert trained.json()["detail"]["code"] == "INSUFFICIENT_DATA"
    denied = client.post("/v1/institutional/predict", json={"studentId": "student-1"})
    assert denied.status_code == 401
