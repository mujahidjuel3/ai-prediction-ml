from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from fastapi.testclient import TestClient

from train import train


def _train_synthetic(artifact_dir: Path, synthetic_csv: Path) -> dict:
    return train(
        Namespace(
            csv=synthetic_csv,
            target="outcome",
            target_definition="synthetic fixture fail by term end",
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
        )
    )


def test_health_endpoints_without_model(service_token, artifact_dir, monkeypatch):
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from app.main import app

    client = TestClient(app)
    assert client.get("/health/live").json()["status"] == "ok"
    ready = client.get("/health/ready").json()
    assert ready["status"] == "model_required"
    assert ready["modelAvailable"] is False
    assert ready["operatingMode"] == "synthetic_demo"
    assert "never" in ready["disclaimer"].lower() or "Synthetic" in ready["disclaimer"]


def test_predict_requires_token_and_exact_feature_schema(service_token, artifact_dir, synthetic_csv, monkeypatch):
    metadata = _train_synthetic(artifact_dir, synthetic_csv)
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from importlib import reload
    import app.main as main

    reload(main)
    client = TestClient(main.app)

    denied = client.post("/v1/predict", json={"features": {"attendance": 80}})
    assert denied.status_code == 401

    mismatch = client.post(
        "/v1/predict",
        headers={"X-ML-Service-Token": service_token},
        json={"features": {"attendance": 80}},
    )
    assert mismatch.status_code == 422
    assert mismatch.json()["detail"]["code"] == "FEATURE_SCHEMA_MISMATCH"

    ok = client.post(
        "/v1/predict",
        headers={"X-ML-Service-Token": service_token},
        json={
            "features": {
                "attendance": 80,
                "prior_gpa": 3.1,
                "assessment_avg": 70,
            }
        },
    )
    assert ok.status_code == 200
    body = ok.json()["data"]
    assert body["modelVersion"] == metadata["modelVersion"]
    assert body["isSynthetic"] is True
    assert "risk assessment" in body["disclaimer"].lower() or "Synthetic" in body["disclaimer"]


def test_model_metadata_endpoint(service_token, artifact_dir, synthetic_csv, monkeypatch):
    _train_synthetic(artifact_dir, synthetic_csv)
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from importlib import reload
    import app.main as main

    reload(main)
    client = TestClient(main.app)
    response = client.get("/v1/model", headers={"X-ML-Service-Token": service_token})
    assert response.status_code == 200
    assert response.json()["data"]["operatingMode"] == "synthetic_demo"


def test_training_endpoint_requires_service_token(service_token, artifact_dir, monkeypatch):
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from importlib import reload
    import app.main as main

    reload(main)
    client = TestClient(main.app)

    response = client.post("/v1/train", json={
        "csv": "x" * 120,
        "target": "outcome",
        "target_definition": "Historical outcome within four weeks",
        "features": ["attendance"],
        "positive_label": "1",
    })
    assert response.status_code == 401


def test_training_endpoint_rejects_duplicate_features(service_token, artifact_dir, monkeypatch):
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from importlib import reload
    import app.main as main

    reload(main)
    client = TestClient(main.app)

    response = client.post(
        "/v1/train",
        headers={"X-ML-Service-Token": service_token},
        json={
            "csv": "x" * 120,
            "target": "outcome",
            "target_definition": "Historical outcome within four weeks",
            "features": ["attendance", "attendance"],
            "positive_label": "1",
        },
    )
    assert response.status_code == 422


def test_training_endpoint_stages_validated_model_without_activating(
    service_token, artifact_dir, monkeypatch
):
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from importlib import reload
    import app.main as main

    reload(main)
    captured = {}

    def fake_train(args):
        captured["args"] = args
        return {
            "modelVersion": "test-logistic-model",
            "modelSha256": "a" * 64,
            "dataSha256": "b" * 64,
            "trainRows": 32,
            "testRows": 8,
            "artifactVersionDir": "training_runs/test/versions/test-logistic-model",
            "operatingMode": "validated_model",
            "isSynthetic": False,
            "features": ["attendance"],
            "targetDefinition": args.target_definition,
            "metrics": {"precision": 0.8, "recall": 0.7},
            "candidateMetrics": {},
            "dataQuality": {"rows": 40},
            "probabilityCalibrated": False,
            "disclaimer": "Staged model for controlled evaluation.",
        }

    monkeypatch.setattr(main, "train_model", fake_train)
    client = TestClient(main.app)

    response = client.post(
        "/v1/train",
        headers={"X-ML-Service-Token": service_token},
        json={
            "csv": "attendance,outcome\n" + ("80,0\n" * 40),
            "target": "outcome",
            "target_definition": "Historical outcome within four weeks",
            "features": ["attendance"],
            "positive_label": "1",
        },
    )

    assert response.status_code == 200
    body = response.json()["data"]
    assert body["trainingStatus"] == "STAGED"
    assert body["operatingMode"] == "validated_model"
    assert body["isSynthetic"] is False
    assert captured["args"].data_mode == "validated_model"
    assert "training_runs" in str(captured["args"].output)


def test_training_endpoint_stages_synthetic_demo_without_activating(
    service_token, artifact_dir, monkeypatch
):
    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    from importlib import reload
    import app.main as main

    reload(main)
    captured = {}

    def fake_train(args):
        captured["args"] = args
        return {
            "modelVersion": "demo-logistic-model",
            "modelSha256": "a" * 64,
            "dataSha256": "b" * 64,
            "trainRows": 80,
            "testRows": 20,
            "artifactVersionDir": "training_runs/demo/versions/demo-logistic-model",
            "operatingMode": "synthetic_demo",
            "isSynthetic": True,
            "features": ["attendance"],
            "targetDefinition": args.target_definition,
            "metrics": {"precision": 0.8},
            "candidateMetrics": {},
            "dataQuality": {"rows": 100},
            "probabilityCalibrated": False,
            "disclaimer": "Synthetic demo only. Not an actual student risk assessment.",
        }

    monkeypatch.setattr(main, "train_model", fake_train)
    client = TestClient(main.app)

    response = client.post(
        "/v1/train",
        headers={"X-ML-Service-Token": service_token},
        json={
            "csv": "attendance,outcome\n" + ("80,0\n" * 50) + ("40,1\n" * 50),
            "target": "outcome",
            "target_definition": "Synthetic demo fixture for pipeline testing",
            "features": ["attendance"],
            "positive_label": "1",
            "data_mode": "synthetic_demo",
        },
    )

    assert response.status_code == 200
    body = response.json()["data"]
    assert body["trainingStatus"] == "STAGED"
    assert body["isSynthetic"] is True
    assert body["operatingMode"] == "synthetic_demo"
    assert body["modelSha256"] == "a" * 64
    assert captured["args"].data_mode == "synthetic_demo"
