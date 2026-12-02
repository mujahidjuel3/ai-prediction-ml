"""Private FastAPI inference service for Academic Sentinel.

Never presents synthetic outputs as actual student risk assessments.
NestJS keeps POST /predictions/generate disabled until university gates pass.
"""
from __future__ import annotations

import hmac
import logging
import tempfile
import uuid
from argparse import Namespace
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import OperatingMode, artifact_dir, mode_disclaimer, operating_mode, service_token
from app.logging_config import configure_logging, log_extra
from app.model_store import list_versions, load_model
from app.institutional import (
    TARGET_IDS,
    activation_requested,
    assess_sources,
    governance,
    unavailable_prediction,
    workspace_source_counts,
)
from app.schemas import InstitutionalPredictInput, PredictionInput
from train import train as train_model

configure_logging()
logger = logging.getLogger("academic_sentinel_ml")

app = FastAPI(
    title="Academic Sentinel ML",
    version="0.2.0",
    description="Private ML service. Synthetic demo outputs are never actual student risk assessments.",
)


def require_service_token(token: str | None) -> None:
    expected = service_token()
    if not expected or token is None or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "Internal service authentication failed"})


def error_detail(code: str, message: str, **details: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"code": code, "message": message}
    if details:
        body["details"] = details
    return body


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    log_extra(logger, logging.WARNING, "request_validation_failed", errors=exc.errors())
    return JSONResponse(status_code=422, content={"detail": error_detail("REQUEST_VALIDATION_FAILED", "Request validation failed", errors=exc.errors())})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    log_extra(logger, logging.ERROR, "unhandled_exception", error=str(exc))
    return JSONResponse(status_code=500, content={"detail": error_detail("INTERNAL_ERROR", "Unexpected ML service error")})


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def ready() -> dict[str, Any]:
    mode = operating_mode()
    loaded = load_model()
    model_available = loaded is not None
    status = "ready" if model_available else "model_required"
    response = {
        "status": status,
        "modelAvailable": model_available,
        "operatingMode": mode.value,
        "disclaimer": mode_disclaimer(mode),
        "isSynthetic": mode is OperatingMode.SYNTHETIC_DEMO or (loaded is not None and bool(loaded[1].get("isSynthetic"))),
        "versions": list_versions()[-5:],
    }
    if loaded is not None:
        response["modelVersion"] = loaded[1].get("modelVersion")
        response["artifactOperatingMode"] = loaded[1].get("operatingMode")
    return response


@app.get("/v1/model")
def model_metadata(x_ml_service_token: str | None = Header(default=None)) -> dict[str, Any]:
    require_service_token(x_ml_service_token)
    loaded = load_model()
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail=error_detail("MODEL_REQUIRED", "No trained model is available. Supply an approved or synthetic fixture dataset and run the documented training command."),
        )
    return {"data": loaded[1]}


@app.get("/v1/versions")
def model_versions(x_ml_service_token: str | None = Header(default=None)) -> dict[str, Any]:
    require_service_token(x_ml_service_token)
    return {"data": {"versions": list_versions()}}


@app.post("/v1/predict")
def predict(request: PredictionInput, x_ml_service_token: str | None = Header(default=None)) -> dict[str, Any]:
    require_service_token(x_ml_service_token)
    loaded = load_model()
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail=error_detail("MODEL_REQUIRED", "No trained model is available. Prediction cannot be performed."),
        )
    model, metadata = loaded
    expected_features = list(metadata["features"])
    provided = set(request.features)
    expected = set(expected_features)
    if provided != expected:
        raise HTTPException(
            status_code=422,
            detail=error_detail(
                "FEATURE_SCHEMA_MISMATCH",
                "Feature keys must exactly match the trained model schema.",
                expected=expected_features,
                missing=sorted(expected - provided),
                unexpected=sorted(provided - expected),
            ),
        )

    frame = pd.DataFrame([{key: request.features[key] for key in expected_features}], columns=expected_features)
    try:
        prediction = model.predict(frame)[0]
    except Exception as exc:  # noqa: BLE001
        log_extra(logger, logging.ERROR, "inference_failed", error=str(exc), modelVersion=metadata.get("modelVersion"))
        raise HTTPException(status_code=500, detail=error_detail("INFERENCE_FAILED", "Model inference failed")) from exc

    artifact_mode = str(metadata.get("operatingMode", OperatingMode.SYNTHETIC_DEMO.value))
    is_synthetic = bool(metadata.get("isSynthetic")) or artifact_mode == OperatingMode.SYNTHETIC_DEMO.value
    response: dict[str, Any] = {
        "modelVersion": metadata["modelVersion"],
        "prediction": str(prediction),
        "targetDefinition": metadata["targetDefinition"],
        "probabilityCalibrated": bool(metadata.get("probabilityCalibrated", False)),
        "operatingMode": artifact_mode,
        "isSynthetic": is_synthetic,
        "disclaimer": metadata.get("disclaimer") or mode_disclaimer(OperatingMode(artifact_mode) if artifact_mode in OperatingMode._value2member_map_ else OperatingMode.SYNTHETIC_DEMO),
    }
    if response["probabilityCalibrated"] and hasattr(model, "predict_proba"):
        classes = getattr(model, "classes_", None)
        if classes is not None:
            response["probabilities"] = {
                str(label): float(value)
                for label, value in zip(classes, model.predict_proba(frame)[0], strict=True)
            }
    log_extra(
        logger,
        logging.INFO,
        "inference_completed",
        modelVersion=response["modelVersion"],
        operatingMode=artifact_mode,
        isSynthetic=is_synthetic,
    )
    return {"data": response}



class TrainingRequest(BaseModel):
    csv: str = Field(min_length=100, max_length=5_000_000)
    target: str = Field(min_length=1, max_length=120)
    target_definition: str = Field(min_length=20, max_length=500)
    features: list[str] = Field(min_length=1, max_length=50)
    positive_label: str = Field(min_length=1, max_length=80)
    student_column: str | None = Field(default=None, max_length=120)
    time_column: str | None = Field(default=None, max_length=120)
    unique_key: list[str] = Field(default_factory=list, max_length=10)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    seed: int = Field(default=2026, ge=1, le=999999)
    data_mode: Literal["synthetic_demo", "validated_model"] = "validated_model"


@app.post("/v1/train")
def train_endpoint(
    request: TrainingRequest,
    x_ml_service_token: str | None = Header(default=None),
) -> dict[str, Any]:
    require_service_token(x_ml_service_token)

    if len(request.csv.encode("utf-8")) > 5_000_000:
        raise HTTPException(status_code=413, detail="CSV exceeds the 5 MB limit")

    if len(request.features) != len(set(request.features)):
        raise HTTPException(status_code=422, detail="Feature names must be unique")

    run_id = uuid.uuid4().hex
    output_dir = artifact_dir() / "training_runs" / run_id

    try:
        with tempfile.TemporaryDirectory(prefix="academic-sentinel-") as temp_dir:
            csv_path = Path(temp_dir) / "dataset.csv"
            csv_path.write_text(request.csv, encoding="utf-8-sig")

            args = Namespace(
                csv=csv_path,
                target=request.target,
                target_definition=request.target_definition,
                features=",".join(request.features),
                positive_label=request.positive_label,
                student_column=request.student_column,
                time_column=request.time_column,
                unique_key=",".join(request.unique_key) or None,
                output=output_dir,
                seed=request.seed,
                test_size=request.test_size,
                data_mode=request.data_mode,
                i_confirm_university_approvals=False,
            )

            metadata = train_model(args)

        log_extra(
            logger,
            logging.INFO,
            "model_training_staged",
            modelVersion=metadata["modelVersion"],
            operatingMode=metadata["operatingMode"],
            runId=run_id,
        )

        return {
            "data": {
                "trainingStatus": "STAGED",
                "runId": run_id,
                "modelVersion": metadata["modelVersion"],
                "modelSha256": metadata["modelSha256"],
                "dataSha256": metadata["dataSha256"],
                "trainRows": metadata["trainRows"],
                "testRows": metadata["testRows"],
                "artifactVersionDir": metadata["artifactVersionDir"],
                "operatingMode": metadata["operatingMode"],
                "isSynthetic": metadata["isSynthetic"],
                "features": metadata["features"],
                "targetDefinition": metadata["targetDefinition"],
                "metrics": metadata["metrics"],
                "candidateMetrics": metadata["candidateMetrics"],
                "dataQuality": metadata["dataQuality"],
                "probabilityCalibrated": metadata["probabilityCalibrated"],
                "disclaimer": metadata["disclaimer"],
            }
        }

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        log_extra(logger, logging.ERROR, "model_training_failed", runId=run_id, error=str(exc))
        raise HTTPException(
            status_code=500,
            detail={"code": "MODEL_TRAINING_FAILED", "message": "Training failed; inspect ML service logs."},
        ) from exc


def institutional_report() -> dict[str, Any]:
    report = assess_sources(workspace_source_counts(Path(__file__).resolve().parents[2]))
    report["governance"] = governance(report, activation_requested())
    report["disclaimer"] = "No institutional probability is available. Missing labels are not invented, and training does not activate a model."
    return report


@app.get("/v1/institutional/readiness")
def institutional_readiness(x_ml_service_token: str | None = Header(default=None)) -> dict[str, Any]:
    require_service_token(x_ml_service_token)
    return {"data": institutional_report()}


@app.post("/v1/institutional/predict")
def institutional_predict(request: InstitutionalPredictInput, x_ml_service_token: str | None = Header(default=None)) -> dict[str, Any]:
    require_service_token(x_ml_service_token)
    report = institutional_report()
    selected = [request.predictionTarget] if request.predictionTarget else list(TARGET_IDS)
    missing = {item["predictionTarget"]: item["missing"] for item in report["targets"]}
    predictions = [
        unavailable_prediction(target, request.studentId, missing.get(target, ["validated historical labels"]))
        for target in selected
    ]
    log_extra(logger, logging.INFO, "institutional_prediction_unavailable", targetCount=len(predictions))
    return {"data": {"modelStatus": report["modelStatus"], "predictions": predictions, "disclaimer": report["disclaimer"]}}


@app.post("/v1/institutional/train")
def institutional_train(x_ml_service_token: str | None = Header(default=None)) -> JSONResponse:
    require_service_token(x_ml_service_token)
    report = institutional_report()
    log_extra(logger, logging.INFO, "institutional_training_refused", modelStatus=report["modelStatus"])
    return JSONResponse(
        status_code=409,
        content={"detail": {"code": "INSUFFICIENT_DATA", "message": "Institutional training is blocked until validated later-term labels exist.", "targets": report["targets"]}},
    )
