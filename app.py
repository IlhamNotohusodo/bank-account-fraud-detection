"""FastAPI service for the exported Bank Account Fraud pipeline."""

import hashlib
import json
import os
import secrets
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated
from zipfile import ZipFile

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

ROOT = Path(__file__).resolve().parent
EXAMPLE = json.loads((ROOT / "examples" / "predict-request.json").read_text())
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)
BinaryFlag = Annotated[int, Field(ge=0, le=1)]


class ApplicationFeatures(BaseModel):
    """One application, with the 29 raw features used in training."""

    model_config = ConfigDict(
        extra="forbid", strict=True, json_schema_extra={"examples": [EXAMPLE]}
    )

    income: FiniteFloat
    name_email_similarity: FiniteFloat
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: FiniteFloat
    intended_balcon_amount: FiniteFloat
    payment_type: str
    zip_count_4w: int
    velocity_6h: FiniteFloat
    velocity_24h: FiniteFloat
    velocity_4w: FiniteFloat
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    employment_status: str
    credit_risk_score: int
    email_is_free: BinaryFlag
    housing_status: str
    phone_home_valid: BinaryFlag
    phone_mobile_valid: BinaryFlag
    bank_months_count: int
    has_other_cards: BinaryFlag
    proposed_credit_limit: FiniteFloat
    foreign_request: BinaryFlag
    source: str
    session_length_in_minutes: FiniteFloat
    device_os: str
    keep_alive_session: BinaryFlag
    device_distinct_emails_8w: int


class Prediction(BaseModel):
    model_name: str
    model_version: str
    fraud_score: float
    is_fraud: bool
    threshold: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.environ.get("BAF_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set BAF_API_KEY before starting the API.")

    # Load only the model bundled with this repository.
    with ZipFile(ROOT / "hasil_model.zip") as archive:
        model_bytes = archive.read("baf_model.joblib")
    artifact = joblib.load(BytesIO(model_bytes))
    if set(artifact["feature_cols"]) != ApplicationFeatures.model_fields.keys():
        raise RuntimeError("The model features and API schema differ.")

    app.state.artifact = artifact
    app.state.model_version = hashlib.sha256(model_bytes).hexdigest()[:12]
    app.state.api_key = api_key.encode("utf-8")
    yield


app = FastAPI(
    title="Bank Account Fraud Detection API",
    description="Demo MLOps Case A. Masukkan 29 fitur mentah dari satu pengajuan.",
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=[{"name": "Prediction", "description": "Skor penipuan pengajuan rekening."}],
)


def check_api_key(
    request: Request, key: Annotated[str | None, Depends(api_key_header)]
) -> None:
    if key is None or not secrets.compare_digest(key.encode("utf-8"), request.app.state.api_key):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key.",
            headers={"WWW-Authenticate": "APIKey"},
        )


@app.get("/health", include_in_schema=False)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=Prediction,
    tags=["Prediction"],
    dependencies=[Depends(check_api_key)],
    responses={401: {"description": "Header x-api-key kosong atau salah."}},
)
def predict(payload: ApplicationFeatures, request: Request) -> Prediction:
    artifact = request.app.state.artifact
    row = pd.DataFrame([payload.model_dump()], columns=artifact["feature_cols"])
    score = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = float(artifact["threshold"])
    return Prediction(
        model_name="fraud-hgb",
        model_version=request.app.state.model_version,
        fraud_score=score,
        is_fraud=score >= threshold,
        threshold=threshold,
    )
