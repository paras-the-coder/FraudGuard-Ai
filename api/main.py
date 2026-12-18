from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from threading import Lock
import time
from typing import Literal

from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from api.schemas import (
    BatchClaimRequest,
    BatchPredictionResponse,
    ClaimRequest,
    FeatureContribution,
    HealthResponse,
    PredictionResponse,
)
from src.data import model_input_frame
from src.explain import create_explainer, explain_prediction
from src.model import load_model, predict_claims
from src.report import build_html_report, build_pdf_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraudguard.api")

# matplotlib pyplot is not thread safe, so PDF reports build one at a time.
_pdf_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = load_model()
    app.state.model = model
    app.state.explainer = create_explainer(model)
    yield


app = FastAPI(title="FraudGuard AI API", version="0.1.0", lifespan=lifespan)

# Browser frontends run on their own port, so they need CORS.
# Set FRAUDGUARD_ALLOWED_ORIGINS (comma separated) in production to lock this down.
_origins = os.getenv("FRAUDGUARD_ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _row_to_response(row: pd.Series, top_features: list[FeatureContribution] | None = None) -> PredictionResponse:
    return PredictionResponse(
        base_fraud_probability=round(float(row["base_fraud_probability"]), 4),
        fraud_probability=round(float(row["fraud_probability"]), 4),
        prediction=row["prediction"],
        risk_level=row["risk_level"],
        rule_signals=list(row["rule_signals"]),
        top_features=top_features,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model = getattr(app.state, "model", None)
    estimator = getattr(model, "named_steps", {}).get("model") if model is not None else None
    return HealthResponse(
        status="ok" if model is not None else "unavailable",
        model_loaded=model is not None,
        model_type=type(estimator).__name__ if estimator is not None else "unknown",
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(
    claim: ClaimRequest,
    include_explanation: bool = Query(default=False),
    explanation_limit: int = Query(default=6, ge=1, le=100),
) -> PredictionResponse:
    start = time.perf_counter()
    df = pd.DataFrame([claim.model_dump()])
    result = predict_claims(df, model=app.state.model).iloc[0]

    top_features = None
    if include_explanation:
        shap_df = explain_prediction(
            app.state.model,
            model_input_frame(df),
            explainer=app.state.explainer,
            limit=explanation_limit,
        )
        top_features = [
            FeatureContribution(
                feature=r.Feature,
                direction=r.Direction,
                contribution=float(r.Contribution),
                impact=float(r.Impact),
            )
            for r in shap_df.itertuples(index=False)
        ]

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info("POST /predict risk=%s latency_ms=%.2f", result["risk_level"], latency_ms)
    return _row_to_response(result, top_features=top_features)


@app.post("/report")
def create_report(
    claim: ClaimRequest,
    report_format: Literal["html", "pdf"] = Query(default="html", alias="format"),
    explanation_limit: int = Query(default=12, ge=1, le=100),
) -> Response:
    """Score one claim again and return the shareable investigation report."""
    start = time.perf_counter()
    df = pd.DataFrame([claim.model_dump()])
    result = predict_claims(df, model=app.state.model).iloc[0]
    contributors = explain_prediction(
        app.state.model,
        model_input_frame(df),
        explainer=app.state.explainer,
        limit=explanation_limit,
    )

    probability = float(result["fraud_probability"])
    prediction = str(result["prediction"])
    risk = str(result["risk_level"])
    rule_signals = list(result["rule_signals"])

    if report_format == "pdf":
        with _pdf_lock:
            body = build_pdf_report(result, probability, prediction, risk, contributors, rule_signals)
        media_type = "application/pdf"
    else:
        body = build_html_report(
            result, probability, prediction, risk, contributors, rule_signals
        ).encode("utf-8")
        media_type = "text/html; charset=utf-8"

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info("POST /report format=%s latency_ms=%.2f", report_format, latency_ms)
    return Response(
        content=body,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="fraudguard_prediction_report.{report_format}"',
        },
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchClaimRequest) -> BatchPredictionResponse:
    start = time.perf_counter()
    df = pd.DataFrame([c.model_dump() for c in payload.claims])
    results = predict_claims(df, model=app.state.model)

    predictions = [_row_to_response(results.iloc[i]) for i in range(len(results))]
    counts = results["risk_level"].value_counts().to_dict()

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info("POST /predict/batch count=%d latency_ms=%.2f", len(predictions), latency_ms)
    return BatchPredictionResponse(
        total=len(predictions),
        high_risk=int(counts.get("High", 0)),
        medium_risk=int(counts.get("Medium", 0)),
        low_risk=int(counts.get("Low", 0)),
        predictions=predictions,
    )
