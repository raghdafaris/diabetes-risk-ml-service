"""FastAPI app serving the diabetes risk model.

Run locally:  uvicorn riskmodel.api:app --app-dir src --port 8000
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from riskmodel import __version__
from riskmodel.registry import load_model
from riskmodel.schemas import BatchRequest, BatchResponse, ModelInfo, PatientFeatures, Prediction
from riskmodel.service import model_info, predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("riskmodel.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up, not on every request.
    app.state.model = load_model()
    log.info("Loaded model %s (%s)", app.state.model.version, app.state.model.metadata["model_name"])
    yield


app = FastAPI(
    title="Diabetes Risk Prediction API",
    version=__version__,
    description=(
        "Imbalanced-classification model served as a REST API. "
        "Educational project on a public dataset: not for clinical use."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


def _model(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model


@app.get("/health")
def health(request: Request) -> dict:
    model = getattr(request.app.state, "model", None)
    return {"status": "ok" if model else "degraded", "model_version": model.version if model else None}


@app.get("/model-info", response_model=ModelInfo)
def info(request: Request) -> ModelInfo:
    return model_info(_model(request))


@app.post("/predict", response_model=Prediction)
def predict_one(patient: PatientFeatures, request: Request) -> Prediction:
    return predict(_model(request), [patient])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    return BatchResponse(predictions=predict(_model(request), batch.records))
