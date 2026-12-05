"""Prediction logic, independent of the web framework (easy to unit-test)."""

from __future__ import annotations

from riskmodel.registry import LoadedModel
from riskmodel.schemas import ModelInfo, PatientFeatures, Prediction


def predict(model: LoadedModel, records: list[PatientFeatures]) -> list[Prediction]:
    probs = model.predict_proba([r.model_dump() for r in records])
    return [
        Prediction(
            probability=round(float(p), 4),
            label="high_risk" if p >= model.threshold else "low_risk",
            threshold=model.threshold,
            model_version=model.version,
        )
        for p in probs
    ]


def model_info(model: LoadedModel) -> ModelInfo:
    m = model.metadata
    return ModelInfo(
        model_version=m["model_version"],
        model_name=m["model_name"],
        threshold=m["threshold"],
        features=m["features"],
        trained_at=m["trained_at"],
        training_rows=m["training_rows"],
        metrics=m["selected_out_of_fold_metrics"],
    )
