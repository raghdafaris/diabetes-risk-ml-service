"""Load a versioned model from the local model registry (models/<version>/)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from riskmodel.features import FEATURES

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class LoadedModel:
    model: object
    metadata: dict

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    def predict_proba(self, rows: list[dict]) -> np.ndarray:
        frame = pd.DataFrame(rows, columns=FEATURES).astype(float)
        return self.model.predict_proba(frame)[:, 1]


def resolve_version(models_dir: Path, version: str | None = None) -> str:
    version = version or os.getenv("MODEL_VERSION")
    if version:
        return version
    latest = models_dir / "LATEST"
    if not latest.exists():
        raise FileNotFoundError(
            f"No trained model found in {models_dir}. Run `python -m riskmodel.train` first."
        )
    return latest.read_text().strip()


def load_model(models_dir: Path | str | None = None, version: str | None = None) -> LoadedModel:
    models_dir = Path(models_dir or os.getenv("MODELS_DIR") or DEFAULT_MODELS_DIR)
    version = resolve_version(models_dir, version)
    folder = models_dir / version
    metadata = json.loads((folder / "metadata.json").read_text())
    if metadata.get("features") != FEATURES:
        raise ValueError("Model was trained on a different feature list than this code expects")
    return LoadedModel(model=joblib.load(folder / "model.joblib"), metadata=metadata)
