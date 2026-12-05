import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXAMPLE = {
    "pregnancies": 2,
    "glucose": 138,
    "blood_pressure": 62,
    "skin_thickness": 35,
    "insulin": 0,
    "bmi": 33.6,
    "diabetes_pedigree": 0.127,
    "age": 47,
}


@pytest.fixture(scope="session")
def trained_models_dir(tmp_path_factory):
    """Train once per test session into a temporary registry."""
    from riskmodel.train import main

    out = tmp_path_factory.mktemp("models")
    main(["--data", str(ROOT / "data" / "pima.csv"), "--models-dir", str(out), "--repeats", "1"])
    return out


@pytest.fixture(scope="session")
def loaded_model(trained_models_dir):
    from riskmodel.registry import load_model

    return load_model(trained_models_dir)


@pytest.fixture
def example():
    return dict(EXAMPLE)
