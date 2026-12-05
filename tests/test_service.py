import pytest
from pydantic import ValidationError

from riskmodel.registry import load_model
from riskmodel.schemas import PatientFeatures
from riskmodel.service import model_info, predict


def test_prediction_is_probability_with_label(loaded_model, example):
    [pred] = predict(loaded_model, [PatientFeatures(**example)])
    assert 0.0 <= pred.probability <= 1.0
    assert pred.label == ("high_risk" if pred.probability >= pred.threshold else "low_risk")
    assert pred.model_version == loaded_model.version


def test_higher_glucose_raises_risk(loaded_model, example):
    low = PatientFeatures(**{**example, "glucose": 85})
    high = PatientFeatures(**{**example, "glucose": 195})
    p_low, p_high = (p.probability for p in predict(loaded_model, [low, high]))
    assert p_high > p_low


def test_predictions_are_deterministic(loaded_model, example):
    a = predict(loaded_model, [PatientFeatures(**example)])[0].probability
    b = predict(loaded_model, [PatientFeatures(**example)])[0].probability
    assert a == b


@pytest.mark.parametrize("field,value", [("age", 5), ("glucose", -1), ("bmi", 500), ("pregnancies", 2.5)])
def test_invalid_inputs_are_rejected(example, field, value):
    with pytest.raises(ValidationError):
        PatientFeatures(**{**example, field: value})


def test_unknown_fields_are_rejected(example):
    with pytest.raises(ValidationError):
        PatientFeatures(**example, cholesterol=200)


def test_model_info(loaded_model):
    info = model_info(loaded_model)
    assert info.model_version == loaded_model.version
    assert "g_mean" in info.metrics


def test_missing_registry_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `python -m riskmodel.train`"):
        load_model(tmp_path)
