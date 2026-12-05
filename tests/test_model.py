import json

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

from riskmodel.adaboost_svm import AdaBoostSVM
from riskmodel.features import FEATURES, ZeroAsMissing, load_dataset
from riskmodel.train import ROOT, gmean


def test_dataset_loads_with_expected_shape():
    X, y = load_dataset(ROOT / "data" / "pima.csv")
    assert list(X.columns) == FEATURES
    assert X.shape == (768, 8)
    assert set(np.unique(y)) == {0, 1}
    assert y.sum() == 268  # positives


def test_zero_as_missing_only_touches_listed_columns():
    row = np.array([[0, 0, 70, 0, 0, 30.0, 0.5, 40]], dtype=float)
    out = ZeroAsMissing().transform(row)
    assert out[0, FEATURES.index("pregnancies")] == 0  # 0 pregnancies is valid
    assert np.isnan(out[0, FEATURES.index("glucose")])
    assert np.isnan(out[0, FEATURES.index("insulin")])
    assert out[0, FEATURES.index("blood_pressure")] == 70


def test_gmean_perfect_and_worst():
    y = np.array([0, 0, 1, 1])
    assert gmean(y, y) == 1.0
    assert gmean(y, np.zeros(4)) == 0.0


def test_adaboost_svm_is_sklearn_compatible_and_learns():
    X, y = make_classification(n_samples=300, weights=[0.8, 0.2], random_state=0)
    model = clone(AdaBoostSVM(n_estimators=5)).fit(X, y)
    assert set(model.predict(X)) <= {0, 1}
    assert (model.predict(X) == y).mean() > 0.7
    assert model.decision_function(X).shape == (300,)


def test_adaboost_svm_rejects_multiclass():
    X, y = make_classification(n_samples=90, n_classes=3, n_informative=4, random_state=0)
    with pytest.raises(ValueError):
        AdaBoostSVM().fit(X, y)


def test_training_writes_versioned_artifact(trained_models_dir):
    version = (trained_models_dir / "LATEST").read_text().strip()
    folder = trained_models_dir / version
    assert (folder / "model.joblib").exists()
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["features"] == FEATURES
    assert 0.1 <= meta["threshold"] <= 0.9
    assert set(meta["cv_comparison"]) == {"logistic_regression", "class_weighted_svm", "adaboost_svm"}
    assert meta["selected_out_of_fold_metrics"]["roc_auc"] > 0.75  # quality gate
