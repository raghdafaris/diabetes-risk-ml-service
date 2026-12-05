"""Train, compare and register the diabetes risk model.

Steps
1. Compare candidate models with repeated stratified 5-fold cross-validation.
   Preprocessing is fitted inside each fold, so nothing leaks from the test fold.
2. Select the candidate with the best mean G-mean, the metric that balances
   sensitivity (catching positives) and specificity (avoiding false alarms).
3. Pick a decision threshold that maximises G-mean on out-of-fold
   probabilities instead of using the default 0.5.
4. Fit the selected model on all data, wrapped in sigmoid calibration so the
   API returns real probabilities.
5. Save a versioned artifact (models/<version>/) with a metadata file
   (metrics, threshold, data hash, library versions) and update models/LATEST.

Usage:  python -m riskmodel.train [--data data/pima.csv] [--models-dir models]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC

from riskmodel import __version__ as package_version
from riskmodel.adaboost_svm import AdaBoostSVM
from riskmodel.features import FEATURES, load_dataset, make_pipeline

SEED = 42
ROOT = Path(__file__).resolve().parents[2]


def candidates() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "class_weighted_svm": SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        "adaboost_svm": AdaBoostSVM(
            n_estimators=20, weak_learner=True, balanced_init=True, random_state=SEED
        ),
    }


def gmean(y_true, y_pred) -> float:
    sens = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    spec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    return float(np.sqrt(sens * spec))


def scores(y_true, y_pred, y_score) -> dict[str, float]:
    return {
        "g_mean": gmean(y_true, y_pred),
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def decision_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compare(X, y, n_splits=5, n_repeats=3) -> dict[str, dict[str, float]]:
    """Mean and std of each metric per candidate, over repeated CV."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    results: dict[str, dict[str, float]] = {}
    for name, est in candidates().items():
        fold_scores = []
        for tr, te in cv.split(X, y):
            model = make_pipeline(sklearn.base.clone(est)).fit(X.iloc[tr], y[tr])
            y_pred = model.predict(X.iloc[te])
            fold_scores.append(scores(y[te], y_pred, decision_scores(model, X.iloc[te])))
        summary = {}
        for metric in fold_scores[0]:
            vals = np.array([f[metric] for f in fold_scores])
            summary[metric] = round(float(vals.mean()), 4)
            summary[f"{metric}_std"] = round(float(vals.std()), 4)
        results[name] = summary
        print(
            f"{name:22s} g_mean={summary['g_mean']:.3f}  sens={summary['sensitivity']:.3f}  "
            f"spec={summary['specificity']:.3f}  auc={summary['roc_auc']:.3f}"
        )
    return results


def calibrated(est):
    return CalibratedClassifierCV(make_pipeline(est), method="sigmoid", cv=5)


def tune_threshold(est, X, y) -> tuple[float, dict[str, float]]:
    """Threshold that maximises G-mean on out-of-fold calibrated probabilities."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(calibrated(est), X, y, cv=cv, method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    best = max(grid, key=lambda t: gmean(y, (proba >= t).astype(int)))
    return float(best), scores(y, (proba >= best).astype(int), proba)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "pima.csv")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--repeats", type=int, default=3, help="CV repeats for model comparison")
    args = parser.parse_args(argv)

    X, y = load_dataset(args.data)
    print(f"Loaded {len(y)} rows, positive rate {y.mean():.1%}\n")

    print("Model comparison (repeated stratified 5-fold CV, default threshold):")
    comparison = compare(X, y, n_repeats=args.repeats)
    best_name = max(comparison, key=lambda k: comparison[k]["g_mean"])
    print(f"\nSelected: {best_name}")

    best_est = candidates()[best_name]
    threshold, oof = tune_threshold(best_est, X, y)
    print(f"Tuned threshold: {threshold:.2f}  (out-of-fold G-mean {oof['g_mean']:.3f})")

    final = calibrated(best_est).fit(X, y)

    version = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = args.models_dir / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out / "model.joblib")
    metadata = {
        "model_version": version,
        "model_name": best_name,
        "package_version": package_version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": FEATURES,
        "threshold": threshold,
        "positive_label": "diabetes",
        "training_rows": int(len(y)),
        "positive_rate": round(float(y.mean()), 4),
        "data_sha256": file_sha256(args.data),
        "cv_comparison": comparison,
        "selected_out_of_fold_metrics": {k: round(v, 4) for k, v in oof.items()},
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (args.models_dir / "LATEST").write_text(version + "\n")
    print(f"\nSaved model to {out}")
    return out


if __name__ == "__main__":
    main()
