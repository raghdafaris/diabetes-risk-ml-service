"""AdaBoost with RBF-SVM base learners, written from scratch.

Discrete AdaBoost (Freund & Schapire) for binary labels. Each round fits an
RBF SVM on the current sample weights, measures the weighted training error
and up-weights the samples it got wrong.

Optional "weak learner" mode follows Li, Wang & Sung (2008): start with a wide
RBF kernel (a deliberately weak SVM) and narrow it only when a round is no
better than chance. Optional balanced initial weights give each class the same
total weight, which helps the minority class.

Ported from https://github.com/raghdafaris/adaboost-svm-imbalanced-data and
made scikit-learn compatible so it can sit inside a Pipeline and be cloned
during cross-validation.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted, validate_data


class AdaBoostSVM(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 20,
        C: float = 1.0,
        gamma: str | float = "scale",
        weak_learner: bool = True,
        sigma_init: float = 10.0,
        sigma_min: float = 0.5,
        sigma_step: float = 0.5,
        balanced_init: bool = True,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.C = C
        self.gamma = gamma
        self.weak_learner = weak_learner
        self.sigma_init = sigma_init
        self.sigma_min = sigma_min
        self.sigma_step = sigma_step
        self.balanced_init = balanced_init
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y, reset=True)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("AdaBoostSVM supports binary labels only")
        y_pm = np.where(y == self.classes_[1], 1, -1)

        n = len(y_pm)
        if self.balanced_init:
            w = np.where(y_pm == 1, 0.5 / np.sum(y_pm == 1), 0.5 / np.sum(y_pm == -1))
        else:
            w = np.full(n, 1.0 / n)

        self.learners_, self.alphas_, self.errors_ = [], [], []
        eps = 1e-10
        sigma = self.sigma_init
        rounds = 0
        while rounds < self.n_estimators:
            gamma = 1.0 / (2 * sigma**2) if self.weak_learner else self.gamma
            clf = SVC(kernel="rbf", C=self.C, gamma=gamma, random_state=self.random_state)
            # Scale weights to average 1 so the effective C stays comparable.
            clf.fit(X, y_pm, sample_weight=w * n)
            pred = clf.predict(X)
            err = np.sum(w[pred != y_pm]) / np.sum(w)

            if err >= 0.5 and self.weak_learner and sigma - self.sigma_step >= self.sigma_min:
                sigma -= self.sigma_step  # too weak: narrow the kernel and retry
                continue
            if err >= 0.5:  # no better than chance: stop boosting
                if not self.learners_:
                    self.learners_.append(clf)
                    self.alphas_.append(1.0)
                    self.errors_.append(err)
                break

            alpha = 0.5 * np.log((1 - err + eps) / (err + eps))
            self.learners_.append(clf)
            self.alphas_.append(alpha)
            self.errors_.append(err)
            rounds += 1
            if err < eps:
                break
            w = w * np.exp(-alpha * y_pm * pred)
            w = w / np.sum(w)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "learners_")
        X = validate_data(self, X, reset=False)
        scores = np.zeros(X.shape[0])
        for a, clf in zip(self.alphas_, self.learners_, strict=True):
            scores += a * clf.predict(X)
        return scores

    def predict(self, X):
        s = self.decision_function(X)
        return np.where(s >= 0, self.classes_[1], self.classes_[0])
