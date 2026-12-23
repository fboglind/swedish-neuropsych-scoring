"""prediction.py: how well MoCA and MMSE can be predicted for new people (D8).

Ridge and SVR with the parameter grids of the thesis (scripts/svf_linz_regression.py), in 5-fold
cross-validation repeated 10 times. Scaling and tuning happen inside the folds, and there is no
correlation filter. The feature sets build on each other:

    A   the covariates
    B   A, the ordinary BNT score and svf_score
    C   B, don't-knows, closeness and the four SVF measures

A, B and C are compared on the same people and the same folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .analysis import OUTCOME, Settings, main_arguments
from .scores import SVF_MEASURES

FOLDS, REPEATS, TUNING_FOLDS, BOOTSTRAPS = 5, 10, 3, 1000
METHODS = {
    "Ridge": (Ridge(), {"ridge__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}),
    "SVR": (SVR(kernel="rbf"), {"svr__C": [0.1, 1, 10, 100],
                                "svr__gamma": ["scale", "auto", 0.01, 0.1, 1.0]}),
}
COLUMNS = ["outcome", "method", "features", "n_features", "n", "mae", "mae_training_mean",
           "c_minus_b", "ci_low", "ci_high", "note"]


def feature_sets(settings: Settings) -> dict[str, list[str]]:
    main = main_arguments(settings)
    a = list(settings.covariates)
    b = [*a, main["ordinary"], "svf_score"]
    return {"A": a, "B": b, "C": [*b, "dont_knows", main["closeness"], *SVF_MEASURES]}


def prediction_table(people: pd.DataFrame, settings: Settings, seed: int) -> pd.DataFrame:
    """One row per outcome, method and feature set. MAE is the mean absolute error in points.

    ``mae_training_mean`` is the error of always predicting the mean of the
    training folds. ``c_minus_b`` is below 0 if the measures of this phase help.
    """
    sets = feature_sets(settings)
    rows = []
    for outcome in (OUTCOME[settings.education_point], "mmse"):
        complete = people[[outcome, *sets["C"]]].dropna()
        enough = len(complete) >= settings.min_persons
        y = complete[outcome].to_numpy(float)
        folds = list(RepeatedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=seed)
                     .split(y)) if enough else []
        for method in METHODS:
            errors = {}
            for name, features in sets.items():
                row = {"outcome": outcome, "method": method, "features": name,
                       "n_features": len(features), "n": len(complete)}
                if enough:
                    x = complete[features].to_numpy(float)
                    errors[name] = held_out_errors(x, y, method, folds, seed)
                    row |= {"mae": errors[name].mean(),
                            "mae_training_mean": training_mean_errors(y, folds).mean()}
                    if name == "C":
                        row |= difference(errors["C"], errors["B"], seed)
                else:
                    row["note"] = f"not run: fewer than {settings.min_persons} people"
                rows.append(row)
    return pd.DataFrame(rows).reindex(columns=COLUMNS).astype({"note": object}).fillna({"note": ""})


def held_out_errors(x: np.ndarray, y: np.ndarray, method: str, folds: list, seed: int) -> np.ndarray:
    """Per person, the absolute error of the held-out predictions, averaged over the repeats."""
    estimator, grid = METHODS[method]
    tuned = GridSearchCV(make_pipeline(StandardScaler(), estimator), grid,
                         cv=KFold(TUNING_FOLDS, shuffle=True, random_state=seed),
                         scoring="neg_mean_absolute_error")
    total = np.zeros(len(y))
    for train, test in folds:
        total[test] += np.abs(y[test] - tuned.fit(x[train], y[train]).predict(x[test]))
    return total * FOLDS / len(folds)


def training_mean_errors(y: np.ndarray, folds: list) -> np.ndarray:
    total = np.zeros(len(y))
    for train, test in folds:
        total[test] += np.abs(y[test] - y[train].mean())
    return total * FOLDS / len(folds)


def difference(c: np.ndarray, b: np.ndarray, seed: int) -> dict[str, float]:
    """C minus B, with a 95% CI from resampling people. The models are not fitted again."""
    gain = c - b
    people = np.random.default_rng(seed).integers(0, len(gain), size=(BOOTSTRAPS, len(gain)))
    low, high = np.percentile(gain[people].mean(axis=1), [2.5, 97.5])
    return {"c_minus_b": gain.mean(), "ci_low": low, "ci_high": high}
