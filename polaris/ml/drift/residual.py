"""Learned residual for the hybrid iceberg-drift model.

Primary model: two `HistGradientBoostingRegressor`s, one for the eastward and
one for the northward residual velocity.

Why gradient boosting rather than the neural residual net of the original
IDRIFTNET paper. The supervised set here is a few thousand iceberg-days of
tabular features. At that scale a neural network overfits and is hard to
defend under questioning, while gradient boosting is the standard, well
understood choice: it trains in seconds, handles the mixed scales of the
feature set without any normalisation, is robust to the outliers that survive
track cleaning, and exposes permutation importances directly, which satisfies
the explainability requirement without bolting SHAP on afterwards.

A small MLP is trained alongside purely so the choice is evidenced rather than
asserted. It appears as a comparison row in the metrics table and is never
used for serving.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from polaris.logging_conf import get_logger
from polaris.ml.drift.features import FEATURE_COLUMNS, TARGET_COLUMNS

log = get_logger(__name__)


@dataclass
class DriftModelBundle:
    """A fitted residual model plus everything needed to reproduce it."""

    kind: str                       # "gbm" or "mlp"
    model_u: Any
    model_v: Any
    feature_columns: list[str]
    hyperparameters: dict
    metrics: dict

    def predict_residual(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (self.model_u.predict(features).astype(float),
                self.model_v.predict(features).astype(float))

    def save(self, directory: Path) -> None:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model_u, directory / f"{self.kind}_u.joblib")
        joblib.dump(self.model_v, directory / f"{self.kind}_v.joblib")
        (directory / f"{self.kind}_meta.json").write_text(json.dumps({
            "kind": self.kind,
            "feature_columns": self.feature_columns,
            "hyperparameters": self.hyperparameters,
            "metrics": self.metrics,
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, kind: str = "gbm") -> "DriftModelBundle":
        import joblib

        meta = json.loads((directory / f"{kind}_meta.json").read_text(encoding="utf-8"))
        return cls(
            kind=kind,
            model_u=joblib.load(directory / f"{kind}_u.joblib"),
            model_v=joblib.load(directory / f"{kind}_v.joblib"),
            feature_columns=meta["feature_columns"],
            hyperparameters=meta.get("hyperparameters", {}),
            metrics=meta.get("metrics", {}),
        )


def _xy(df, feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = df[feature_columns].to_numpy(dtype=np.float64)
    return x, df[TARGET_COLUMNS[0]].to_numpy(float), df[TARGET_COLUMNS[1]].to_numpy(float)


# --------------------------------------------------------- gradient boosting ---
GBM_GRID = [
    {"max_depth": 3, "learning_rate": 0.08, "max_iter": 300, "min_samples_leaf": 40},
    {"max_depth": 4, "learning_rate": 0.06, "max_iter": 400, "min_samples_leaf": 30},
    {"max_depth": 6, "learning_rate": 0.05, "max_iter": 400, "min_samples_leaf": 20},
    {"max_depth": None, "learning_rate": 0.05, "max_iter": 500, "min_samples_leaf": 20},
]


def train_gbm(train_df, val_df, feature_columns: list[str] | None = None) -> DriftModelBundle:
    """Fit the residual GBM, selecting hyperparameters on the validation split.

    Selection is on the combined u/v RMSE of the *residual*, which is the
    quantity the model is actually asked to produce. Trajectory-level ADE/FDE
    is reported afterwards by the evaluator, on the untouched test split.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    feature_columns = feature_columns or FEATURE_COLUMNS
    x_tr, u_tr, v_tr = _xy(train_df, feature_columns)
    x_va, u_va, v_va = _xy(val_df, feature_columns)

    best: tuple[float, dict, Any, Any] | None = None
    for params in GBM_GRID:
        mu = HistGradientBoostingRegressor(random_state=7, l2_regularization=1.0,
                                           early_stopping=False, **params)
        mv = HistGradientBoostingRegressor(random_state=7, l2_regularization=1.0,
                                           early_stopping=False, **params)
        mu.fit(x_tr, u_tr)
        mv.fit(x_tr, v_tr)
        rmse = float(np.sqrt(0.5 * (
            np.mean((mu.predict(x_va) - u_va) ** 2)
            + np.mean((mv.predict(x_va) - v_va) ** 2))))
        log.info("  GBM %s -> val residual RMSE %.5f m/s", params, rmse)
        if best is None or rmse < best[0]:
            best = (rmse, params, mu, mv)

    assert best is not None
    rmse, params, mu, mv = best
    log.info("GBM selected %s (val residual RMSE %.5f m/s)", params, rmse)
    return DriftModelBundle(
        kind="gbm", model_u=mu, model_v=mv, feature_columns=feature_columns,
        hyperparameters={**params, "l2_regularization": 1.0, "random_state": 7},
        metrics={"val_residual_rmse_ms": rmse},
    )


def train_mlp(train_df, val_df, feature_columns: list[str] | None = None) -> DriftModelBundle:
    """Fit the MLP comparison model. Reported, never served.

    Standardisation is inside the pipeline so the saved object is
    self-contained and cannot be applied to unscaled features by mistake.
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    feature_columns = feature_columns or FEATURE_COLUMNS
    x_tr, u_tr, v_tr = _xy(train_df, feature_columns)
    x_va, u_va, v_va = _xy(val_df, feature_columns)

    def make() -> Pipeline:
        return Pipeline([
            ("scale", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                 alpha=1e-3, learning_rate_init=2e-3,
                                 max_iter=600, early_stopping=True,
                                 n_iter_no_change=25, random_state=7)),
        ])

    mu, mv = make(), make()
    mu.fit(x_tr, u_tr)
    mv.fit(x_tr, v_tr)
    rmse = float(np.sqrt(0.5 * (
        np.mean((mu.predict(x_va) - u_va) ** 2)
        + np.mean((mv.predict(x_va) - v_va) ** 2))))
    log.info("MLP comparison -> val residual RMSE %.5f m/s", rmse)
    return DriftModelBundle(
        kind="mlp", model_u=mu, model_v=mv, feature_columns=feature_columns,
        hyperparameters={"hidden_layer_sizes": [64, 32], "alpha": 1e-3,
                         "max_iter": 600, "early_stopping": True, "random_state": 7},
        metrics={"val_residual_rmse_ms": rmse},
    )


# -------------------------------------------------------------- importance ---
def permutation_importance(
    bundle: DriftModelBundle, df, n_repeats: int = 5, seed: int = 11
) -> list[dict]:
    """Permutation importance on held-out data, averaged over u and v.

    Reported as the increase in residual RMSE when a feature is shuffled, so a
    larger number means the model relies on that feature more.
    """
    rng = np.random.default_rng(seed)
    x, u, v = _xy(df, bundle.feature_columns)
    base = float(np.sqrt(0.5 * (
        np.mean((bundle.model_u.predict(x) - u) ** 2)
        + np.mean((bundle.model_v.predict(x) - v) ** 2))))

    rows: list[dict] = []
    for j, name in enumerate(bundle.feature_columns):
        deltas = []
        for _ in range(n_repeats):
            shuffled = x.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            score = float(np.sqrt(0.5 * (
                np.mean((bundle.model_u.predict(shuffled) - u) ** 2)
                + np.mean((bundle.model_v.predict(shuffled) - v) ** 2))))
            deltas.append(score - base)
        rows.append({
            "feature": name,
            "importance_rmse_increase": float(np.mean(deltas)),
            "importance_std": float(np.std(deltas)),
        })
    rows.sort(key=lambda r: r["importance_rmse_increase"], reverse=True)
    return rows
