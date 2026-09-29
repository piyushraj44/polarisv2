"""Reference forecasts and evaluation metrics for sea-ice concentration.

Any claim that a learned model "works" is meaningless without these. Sea ice
is extremely persistent day to day: yesterday's map is already an excellent
forecast of tomorrow's, and a model that cannot beat it has learned nothing
useful. Two baselines are therefore mandatory and always reported alongside
the model:

  persistence   the last observed map, held constant across every lead day.
                Very hard to beat at short lead, degrades with lead time.
  climatology   the training-split mean map for the target day of year.
                Weak at short lead, but it does not degrade, so it eventually
                overtakes persistence.

A useful model should sit below persistence at long lead and below
climatology everywhere. Where it does not, we say so.

Metrics
-------
RMSE, MAE       concentration units, over valid ocean cells only.
Ice-edge F1     treating SIC > 0.15 as "ice", the operational convention.
IIEE            Integrated Ice-Edge Error: the total area, in km^2, where
                forecast and observation disagree about the presence of ice.
                This is the number a navigator actually cares about, because
                it is the area where the chart would have been wrong.
"""

from __future__ import annotations

import numpy as np

from polaris.grid import get_grid

ICE_THRESHOLD = 0.15


def persistence_forecast(last_observed: np.ndarray, horizon: int) -> np.ndarray:
    """Hold the last observed map constant. Returns (horizon, ny, nx)."""
    return np.repeat(last_observed[None, ...], horizon, axis=0).astype(np.float32)


def climatology_forecast(
    climatology: np.ndarray, target_doys: list[int]
) -> np.ndarray:
    """Training-split day-of-year mean for each target day.

    `climatology` is (366, ny, nx); `target_doys` are 1-based days of year.
    """
    return np.stack([climatology[min(d, 366) - 1] for d in target_doys]).astype(np.float32)


def damped_persistence_forecast(
    last_observed: np.ndarray, climatology_cube: np.ndarray,
    target_doys: list[int], e_folding_days: float = 12.0,
) -> np.ndarray:
    """Persistence relaxing toward climatology with lead time.

    Included because it is the standard "hard" statistical baseline in
    seasonal sea-ice prediction: it inherits persistence's short-lead skill
    and climatology's long-lead stability, so beating it is a stronger claim
    than beating either alone.

    `climatology_cube` is the already-selected (horizon, ny, nx) climatology
    for the target days, decoded to concentration units. Pass
    `MasterStore.climatology_cube(target_doys)`, never the raw packed store
    array.
    """
    clim = np.asarray(climatology_cube, dtype=np.float32)
    if clim.shape[0] != len(target_doys):
        raise ValueError(
            f"climatology_cube has {clim.shape[0]} lead days but "
            f"{len(target_doys)} were requested")
    if float(np.nanmax(clim)) > 1.5:
        raise ValueError(
            "climatology_cube looks packed (values > 1.5). Decode it with "
            "MasterStore.climatology_cube() before passing it in.")
    out = np.empty_like(clim)
    for lead in range(clim.shape[0]):
        w = float(np.exp(-(lead + 1) / e_folding_days))
        out[lead] = w * last_observed + (1.0 - w) * clim[lead]
    return out.astype(np.float32)


# ---------------------------------------------------------------- metrics ---
def cell_area_km2() -> float:
    return (get_grid().cell_size_m / 1000.0) ** 2


def evaluate_forecast(
    pred: np.ndarray, truth: np.ndarray, valid: np.ndarray
) -> dict[str, float]:
    """Metrics for one (horizon, ny, nx) forecast against observation."""
    m = valid.astype(bool)
    p = pred[:, m]
    t = truth[:, m]
    diff = p - t

    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))

    p_ice = p > ICE_THRESHOLD
    t_ice = t > ICE_THRESHOLD
    tp = float(np.sum(p_ice & t_ice))
    fp = float(np.sum(p_ice & ~t_ice))
    fn = float(np.sum(~p_ice & t_ice))
    tn = float(np.sum(~p_ice & ~t_ice))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1.0)

    n_leads = pred.shape[0]
    iiee = (fp + fn) * cell_area_km2() / n_leads      # mean per lead day

    return {
        "rmse": rmse, "mae": mae, "bias": bias,
        "edge_precision": precision, "edge_recall": recall,
        "edge_f1": f1, "edge_accuracy": accuracy,
        "iiee_km2": float(iiee),
    }


def evaluate_per_lead(
    pred: np.ndarray, truth: np.ndarray, valid: np.ndarray
) -> list[dict[str, float]]:
    """Same metrics, broken out by lead day. Lead 1 is the first forecast day."""
    return [
        {"lead_day": lead + 1,
         **evaluate_forecast(pred[lead:lead + 1], truth[lead:lead + 1], valid)}
        for lead in range(pred.shape[0])
    ]


class MetricAccumulator:
    """Streaming metrics, so evaluation never holds every forecast in RAM.

    Evaluating 184 test windows at 7 lead days on the full grid would be
    ~540 MB of float32 predictions if buffered. Accumulating sums and
    confusion counts per window costs a few hundred bytes instead, and gives
    numerically identical results.
    """

    def __init__(self, horizon: int) -> None:
        self.horizon = horizon
        self._sq = np.zeros(horizon)
        self._abs = np.zeros(horizon)
        self._sum = np.zeros(horizon)
        self._n = np.zeros(horizon)
        self._tp = np.zeros(horizon)
        self._fp = np.zeros(horizon)
        self._fn = np.zeros(horizon)
        self._tn = np.zeros(horizon)

    def update(self, pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> None:
        """pred/truth: (horizon, ny, nx); valid: (ny, nx) boolean."""
        m = valid.astype(bool)
        for lead in range(self.horizon):
            p = pred[lead][m]
            t = truth[lead][m]
            d = p - t
            self._sq[lead] += float(np.sum(d ** 2))
            self._abs[lead] += float(np.sum(np.abs(d)))
            self._sum[lead] += float(np.sum(d))
            self._n[lead] += d.size
            pi, ti = p > ICE_THRESHOLD, t > ICE_THRESHOLD
            self._tp[lead] += float(np.sum(pi & ti))
            self._fp[lead] += float(np.sum(pi & ~ti))
            self._fn[lead] += float(np.sum(~pi & ti))
            self._tn[lead] += float(np.sum(~pi & ~ti))

    def _one(self, sq, ab, su, n, tp, fp, fn, tn, n_windows: int) -> dict[str, float]:
        n = max(n, 1.0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "rmse": float(np.sqrt(sq / n)),
            "mae": float(ab / n),
            "bias": float(su / n),
            "edge_precision": float(precision),
            "edge_recall": float(recall),
            "edge_f1": float(f1),
            "edge_accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1.0)),
            "iiee_km2": float((fp + fn) * cell_area_km2() / max(n_windows, 1)),
        }

    def per_lead(self, n_windows: int) -> list[dict[str, float]]:
        return [
            {"lead_day": lead + 1,
             **self._one(self._sq[lead], self._abs[lead], self._sum[lead],
                         self._n[lead], self._tp[lead], self._fp[lead],
                         self._fn[lead], self._tn[lead], n_windows)}
            for lead in range(self.horizon)
        ]

    def overall(self, n_windows: int) -> dict[str, float]:
        return self._one(
            self._sq.sum(), self._abs.sum(), self._sum.sum(), self._n.sum(),
            self._tp.sum(), self._fp.sum(), self._fn.sum(), self._tn.sum(),
            max(n_windows, 1) * self.horizon,
        )


def skill_score(model_rmse: float, reference_rmse: float) -> float:
    """Fractional RMSE reduction against a reference. Positive means better.

    1 - rmse_model / rmse_reference. A value of 0.10 means the model removed
    10% of the reference's error; a negative value means it is worse.
    """
    if reference_rmse <= 0:
        return 0.0
    return float(1.0 - model_rmse / reference_rmse)
