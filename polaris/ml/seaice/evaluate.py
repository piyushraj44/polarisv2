"""Evaluate the sea-ice ensemble on the held-out test split.

    python -m polaris.ml.seaice.evaluate
    python -m polaris.ml.seaice.evaluate --stride 3   # faster, fewer windows

Evaluates on the FULL grid, which is what the deployed service runs, and
scores the ensemble against persistence, climatology and damped persistence at
every lead day. Metrics are streamed through an accumulator, so memory does
not grow with the number of test windows.

Whatever comes out is what gets written. Sea ice is highly persistent, so
losing to persistence at lead day 1 is the expected result and is reported as
found.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta

import numpy as np
import torch

from polaris.config import settings
from polaris.data.preprocess import MasterStore
from polaris.logging_conf import get_logger, setup_logging
from polaris.ml import registry
from polaris.ml.datasets import Normaliser, valid_windows
from polaris.ml.seaice.baselines import (
    MetricAccumulator, climatology_forecast, damped_persistence_forecast,
    persistence_forecast, skill_score,
)
from polaris.ml.seaice.model import build_model

log = get_logger(__name__)
KIND = "seaice_convlstm"


def load_ensemble(version: str | None = None):
    resolved = registry.resolve(KIND, version)
    if resolved is None:
        raise FileNotFoundError(
            "No trained sea-ice model. Run `python -m polaris.ml.seaice.train` first.")
    directory, meta = resolved
    models = []
    for ckpt in sorted(directory.glob("seed_*.pt")):
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = blob["config"]
        model = build_model(
            cfg["horizon"], cfg["hidden_dims"], cfg.get("in_channels", 5),
            predict_delta=cfg.get("predict_delta", False),
            sic_mean=cfg.get("sic_mean", 0.0), sic_std=cfg.get("sic_std", 1.0))
        model.load_state_dict(blob["state_dict"])
        model.eval()
        models.append(model)
    norm = Normaliser.load(directory / "normaliser.json")
    return models, norm, directory, meta


@torch.no_grad()
def evaluate(version: str | None = None, stride: int = 1) -> dict:
    store = MasterStore()
    models, norm, directory, meta = load_ensemble(version)
    history, horizon = settings.history_len, settings.horizon_len

    splits = store.split_indices()
    windows = valid_windows(store, splits["test"], history, horizon)[::stride]
    if not windows:
        raise RuntimeError("No test windows available; check the split dates.")
    log.info("Evaluating %d ensemble member(s) on %d test windows (full grid)",
             len(models), len(windows))

    names = ["model", "persistence", "climatology", "damped_persistence"]
    accumulators = {n: MetricAccumulator(horizon) for n in names}
    ny, nx = store.valid_mask.shape
    per_window: list[dict] = []
    spread_by_lead = np.zeros(horizon)
    started = time.time()

    for count, t in enumerate(windows, start=1):
        init_index = t + history - 1
        init_date = store.dates[init_index]
        truth = np.stack([store.sic(t + history + k) for k in range(horizon)])

        window = store.patch(t, t + history, 0, ny, 0, nx)
        x = torch.from_numpy(norm.apply(window)).unsqueeze(0)
        members = np.stack([m.predict(x).squeeze(0).numpy() for m in models])
        mean = members.mean(axis=0)
        spread = members.std(axis=0) if len(models) > 1 else np.zeros_like(mean)
        mean[:, store.land_mask] = 0.0

        last_observed = store.sic(init_index)
        target_doys = [(init_date + timedelta(days=k)).timetuple().tm_yday
                       for k in range(1, horizon + 1)]
        forecasts = {
            "model": mean,
            "persistence": persistence_forecast(last_observed, horizon),
            "climatology": store.climatology_cube(target_doys),
            "damped_persistence": damped_persistence_forecast(
                last_observed, store.climatology_cube(target_doys), target_doys),
        }
        for name, field in forecasts.items():
            accumulators[name].update(field, truth, store.valid_mask)

        for lead in range(horizon):
            spread_by_lead[lead] += float(spread[lead][store.valid_mask].mean())

        per_window.append({
            "init_date": init_date.isoformat(),
            "model_rmse": float(np.sqrt(np.mean(
                (mean[:, store.valid_mask] - truth[:, store.valid_mask]) ** 2))),
            "persistence_rmse": float(np.sqrt(np.mean(
                (forecasts["persistence"][:, store.valid_mask]
                 - truth[:, store.valid_mask]) ** 2))),
        })

        if count % 25 == 0:
            log.info("  %d/%d windows (%.0fs)", count, len(windows), time.time() - started)

    n = len(windows)
    results = {
        "version": meta.version,
        "n_test_windows": n,
        "n_ensemble_members": len(models),
        "horizon_days": horizon,
        "test_period": [settings.test_start.isoformat(), settings.test_end.isoformat()],
        "data_source": meta.data_source,
        "overall": {name: acc.overall(n) for name, acc in accumulators.items()},
        "per_lead": {name: acc.per_lead(n) for name, acc in accumulators.items()},
        "mean_ensemble_spread_by_lead": (spread_by_lead / n).round(6).tolist(),
        "per_window": per_window,
    }

    model_overall = results["overall"]["model"]["rmse"]
    results["skill_vs"] = {
        name: round(skill_score(model_overall, results["overall"][name]["rmse"]), 4)
        for name in names if name != "model"
    }

    # Per-lead skill: where does the model actually start to win?
    results["skill_by_lead"] = []
    for lead in range(horizon):
        row = {"lead_day": lead + 1}
        m = results["per_lead"]["model"][lead]["rmse"]
        for name in names:
            if name == "model":
                continue
            row[f"skill_vs_{name}"] = round(
                skill_score(m, results["per_lead"][name][lead]["rmse"]), 4)
        results["skill_by_lead"].append(row)

    _log_table(results)

    out_path = directory / "test_evaluation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    meta.metrics = {
        **(meta.metrics or {}),
        "test_rmse": model_overall,
        "test_mae": results["overall"]["model"]["mae"],
        "test_edge_f1": results["overall"]["model"]["edge_f1"],
        "test_iiee_km2": results["overall"]["model"]["iiee_km2"],
        "test_skill_vs": results["skill_vs"],
        "n_test_windows": n,
    }
    registry.save_artifact(KIND, meta.version,
                           {p.name: p for p in directory.iterdir() if p.is_file()},
                           meta)
    registry.sync_to_database()
    log.info("Wrote %s and updated the registry.", out_path.name)
    return results


def _log_table(results: dict) -> None:
    log.info("")
    log.info("Sea-ice test results, %d windows, full grid, %s to %s",
             results["n_test_windows"], *results["test_period"])
    log.info("%-22s %8s %8s %8s %12s", "model", "RMSE", "MAE", "edge F1", "IIEE km2")
    for name, row in results["overall"].items():
        log.info("%-22s %8.5f %8.5f %8.4f %12.0f",
                 name, row["rmse"], row["mae"], row["edge_f1"], row["iiee_km2"])
    log.info("")
    log.info("RMSE by lead day (positive skill = model beats the baseline)")
    header = f"{'lead':>5} {'model':>9} {'persist':>9} {'clim':>9} {'damped':>9}  {'skill vs persist':>17}"
    log.info(header)
    for lead in range(results["horizon_days"]):
        log.info("%5d %9.5f %9.5f %9.5f %9.5f  %17.3f",
                 lead + 1,
                 results["per_lead"]["model"][lead]["rmse"],
                 results["per_lead"]["persistence"][lead]["rmse"],
                 results["per_lead"]["climatology"][lead]["rmse"],
                 results["per_lead"]["damped_persistence"][lead]["rmse"],
                 results["skill_by_lead"][lead]["skill_vs_persistence"])
    log.info("")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--stride", type=int, default=1,
                        help="Evaluate every Nth test window.")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    evaluate(args.version, args.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
