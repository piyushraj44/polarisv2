"""Train the sea-ice ConvLSTM ensemble.

Run:
    python -m polaris.ml.seaice.train                 # 3-seed ensemble
    python -m polaris.ml.seaice.train --seeds 13      # single model, quick
    python -m polaris.ml.seaice.train --epochs 4 --steps-per-epoch 24   # smoke

Protocol
--------
* Chronological train/val/test. Never randomised: adjacent days on a sea-ice
  grid are nearly identical, so a random split leaks the answer.
* Normalisation statistics, the day-of-year climatology, the activity map and
  the patch positions are all derived from the TRAIN split only.
* Model selection is on validation RMSE, evaluated on the full grid, not on
  patches, because the full grid is what the deployed service runs.
* Each seed is trained independently. The ensemble mean is the forecast and
  the per-cell spread across seeds is the uncertainty band.

Whatever the evaluation produces is what gets reported. If the model loses to
persistence at short lead, that goes in the metrics table unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from polaris.config import settings
from polaris.data.preprocess import CHANNELS, MasterStore
from polaris.logging_conf import get_logger, setup_logging
from polaris.ml import registry
from polaris.ml.datasets import (
    Normaliser, SeaIceFullGridDataset, SeaIcePatchDataset, activity_map,
    candidate_positions, fit_normaliser, valid_windows,
)
from polaris.ml.seaice.baselines import MetricAccumulator
from polaris.ml.seaice.model import MaskedIceLoss, build_model

log = get_logger(__name__)

KIND = "seaice_convlstm"


def _set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(False)  # CPU convs are already stable enough


def train_one_seed(
    store: MasterStore,
    norm: Normaliser,
    positions: list[tuple[int, int]],
    train_windows: list[int],
    val_dataset: SeaIceFullGridDataset,
    seed: int,
    epochs: int,
    steps_per_epoch: int,
    out_dir: Path,
) -> dict:
    """Train a single model. Returns its training record."""
    _set_determinism(seed)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    history, horizon = settings.history_len, settings.horizon_len
    n_samples = steps_per_epoch * settings.batch_size

    dataset = SeaIcePatchDataset(
        store, train_windows, positions, norm,
        history=history, horizon=horizon, patch=settings.patch_size,
        n_samples=n_samples, seed=seed,
    )
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=False,
                        num_workers=settings.num_workers, drop_last=True)

    sic_index = CHANNELS.index("sic")
    model = build_model(horizon, settings.convlstm_hidden_dims,
                        sic_mean=float(norm.mean[sic_index]),
                        sic_std=float(norm.std[sic_index]))
    loss_fn = MaskedIceLoss(edge_weight=settings.edge_loss_weight)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=max(epochs, 1), eta_min=settings.learning_rate * 0.05)

    log.info("seed=%d | %s parameters=%d | %d train windows, %d positions",
             seed, settings.convlstm_hidden_dims, model.n_parameters,
             len(train_windows), len(positions))

    best_rmse = float("inf")
    best_state: dict | None = None
    history_rows: list[dict] = []
    ckpt = out_dir / f"seed_{seed}.pt"

    for epoch in range(1, epochs + 1):
        dataset.set_epoch(epoch)
        model.train()
        started = time.time()
        agg = {"loss": 0.0, "mse": 0.0, "edge_l1": 0.0}
        n_batches = 0

        for x, y, valid in loader:
            optimiser.zero_grad(set_to_none=True)
            pred = model(x)
            loss, parts = loss_fn(pred, y, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            for k in agg:
                agg[k] += parts[k]
            n_batches += 1

        scheduler.step()
        for k in agg:
            agg[k] /= max(n_batches, 1)

        val = evaluate_on_full_grid(model, val_dataset, store)
        row = {
            "seed": seed, "epoch": epoch,
            "train_loss": round(agg["loss"], 6),
            "train_mse": round(agg["mse"], 6),
            "train_edge_l1": round(agg["edge_l1"], 6),
            "val_rmse": round(val["rmse"], 6),
            "val_mae": round(val["mae"], 6),
            "val_edge_f1": round(val["edge_f1"], 6),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "seconds": round(time.time() - started, 1),
        }
        history_rows.append(row)
        log.info("seed=%d epoch %2d/%d | train %.5f | val RMSE %.5f F1 %.4f | %.0fs",
                 seed, epoch, epochs, agg["loss"], val["rmse"], val["edge_f1"],
                 row["seconds"])

        if val["rmse"] < best_rmse:
            best_rmse = val["rmse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "config": model.config(),
                        "seed": seed, "val_rmse": best_rmse}, ckpt)

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"seed": seed, "checkpoint": ckpt, "best_val_rmse": best_rmse,
            "history": history_rows, "model": model}


@torch.no_grad()
def evaluate_on_full_grid(
    model, dataset: SeaIceFullGridDataset, store: MasterStore
) -> dict[str, float]:
    """Aggregate metrics over every window in `dataset`, on the full grid.

    Streams through the accumulator rather than buffering predictions, so the
    memory cost is independent of how many windows are evaluated.
    """
    model.eval()
    acc = MetricAccumulator(dataset.horizon)
    for i in range(len(dataset)):
        x, y, _ = dataset[i]
        pred = model.predict(x.unsqueeze(0)).squeeze(0).numpy()
        acc.update(pred, y.numpy(), store.valid_mask)
    return acc.overall(len(dataset))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the sea-ice ConvLSTM ensemble.")
    parser.add_argument("--epochs", type=int, default=settings.epochs)
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--seeds", type=str, default=settings.ensemble_seeds)
    parser.add_argument("--val-stride", type=int, default=6,
                        help="Evaluate every Nth validation window during training.")
    parser.add_argument("--patch-step", type=int, default=8)
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)
    seeds = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]

    store = MasterStore()
    splits = store.split_indices()
    history, horizon = settings.history_len, settings.horizon_len
    log.info("Store: %d days %s..%s | sic=%s forcing=%s",
             len(store), *store.date_range(),
             store.sic_source.value, store.forcing_source.value)

    norm = fit_normaliser(store, splits["train"])
    activity = activity_map(store, splits["train"])
    positions = candidate_positions(store, activity, settings.patch_size,
                                    step=args.patch_step)

    train_windows = valid_windows(store, splits["train"], history, horizon)
    val_windows = valid_windows(store, splits["val"], history, horizon)
    test_windows = valid_windows(store, splits["test"], history, horizon)
    log.info("Windows: train=%d val=%d test=%d",
             len(train_windows), len(val_windows), len(test_windows))
    if not train_windows or not val_windows:
        log.error("Not enough contiguous days to build windows. Check the splits.")
        return 1

    val_dataset = SeaIceFullGridDataset(store, val_windows, norm, history, horizon,
                                        stride=args.val_stride)
    log.info("Validating on %d full-grid windows per epoch", len(val_dataset))

    version = registry.new_version()
    work_dir = registry.artifact_dir(KIND, version)
    work_dir.mkdir(parents=True, exist_ok=True)

    results = []
    all_history: list[dict] = []
    started = time.time()
    for seed in seeds:
        result = train_one_seed(store, norm, positions, train_windows, val_dataset,
                                seed, args.epochs, args.steps_per_epoch, work_dir)
        results.append(result)
        all_history.extend(result["history"])

    norm.save(work_dir / "normaliser.json")
    (work_dir / "training_history.json").write_text(
        json.dumps(all_history, indent=2), encoding="utf-8")
    np.save(work_dir / "activity_map.npy", activity)

    meta = registry.ArtifactMeta(
        kind=KIND,
        version=version,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        hyperparameters={
            "hidden_dims": settings.convlstm_hidden_dims,
            "history_len": history, "horizon_len": horizon,
            "patch_size": settings.patch_size, "batch_size": settings.batch_size,
            "epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch,
            "learning_rate": settings.learning_rate,
            "edge_loss_weight": settings.edge_loss_weight,
            "seeds": seeds, "optimiser": "AdamW", "scheduler": "CosineAnnealingLR",
        },
        metrics={
            "best_val_rmse_per_seed": {str(r["seed"]): r["best_val_rmse"] for r in results},
            "mean_best_val_rmse": float(np.mean([r["best_val_rmse"] for r in results])),
        },
        train_rows=len(train_windows) * args.steps_per_epoch * settings.batch_size,
        data_source=store.sic_source.value,
        notes=(f"Chronological split. Train {settings.train_start}..{settings.train_end}, "
               f"val {settings.val_start}..{settings.val_end}, "
               f"test {settings.test_start}..{settings.test_end}. "
               f"{len(test_windows)} test windows held out for final evaluation."),
    )
    files = {p.name: p for p in work_dir.glob("seed_*.pt")}
    files["normaliser.json"] = work_dir / "normaliser.json"
    files["training_history.json"] = work_dir / "training_history.json"
    files["activity_map.npy"] = work_dir / "activity_map.npy"
    registry.save_artifact(KIND, version, files, meta)
    registry.sync_to_database()

    log.info("Trained %d model(s) in %.1f min. Version %s. Mean best val RMSE %.5f",
             len(results), (time.time() - started) / 60, version,
             meta.metrics["mean_best_val_rmse"])
    log.info("Next: python -m polaris.ml.seaice.evaluate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
