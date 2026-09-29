"""Torch datasets and normalisation for the sea-ice forecast model.

Sampling strategy
-----------------
The model is fully convolutional, so it trains on small random space-time
patches and runs inference on the full grid. Two filters decide where patches
may be taken from:

  * coverage - at least half the patch must be ocean inside the analysis
    domain, otherwise the batch is mostly land and the gradient is wasted,
  * activity - the patch must sit somewhere the ice actually varies. A patch
    in the permanent interior pack, or one far north where concentration is
    zero all year, is trivially predictable and teaches the network nothing.
    Activity is the per-cell temporal standard deviation of concentration over
    the training split.

Both filters are computed once from the training split only.

Windows never straddle a split boundary, and a window is only valid if its
history and its target days are calendar-consecutive. That is what keeps the
chronological split honest: no target day ever appears in another split's
input window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import json
import numpy as np
import torch
from torch.utils.data import Dataset

from polaris.data.preprocess import CHANNELS, MasterStore
from polaris.logging_conf import get_logger

log = get_logger(__name__)


@dataclass
class Normaliser:
    """Per-channel standardisation, fitted on the training split only."""

    mean: np.ndarray   # (C,)
    std: np.ndarray    # (C,)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """x: (..., C, h, w) -> standardised, same shape."""
        m = self.mean.reshape(1, -1, 1, 1).astype(np.float32)
        s = self.std.reshape(1, -1, 1, 1).astype(np.float32)
        return ((x - m) / s).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "channels": list(CHANNELS)}

    @classmethod
    def from_dict(cls, d: dict) -> "Normaliser":
        return cls(np.asarray(d["mean"], dtype=np.float32),
                   np.asarray(d["std"], dtype=np.float32))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Normaliser":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def fit_normaliser(store: MasterStore, train_idx: list[int], stride: int = 5) -> Normaliser:
    """Channel statistics over valid ocean cells of the training split.

    Uses every `stride`-th training day; with hundreds of days and ~83 000
    valid cells each, that is far more than enough for a stable mean and
    standard deviation, and it keeps peak memory tiny.
    """
    valid = store.valid_mask
    sums = np.zeros(len(CHANNELS), dtype=np.float64)
    sqs = np.zeros(len(CHANNELS), dtype=np.float64)
    count = 0

    for i in train_idx[::stride]:
        chans = store.channels_at(i)
        vals = chans[:, valid]
        sums += vals.sum(axis=1)
        sqs += (vals.astype(np.float64) ** 2).sum(axis=1)
        count += vals.shape[1]

    mean = sums / count
    var = np.maximum(sqs / count - mean ** 2, 1e-8)
    std = np.sqrt(var)
    log.info("Normaliser fitted on %d training days: mean=%s std=%s",
             len(train_idx[::stride]),
             np.round(mean, 3).tolist(), np.round(std, 3).tolist())
    return Normaliser(mean.astype(np.float32), std.astype(np.float32))


# --------------------------------------------------------------- positions ---
def activity_map(store: MasterStore, train_idx: list[int], stride: int = 7) -> np.ndarray:
    """Per-cell temporal standard deviation of SIC over the training split."""
    picks = train_idx[::stride]
    n = len(picks)
    total = np.zeros(store.valid_mask.shape, dtype=np.float64)
    sq = np.zeros_like(total)
    for i in picks:
        frame = store.sic(i)
        total += frame
        sq += frame.astype(np.float64) ** 2
    mean = total / n
    return np.sqrt(np.maximum(sq / n - mean ** 2, 0.0)).astype(np.float32)


def candidate_positions(
    store: MasterStore,
    activity: np.ndarray,
    patch: int,
    step: int = 8,
    min_coverage: float = 0.5,
    min_activity: float = 0.06,
) -> list[tuple[int, int]]:
    """Top-left corners of patches worth training on."""
    ny, nx = store.valid_mask.shape
    valid = store.valid_mask.astype(np.float32)
    out: list[tuple[int, int]] = []
    for r in range(0, ny - patch + 1, step):
        for c in range(0, nx - patch + 1, step):
            v = valid[r:r + patch, c:c + patch]
            if v.mean() < min_coverage:
                continue
            a = activity[r:r + patch, c:c + patch]
            if float(a[v > 0].mean() if (v > 0).any() else 0.0) < min_activity:
                continue
            out.append((r, c))
    if not out:
        raise RuntimeError(
            "No training patches passed the coverage/activity filters. "
            "Lower min_activity or min_coverage."
        )
    log.info("%d candidate patch positions (patch=%d, step=%d)", len(out), patch, step)
    return out


def valid_windows(
    store: MasterStore, indices: list[int], history: int, horizon: int
) -> list[int]:
    """Window start indices whose history+target days are all consecutive.

    A window starting at t consumes store indices t .. t+history+horizon-1. It
    is accepted only when every one of those indices is inside `indices` and
    the calendar dates step by exactly one day, so a gap in the record can
    never be silently bridged.
    """
    allowed = set(indices)
    span = history + horizon
    out: list[int] = []
    for t in indices:
        window = range(t, t + span)
        if window[-1] >= len(store):
            continue
        if any(i not in allowed for i in window):
            continue
        dates = [store.dates[i] for i in window]
        if any((dates[k + 1] - dates[k]).days != 1 for k in range(span - 1)):
            continue
        out.append(t)
    return out


# ---------------------------------------------------------------- datasets ---
class SeaIcePatchDataset(Dataset):
    """Random space-time patches for training.

    Each item is
        x      [history, C, patch, patch]  standardised inputs
        y      [horizon, patch, patch]     target concentration in [0, 1]
        valid  [1, patch, patch]           ocean mask for the loss
    """

    def __init__(
        self,
        store: MasterStore,
        windows: list[int],
        positions: list[tuple[int, int]],
        normaliser: Normaliser,
        history: int,
        horizon: int,
        patch: int,
        n_samples: int,
        seed: int = 0,
    ) -> None:
        if not windows:
            raise ValueError("No valid windows for this split; check the date ranges.")
        self.store = store
        self.windows = windows
        self.positions = positions
        self.norm = normaliser
        self.history = history
        self.horizon = horizon
        self.patch = patch
        self.n_samples = n_samples
        self.seed = seed
        self.epoch = 0
        self._plan = self._make_plan(seed)

    def _make_plan(self, seed: int) -> list[tuple[int, int, int]]:
        rng = np.random.default_rng(seed)
        w = rng.integers(0, len(self.windows), size=self.n_samples)
        p = rng.integers(0, len(self.positions), size=self.n_samples)
        return [(self.windows[int(a)], *self.positions[int(b)]) for a, b in zip(w, p)]

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle deterministically so each epoch sees different patches."""
        self.epoch = epoch
        self._plan = self._make_plan(self.seed + 1013 * epoch)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, i: int):
        t, r, c = self._plan[i]
        return _make_sample(self.store, self.norm, t, r, c,
                            self.patch, self.patch, self.history, self.horizon)


class SeaIceFullGridDataset(Dataset):
    """Whole-grid windows, for validation and final evaluation.

    The model is fully convolutional, so evaluating on the full 332x316 grid
    is exactly what the deployed service does. Patch metrics would flatter the
    model by excluding the hard, mostly-land or mostly-open-ocean regions.
    """

    def __init__(
        self,
        store: MasterStore,
        windows: list[int],
        normaliser: Normaliser,
        history: int,
        horizon: int,
        stride: int = 1,
    ) -> None:
        self.store = store
        self.windows = windows[::stride]
        self.norm = normaliser
        self.history = history
        self.horizon = horizon
        self.ny, self.nx = store.valid_mask.shape

    def __len__(self) -> int:
        return len(self.windows)

    def window_date(self, i: int):
        """Initialisation date: the last day of the input history."""
        return self.store.dates[self.windows[i] + self.history - 1]

    def __getitem__(self, i: int):
        t = self.windows[i]
        return _make_sample(self.store, self.norm, t, 0, 0,
                            self.ny, self.nx, self.history, self.horizon)


def _make_sample(
    store: MasterStore,
    norm: Normaliser,
    t: int,
    r: int,
    c: int,
    h: int,
    w: int,
    history: int,
    horizon: int,
):
    raw = store.patch(t, t + history + horizon, r, r + h, c, c + w)  # (T,C,h,w)
    x = norm.apply(raw[:history])
    sic_channel = CHANNELS.index("sic")
    y = raw[history:, sic_channel]                                    # (horizon,h,w)
    valid = store.valid_mask[r:r + h, c:c + w][None, ...].astype(np.float32)
    return (torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(valid))
