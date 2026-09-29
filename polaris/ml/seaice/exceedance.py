"""Calibrated chance that the ice is above a hull's limit when the ship is there.

    python -m polaris.ml.seaice.exceedance               # fit, then score on test
    python -m polaris.ml.seaice.exceedance --stride 7    # quick look, fewer windows

Why this exists
---------------
The sea-ice forecast is a 3-seed ensemble, and its spread is about nine to ten
times smaller than its measured error (`polaris.ml.besetment` has the table).
A probability read off it - "two of three members are above the limit" - is
therefore badly overconfident. This module does not try to repair the spread.
It measures, directly, how often the ice turned out to be above a limit given
what the forecast said:

    p = P(observed > L | forecast f, lead day k, month [, spread])

L is one of the ice-class limits the router enforces. f is the ensemble mean
exactly as the live service serves it (clipped to 0-1, float32). The table is
counted in bins of f 0.02 wide and made monotone in f by isotonic regression:
a heavier forecast never means a lower chance. It is scored once on the TEST
half-year, 2023-07-01..2023-12-31, which neither the model nor the table has
seen, and whatever that scoring says is written next to the table. The API
serves the two together.

The first fit, and why it was replaced
--------------------------------------
The first table was counted on the validation half-year alone (Jan-Jun 2023,
which the model did not train on), choosing among f alone, f with the 7-day
observed trend, and f with the ensemble spread. On the test half-year it beat
the yes/no reading of the forecast at every limit and lead, and was reliable
July to September, but it overstated the chance in October to December by up
to 0.3: the validation months are summer minimum and freeze-up, when the
forecast runs low, and have no melt season, when it runs high. That result is
kept beside the table (`exceedance_first_fit.json`) and in it.

So the table is now counted per calendar month on forecasts from 2021-01 to
2023-06: the model's training years as well as validation, because only they
contain melt seasons. A forecast on a day the model trained on can be better
than a genuine one, which would make the table overconfident. That is checked
rather than assumed: a table counted on 2021-2022 alone is scored on the
validation half-year, and the result is written out. The test half-year is
still untouched by the model and the table; it has now been looked at twice,
and both looks are reported.

How the table is chosen
-----------------------
Three candidates: `forecast` (f alone), `month` (f within the calendar month
the forecast is issued in), `month_spread` (month, and the ensemble spread in
terciles per lead). Each is fitted on two of the three years and scored on
the third, all three ways round, on the cells near each limit; the lowest
summed Brier score wins, and a candidate must beat a simpler one by 1% to be
chosen over it.

What counts as calibrated, the same test as the first fit:

  1. Brier skill against the forecast read as a yes/no at the limit - what a
     concentration map tells a navigator - is positive for every limit at
     every lead day.
  2. Pooled over lead days, every probability bin (0.1 wide) holding at least
     1,000 test cells has an observed frequency within 0.10 of the stated
     chance.

Lead 0 is the observed field on the issue day, not a forecast: it has no
table, and a leg read at lead 0 is above the limit or it is not.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from polaris.logging_conf import get_logger, setup_logging
from polaris.routing.vessels import ICE_CLASS_LIMITS

log = get_logger(__name__)

LIMITS: tuple[float, ...] = tuple(sorted({float(v) for v in ICE_CLASS_LIMITS.values()}))
BIN_WIDTH = 0.02
N_BINS = 50
CANDIDATES = ("forecast", "month", "month_spread")
N_CLASSES = {"forecast": 1, "month": 12, "month_spread": 36}
NEAR_LIMIT = 0.15                 # |bin centre - L| for the "near the limit" set
PROB_EDGES = np.round(np.linspace(0.0, 1.0, 11), 10)
MIN_RELIABILITY_CELLS = 1000
MAX_RELIABILITY_GAP = 0.10
PREFER_SIMPLER_BY = 0.01
FILE_NAME = "exceedance.json"
FIRST_FIT_FILE = "exceedance_first_fit.json"


# ------------------------------------------------------------- binning ---
def f_bin(f) -> np.ndarray:
    """The 0.02-wide bin of a forecast concentration, 0..49. Shared with runtime."""
    f = np.asarray(f, dtype=np.float64)
    return np.clip(np.floor(f / BIN_WIDTH), 0, N_BINS - 1).astype(np.int64)


def spread_class(spread, edges: tuple[float, float]) -> np.ndarray:
    """0, 1 or 2: the spread's tercile at this lead, from the fitting data."""
    s = np.asarray(spread, dtype=np.float64)
    return np.where(s < edges[0], 0, np.where(s >= edges[1], 2, 1)).astype(np.int64)


def class_of(cand: str, month: int, spread=None, edges: tuple[float, float] | None = None,
             shape=()) -> np.ndarray:
    """The table class for a candidate. Shared with runtime, so they cannot differ."""
    m = np.full(shape if spread is None else np.shape(spread), int(month) - 1, dtype=np.int64)
    if cand == "forecast":
        return np.zeros_like(m)
    if cand == "month":
        return m
    return m * 3 + spread_class(spread, edges)


def near_bins(limit: float) -> np.ndarray:
    centres = (np.arange(N_BINS) + 0.5) * BIN_WIDTH
    return np.abs(centres - limit) <= NEAR_LIMIT + 1e-9


# ------------------------------------------------------------- tallies ---
@dataclass
class Tally:
    """Counts behind every score: cells and exceedances per lead, class, bin."""

    n_classes: int
    horizon: int
    n: np.ndarray = field(init=False)
    hits: np.ndarray = field(init=False)

    def __post_init__(self):
        self.n = np.zeros((self.horizon, self.n_classes, N_BINS), dtype=np.int64)
        self.hits = np.zeros((len(LIMITS), self.horizon, self.n_classes, N_BINS),
                             dtype=np.int64)

    def add(self, k: int, cls: np.ndarray, fb: np.ndarray, above: list[np.ndarray]):
        idx = cls * N_BINS + fb
        size = self.n_classes * N_BINS
        self.n[k] += np.bincount(idx, minlength=size).reshape(self.n_classes, N_BINS)
        for li, hit in enumerate(above):
            self.hits[li, k] += np.bincount(idx[hit], minlength=size).reshape(
                self.n_classes, N_BINS)

    def __iadd__(self, other: "Tally") -> "Tally":
        self.n += other.n
        self.hits += other.hits
        return self


@dataclass
class Reference:
    """The yes/no forecast and the raw member vote, per bin, for the same cells."""

    horizon: int
    det: np.ndarray = field(init=False)     # [limit, lead, bin, said above, was above]
    votes: np.ndarray = field(init=False)   # [limit, lead, bin, members above, was above]

    def __post_init__(self):
        self.det = np.zeros((len(LIMITS), self.horizon, N_BINS, 2, 2), dtype=np.int64)
        self.votes = np.zeros((len(LIMITS), self.horizon, N_BINS, 4, 2), dtype=np.int64)

    def add(self, k: int, fb: np.ndarray, f: np.ndarray, members_k: np.ndarray,
            above: list[np.ndarray]):
        for li, (limit, hit) in enumerate(zip(LIMITS, above)):
            said = (f > limit).astype(np.int64)
            h = hit.astype(np.int64)
            self.det[li, k] += np.bincount(fb * 4 + said * 2 + h,
                                           minlength=N_BINS * 4).reshape(N_BINS, 2, 2)
            v = (members_k > limit).sum(axis=0).astype(np.int64)
            self.votes[li, k] += np.bincount(fb * 8 + v * 2 + h,
                                             minlength=N_BINS * 8).reshape(N_BINS, 4, 2)

    def __iadd__(self, other: "Reference") -> "Reference":
        self.det += other.det
        self.votes += other.votes
        return self


# ------------------------------------------------------------ the table ---
def isotonic(rate: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Weighted non-decreasing fit (pool adjacent violators).

    Bins with no cells take their neighbours' value, which keeps the fit
    monotone; a class with no cells at all falls back to zero.
    """
    keep = weight > 0
    out = np.zeros_like(rate, dtype=np.float64)
    if not keep.any():
        return out
    blocks: list[list[float]] = []            # [sum w*y, sum w, n bins]
    for y, w in zip(rate[keep], weight[keep]):
        blocks.append([y * w, w, 1])
        while len(blocks) > 1 and (blocks[-2][0] / blocks[-2][1]
                                   > blocks[-1][0] / blocks[-1][1]):
            s, w2, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += w2
            blocks[-1][2] += c
    fitted = np.concatenate([[s / w] * c for s, w, c in blocks])
    out[keep] = fitted
    # Empty bins take the fitted value of the nearest filled bin below them,
    # or the first filled bin when there is none below: still monotone.
    lower = np.maximum.accumulate(np.where(keep, np.arange(rate.size), -1))
    for i in np.where(~keep)[0]:
        out[i] = out[lower[i]] if lower[i] >= 0 else fitted[0]
    return np.clip(out, 0.0, 1.0)


def fit_table(t: Tally) -> np.ndarray:
    """p[limit, lead, class, bin] from a tally."""
    table = np.zeros(t.hits.shape, dtype=np.float64)
    for li in range(len(LIMITS)):
        for k in range(t.horizon):
            for c in range(t.n_classes):
                n = t.n[k, c].astype(np.float64)
                rate = np.divide(t.hits[li, k, c], n, out=np.zeros_like(n), where=n > 0)
                table[li, k, c] = isotonic(rate, n)
    return table


# ------------------------------------------------------------- scoring ---
def _brier_sum(p: np.ndarray, n: np.ndarray, hits: np.ndarray) -> float:
    return float(np.sum(hits * (1.0 - p) ** 2 + (n - hits) * p ** 2))


def score_table(table: np.ndarray, t: Tally, bins: dict[int, np.ndarray] | None = None
                ) -> dict:
    """Brier sums of a table on a tally, overall and near each limit."""
    total = near = 0.0
    n_total = n_near = 0
    for li, limit in enumerate(LIMITS):
        nb = near_bins(limit) if bins is None else bins[li]
        for k in range(t.horizon):
            p = table[li, k]
            n = t.n[k].astype(np.float64)
            h = t.hits[li, k].astype(np.float64)
            total += _brier_sum(p, n, h)
            n_total += int(n.sum())
            near += _brier_sum(p[:, nb], n[:, nb], h[:, nb])
            n_near += int(n[:, nb].sum())
    return {"brier_sum": total, "cells": n_total, "brier_sum_near": near,
            "cells_near": n_near}


def reliability(table: np.ndarray, t: Tally, li: int, leads=None, bins=None) -> list[dict]:
    """Observed frequency against stated chance in 0.1-wide bins."""
    leads = range(t.horizon) if leads is None else leads
    rows = []
    n_acc = np.zeros(len(PROB_EDGES) - 1)
    h_acc = np.zeros_like(n_acc)
    p_acc = np.zeros_like(n_acc)
    for k in leads:
        p = table[li, k]
        n = t.n[k].astype(np.float64)
        h = t.hits[li, k].astype(np.float64)
        if bins is not None:
            p, n, h = p[:, bins], n[:, bins], h[:, bins]
        which = np.clip(np.searchsorted(PROB_EDGES, p, side="right") - 1, 0,
                        len(PROB_EDGES) - 2)
        for b in range(len(PROB_EDGES) - 1):
            sel = which == b
            n_acc[b] += n[sel].sum()
            h_acc[b] += h[sel].sum()
            p_acc[b] += (p[sel] * n[sel]).sum()
    for b in range(len(PROB_EDGES) - 1):
        if n_acc[b] == 0:
            continue
        rows.append({"p_lo": float(PROB_EDGES[b]), "p_hi": float(PROB_EDGES[b + 1]),
                     "cells": int(n_acc[b]),
                     "stated": round(float(p_acc[b] / n_acc[b]), 4),
                     "observed": round(float(h_acc[b] / n_acc[b]), 4)})
    return rows


def _reference_brier(ref: Reference, li: int, k: int, bins=None) -> tuple[float, float, int]:
    det = ref.det[li, k] if bins is None else ref.det[li, k][bins]
    votes = ref.votes[li, k] if bins is None else ref.votes[li, k][bins]
    # det[..., said, was]: an error costs 1, a hit 0.
    b_det = float(det[..., 0, 1].sum() + det[..., 1, 0].sum())
    v = np.arange(4)[:, None] / 3.0
    was = np.arange(2)[None, :]
    b_votes = float((votes * (v - was) ** 2).sum())
    n = int(det.sum())
    return b_det, b_votes, n


def evaluate_on(table: np.ndarray, t: Tally, ref: Reference,
                base_rate: np.ndarray) -> dict:
    """Everything the artifact reports about a table on one tally."""
    out: dict = {"by_limit": {}, "criteria": {}}
    all_positive = True
    worst_gap = 0.0
    for li, limit in enumerate(LIMITS):
        key = f"{limit:.2f}"
        nb = near_bins(limit)
        leads = []
        for k in range(t.horizon):
            n = t.n[k].astype(np.float64)
            h = t.hits[li, k].astype(np.float64)
            cells = float(n.sum())
            b_cal = _brier_sum(table[li, k], n, h)
            b_det, b_vote, n_ref = _reference_brier(ref, li, k)
            assert n_ref == int(cells), (n_ref, cells)
            b_base = _brier_sum(np.full_like(table[li, k], base_rate[li, k]), n, h)
            near_n = float(n[:, nb].sum())
            b_cal_near = _brier_sum(table[li, k][:, nb], n[:, nb], h[:, nb])
            b_det_near, b_vote_near, _ = _reference_brier(ref, li, k, nb)
            bss = 1.0 - b_cal / b_det if b_det > 0 else None
            if bss is None or bss <= 0:
                all_positive = False
            leads.append({
                "lead_day": k + 1, "cells": int(cells),
                "event_rate": round(float(h.sum() / cells), 5) if cells else None,
                "brier": round(b_cal / cells, 6) if cells else None,
                "brier_yes_no": round(b_det / cells, 6) if cells else None,
                "brier_member_vote": round(b_vote / cells, 6) if cells else None,
                "brier_base_rate": round(b_base / cells, 6) if cells else None,
                "skill_vs_yes_no": None if bss is None else round(bss, 4),
                "near_limit": {
                    "cells": int(near_n),
                    "brier": round(b_cal_near / near_n, 6) if near_n else None,
                    "brier_yes_no": round(b_det_near / near_n, 6) if near_n else None,
                    "brier_member_vote": round(b_vote_near / near_n, 6) if near_n else None,
                    "skill_vs_yes_no": (round(1.0 - b_cal_near / b_det_near, 4)
                                        if b_det_near > 0 else None),
                },
            })
        rel = reliability(table, t, li)
        gaps = [abs(r["observed"] - r["stated"]) for r in rel
                if r["cells"] >= MIN_RELIABILITY_CELLS]
        gap = max(gaps) if gaps else 0.0
        worst_gap = max(worst_gap, gap)
        out["by_limit"][key] = {"leads": leads, "reliability": rel,
                                "reliability_near_limit": reliability(table, t, li, bins=nb),
                                "worst_reliability_gap": round(gap, 4)}
    out["criteria"] = {
        "skill_vs_yes_no_positive_everywhere": all_positive,
        "worst_reliability_gap": round(worst_gap, 4),
        "reliability_within": MAX_RELIABILITY_GAP,
        "reliability_min_cells": MIN_RELIABILITY_CELLS,
        "calibrated": bool(all_positive and worst_gap <= MAX_RELIABILITY_GAP),
    }
    return out


# ------------------------------------------------------------ the passes ---
def _forecasts(store, models, norm, windows, history, horizon):
    """Each window's members, mean and spread, exactly as the service serves them."""
    import torch

    ny, nx = store.valid_mask.shape
    land = store.land_mask
    for t in windows:
        window = store.patch(t, t + history, 0, ny, 0, nx)
        x = torch.from_numpy(norm.apply(window)).unsqueeze(0)
        with torch.no_grad():
            members = np.stack([m.predict(x).squeeze(0).numpy() for m in models])
        members = members[:, :horizon]
        mean = members.mean(axis=0)
        spread = members.std(axis=0) if members.shape[0] > 1 else np.zeros_like(mean)
        mean[:, land] = 0.0
        spread[:, land] = 0.0
        members[:, :, land] = 0.0
        yield (t, np.clip(mean, 0.0, 1.0).astype(np.float32), spread.astype(np.float32),
               np.clip(members, 0.0, 1.0).astype(np.float32))


def _pass(store, models, norm, windows, history, horizon, edges, label: str
          ) -> tuple[dict, dict]:
    """Tallies per (year-month of issue), for every candidate and the references."""
    vm = store.valid_mask
    tallies: dict = {}
    refs: dict = {}
    started = time.time()
    for count, (t, mean, spread, members) in enumerate(
            _forecasts(store, models, norm, windows, history, horizon), start=1):
        init = store.dates[t + history - 1]
        g = f"{init.year}-{init.month:02d}"
        if g not in tallies:
            tallies[g] = {c: Tally(N_CLASSES[c], horizon) for c in CANDIDATES}
            refs[g] = Reference(horizon)
        for k in range(horizon):
            truth = store.sic(t + history + k)[vm]
            ok = np.isfinite(truth)
            f = mean[k][vm][ok]
            fb = f_bin(f)
            s_k = spread[k][vm][ok]
            above = [truth[ok] > limit for limit in LIMITS]
            for cand in CANDIDATES:
                cls = class_of(cand, init.month, s_k if cand == "month_spread" else None,
                               edges[k], shape=f.shape)
                tallies[g][cand].add(k, cls, fb, above)
            refs[g].add(k, fb, f, members[:, k][:, vm][:, ok], above)
        if count % 25 == 0:
            log.info("  %s: %d/%d windows (%.0fs)", label, count, len(windows),
                     time.time() - started)
    return tallies, refs


def _spread_edges(store, models, norm, windows, history, horizon) -> dict[int, tuple]:
    """Fitting-data terciles of the spread per lead, over cells with 0.05 < f < 0.95."""
    vm = store.valid_mask
    samples: dict[int, list] = {k: [] for k in range(horizon)}
    for _, mean, spread, _ in _forecasts(store, models, norm, windows, history, horizon):
        for k in range(horizon):
            f = mean[k][vm]
            mid = (f > 0.05) & (f < 0.95)
            samples[k].append(spread[k][vm][mid])
    edges = {}
    for k in range(horizon):
        s = np.concatenate(samples[k])
        q1, q2 = np.quantile(s, [1 / 3, 2 / 3])
        edges[k] = (float(q1), float(q2))
    return edges


def _sum(tallies: dict, groups) -> dict:
    out = {}
    for c in CANDIDATES:
        first = None
        for g in groups:
            t = tallies[g][c]
            if first is None:
                first = Tally(t.n_classes, t.horizon)
            first += t
        out[c] = first
    return out


def _sum_refs(refs: dict, groups) -> Reference:
    out = None
    for g in groups:
        if out is None:
            out = Reference(refs[g].det.shape[1])
        out += refs[g]
    return out


def _cv_by_year(tallies: dict) -> dict:
    """Each candidate fitted on two years and scored on the third, all ways round."""
    years = sorted({g[:4] for g in tallies})
    out = {}
    for cand in CANDIDATES:
        near = total = 0.0
        cells_near = cells = 0
        for held in years:
            fit_g = [g for g in tallies if g[:4] != held]
            score_g = [g for g in tallies if g[:4] == held]
            s = score_table(fit_table(_sum(tallies, fit_g)[cand]), _sum(tallies, score_g)[cand])
            near += s["brier_sum_near"]
            total += s["brier_sum"]
            cells_near += s["cells_near"]
            cells += s["cells"]
        out[cand] = {"brier_near_limit": round(near / max(cells_near, 1), 6),
                     "brier": round(total / max(cells, 1), 6),
                     "cells_near_limit": cells_near, "held_out_years": years}
    return out


def _choose(cv: dict) -> str:
    """Lowest near-limit Brier; a richer table must beat a simpler one by 1%."""
    best = "forecast"
    for cand in CANDIDATES[1:]:
        if cv[cand]["brier_near_limit"] < (1.0 - PREFER_SIMPLER_BY) * cv[best]["brier_near_limit"]:
            best = cand
    return best


def _base_rate(t: Tally) -> np.ndarray:
    out = np.zeros((len(LIMITS), t.horizon))
    for li in range(len(LIMITS)):
        for k in range(t.horizon):
            out[li, k] = t.hits[li, k].sum() / max(t.n[k].sum(), 1)
    return out


def _month_summary(table, tallies, refs, base, cand) -> dict:
    out = {}
    for m in sorted(tallies):
        e = evaluate_on(table, tallies[m][cand], refs[m], base)
        out[m] = {key: {"skill_vs_yes_no_by_lead": [row["skill_vs_yes_no"] for row in v["leads"]],
                        "worst_reliability_gap": v["worst_reliability_gap"]}
                  for key, v in e["by_limit"].items()}
    return out


def run(stride: int = 1, fit_stride: int = 2, write: bool = True) -> dict:
    from polaris.config import settings
    from polaris.data.preprocess import MasterStore
    from polaris.ml.datasets import valid_windows
    from polaris.ml.seaice.evaluate import load_ensemble

    store = MasterStore()
    models, norm, directory, meta = load_ensemble()
    history, horizon = settings.history_len, settings.horizon_len
    splits = store.split_indices()
    # Train and validation together are one contiguous record, 2021-01 to 2023-06.
    fit_w = valid_windows(store, splits["train"] + splits["val"], history, horizon)
    fit_w = fit_w[::max(fit_stride * stride, 1)]
    test_w = valid_windows(store, splits["test"], history, horizon)[::stride]
    log.info("Exceedance calibration for %s: %d fitting, %d test windows",
             meta.version, len(fit_w), len(test_w))

    # ---- the fitting record only, from here to the choice
    edges = _spread_edges(store, models, norm, fit_w[::6], history, horizon)
    fit_t, fit_r = _pass(store, models, norm, fit_w, history, horizon, edges, "fitting")
    cv = _cv_by_year(fit_t)
    best = _choose(cv)
    log.info("Chosen by year-wise cross-validation: %s  (%s)", best,
             ", ".join(f"{c} {cv[c]['brier_near_limit']:.5f}" for c in CANDIDATES))

    groups = sorted(fit_t)
    full = _sum(fit_t, groups)
    table = fit_table(full[best])
    base = _base_rate(full["forecast"])

    # Is a forecast on a training day better than a genuine one? A table from
    # 2021-2022 alone, scored on the validation half-year, which it never saw.
    train_g = [g for g in groups if g < "2023"]
    val_g = [g for g in groups if g >= "2023"]
    in_sample = None
    if train_g and val_g:
        t_train = fit_table(_sum(fit_t, train_g)[best])
        e = evaluate_on(t_train, _sum(fit_t, val_g)[best], _sum_refs(fit_r, val_g),
                        _base_rate(_sum(fit_t, train_g)["forecast"]))
        in_sample = {"table_from": [train_g[0], train_g[-1]],
                     "scored_on": [val_g[0], val_g[-1]],
                     "criteria": e["criteria"],
                     "worst_reliability_gap_by_limit": {
                         k: v["worst_reliability_gap"] for k, v in e["by_limit"].items()}}

    # ---- the test half-year
    test_t, test_r = _pass(store, models, norm, test_w, history, horizon, edges, "test")
    months = sorted(test_t)
    test_full = _sum(test_t, months)
    test_ref = _sum_refs(test_r, months)
    scored = evaluate_on(table, test_full[best], test_ref, base)
    by_month = _month_summary(table, test_t, test_r, base, best)
    others = {c: evaluate_on(fit_table(full[c]), test_full[c], test_ref, base)["criteria"]
              for c in CANDIDATES if c != best}

    first_path = directory / FIRST_FIT_FILE
    first = (json.loads(first_path.read_text(encoding="utf-8"))
             if first_path.exists() else None)

    result = {
        "method": ("Conditional exceedance: how often the observed concentration "
                   "was above the limit, given the forecast concentration, lead "
                   "day and month, counted on forecasts from 2021-01 to 2023-06 "
                   "and made monotone in the forecast (isotonic regression)."),
        "sea_ice_model": meta.version,
        "limits": list(LIMITS),
        "bin_width": BIN_WIDTH,
        "chosen": best,
        "classes": {"month": "calendar month the forecast is issued in",
                    "spread_edges_by_lead": {str(k + 1): list(v) for k, v in edges.items()}},
        "fit": {"period": [store.dates[fit_w[0] + history - 1].isoformat(),
                           store.dates[fit_w[-1] + history - 1].isoformat()],
                "windows": len(fit_w), "every_nth_day": fit_stride * stride,
                "includes_training_years": True,
                "cells": int(full[best].n.sum()),
                "cross_validation_by_year": cv,
                "in_sample_check": in_sample,
                "base_rate": {f"{l:.2f}": [round(float(x), 5) for x in base[li]]
                              for li, l in enumerate(LIMITS)}},
        "tables": {f"{l:.2f}": [[[round(float(x), 5) for x in table[li, k, c]]
                                 for c in range(N_CLASSES[best])]
                                for k in range(horizon)]
                   for li, l in enumerate(LIMITS)},
        "test": {"period": [settings.test_start.isoformat(), settings.test_end.isoformat()],
                 "windows": len(test_w), **scored, "by_month": by_month,
                 "other_candidates": others},
        "first_fit": first,
        "stride": stride,
    }
    if write:
        path = directory / FILE_NAME
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        log.info("Wrote %s", path)
    _log_summary(result)
    return result


def _log_summary(r: dict) -> None:
    log.info("")
    log.info("Test %s..%s, chosen table: %s", *r["test"]["period"], r["chosen"])
    for key, v in r["test"]["by_limit"].items():
        skills = [row["skill_vs_yes_no"] for row in v["leads"]]
        near = [row["near_limit"]["skill_vs_yes_no"] for row in v["leads"]]
        log.info("limit %s  skill vs yes/no by lead %s  near-limit %s  worst gap %.3f",
                 key, skills, near, v["worst_reliability_gap"])
    log.info("criteria: %s", r["test"]["criteria"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fit-stride", type=int, default=2,
                        help="Use every nth day of the fitting record (default 2).")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()
    run(stride=args.stride, fit_stride=args.fit_stride, write=not args.no_write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
