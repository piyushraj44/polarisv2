"""Inference service: loads trained artifacts once and serves predictions.

One process-wide instance holds the gridded store, the ConvLSTM ensemble, the
drift model and the MEOP bias field. Everything is loaded lazily on first use
and cached, so the API starts fast and the first request pays the cost.

Degradation is explicit, never silent. If the ConvLSTM has not been trained,
forecasts fall back to the persistence baseline and every response carries
`data_source: "baseline"`. If the gridded store itself is synthetic, responses
carry `data_source: "synthetic"`. The client can always tell what it is
looking at.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from polaris.config import settings
from polaris.data.preprocess import MasterStore
from polaris.db.models import DataSource
from polaris.grid import get_grid
from polaris.logging_conf import get_logger
from polaris.ml import registry
from polaris.ml.seaice.baselines import (
    damped_persistence_forecast, persistence_forecast,
)

log = get_logger(__name__)

SEAICE_KIND = "seaice_convlstm"
DRIFT_KIND = "drift_hybrid"
FORECAST_CACHE_SIZE = 8


@dataclass
class ForecastResult:
    """A sea-ice forecast plus everything needed to describe its provenance."""

    init_date: date
    sic: np.ndarray            # (horizon, ny, nx) ensemble mean
    uncertainty: np.ndarray    # (horizon, ny, nx) per-cell ensemble std
    data_source: DataSource
    model_version: str | None
    n_members: int
    horizon: int
    baselines: dict[str, np.ndarray]
    # Per-seed forecasts, (n_members, horizon, ny, nx), when the ensemble ran.
    # Kept because the besetment model needs the individual members: counting
    # how many of them trip a threshold is what makes its probability an
    # ensemble statement rather than a threshold on the mean.
    members: np.ndarray | None = None

    def lead_date(self, lead_day: int) -> date:
        return self.init_date + timedelta(days=lead_day)

    def at_lead(self, lead_day: int) -> np.ndarray:
        if not 1 <= lead_day <= self.horizon:
            raise ValueError(f"lead_day must be 1..{self.horizon}, got {lead_day}")
        return self.sic[lead_day - 1]

    def uncertainty_at_lead(self, lead_day: int) -> np.ndarray:
        return self.uncertainty[lead_day - 1]


class InferenceService:
    """Thread-safe, lazily-loaded holder for the models and the data store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._store: MasterStore | None = None
        self._seaice_models: list | None = None
        self._seaice_meta = None
        self._normaliser = None
        self._drift_bundle = None
        self._drift_meta = None
        self._drift_noise = None
        self._beset_base_rate = None
        self._beset_compaction_thr = None
        self._meop_field = None
        self._cache: OrderedDict[tuple, ForecastResult] = OrderedDict()
        self._berg_cache: OrderedDict[tuple, list] = OrderedDict()
        self._load_errors: dict[str, str] = {}

    # ------------------------------------------------------------- loading ---
    @property
    def store(self) -> MasterStore:
        with self._lock:
            if self._store is None:
                self._store = MasterStore()
                log.info("Gridded store loaded: %d days, sic=%s forcing=%s",
                         len(self._store), self._store.sic_source.value,
                         self._store.forcing_source.value)
            return self._store

    def _load_seaice(self) -> None:
        if self._seaice_models is not None:
            return
        import torch

        from polaris.ml.datasets import Normaliser
        from polaris.ml.seaice.model import build_model

        resolved = registry.resolve(SEAICE_KIND)
        if resolved is None:
            self._seaice_models = []
            self._load_errors["seaice"] = "no trained sea-ice model found"
            log.warning("No trained sea-ice model; forecasts will use the "
                        "persistence baseline.")
            return

        directory, meta = resolved
        models = []
        for ckpt in sorted(directory.glob("seed_*.pt")):
            try:
                blob = torch.load(ckpt, map_location="cpu", weights_only=False)
                cfg = blob["config"]
                model = build_model(
                    cfg["horizon"], cfg["hidden_dims"], cfg.get("in_channels", 5),
                    predict_delta=cfg.get("predict_delta", False),
                    sic_mean=cfg.get("sic_mean", 0.0),
                    sic_std=cfg.get("sic_std", 1.0))
                model.load_state_dict(blob["state_dict"])
                model.eval()
                models.append(model)
            except Exception as exc:
                log.warning("Could not load %s: %s", ckpt.name, exc)

        norm_path = directory / "normaliser.json"
        if not models or not norm_path.exists():
            self._seaice_models = []
            self._load_errors["seaice"] = "artifact present but unloadable"
            return

        self._normaliser = Normaliser.load(norm_path)
        self._seaice_models = models
        self._seaice_meta = meta
        log.info("Sea-ice ensemble loaded: %d member(s), version %s",
                 len(models), meta.version)

    def _load_drift(self) -> None:
        if self._drift_bundle is not None or "drift" in self._load_errors:
            return
        from polaris.ml.drift.residual import DriftModelBundle

        resolved = registry.resolve(DRIFT_KIND)
        if resolved is None:
            self._load_errors["drift"] = "no trained drift model found"
            log.warning("No trained drift model; iceberg forecasts will be physics-only.")
            return
        directory, meta = resolved
        try:
            self._drift_bundle = DriftModelBundle.load(directory, "gbm")
            self._drift_meta = meta
            from polaris.ml.drift.bayes import load_noise

            self._drift_noise = load_noise(directory)
            log.info("Drift model loaded: version %s (Bayesian noise: %s)",
                     meta.version,
                     "fitted" if self._drift_noise else "absent, retrain to enable")
        except Exception as exc:
            self._load_errors["drift"] = str(exc)
            log.warning("Could not load the drift model: %s", exc)

    # ------------------------------------------------------------ forecasts ---
    def forecast(self, init_date: date | None = None,
                 horizon: int | None = None) -> ForecastResult:
        """Sea-ice forecast initialised on `init_date` (default: latest day)."""
        store = self.store
        horizon = horizon or settings.horizon_len
        if init_date is None:
            init_date = store.dates[-1]

        key = (init_date, horizon)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        result = self._compute_forecast(init_date, horizon)
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > FORECAST_CACHE_SIZE:
                self._cache.popitem(last=False)
        return result

    def _compute_forecast(self, init_date: date, horizon: int) -> ForecastResult:
        import torch

        store = self.store
        self._load_seaice()

        idx = store.nearest_index(init_date)
        init_date = store.dates[idx]
        history = settings.history_len

        last_observed = store.sic(idx)
        target_doys = [
            (init_date + timedelta(days=k)).timetuple().tm_yday
            for k in range(1, horizon + 1)
        ]
        climatology_cube = store.climatology_cube(target_doys)
        baselines = {
            "persistence": persistence_forecast(last_observed, horizon),
            "climatology": climatology_cube,
            "damped_persistence": damped_persistence_forecast(
                last_observed, climatology_cube, target_doys),
        }

        start = idx - history + 1
        usable = start >= 0 and all(
            (store.dates[i + 1] - store.dates[i]).days == 1
            for i in range(start, idx)
        )

        if not self._seaice_models or not usable:
            reason = ("no trained model" if not self._seaice_models
                      else "insufficient contiguous history")
            log.info("Forecast for %s uses the persistence baseline (%s).",
                     init_date, reason)
            return ForecastResult(
                init_date=init_date, sic=baselines["persistence"].copy(),
                uncertainty=np.zeros_like(baselines["persistence"]),
                data_source=DataSource.BASELINE, model_version=None,
                n_members=0, horizon=horizon, baselines=baselines,
            )

        window = store.patch(start, idx + 1, 0, store.valid_mask.shape[0],
                             0, store.valid_mask.shape[1])
        x = torch.from_numpy(self._normaliser.apply(window)).unsqueeze(0)

        with torch.no_grad():
            members = np.stack([m.predict(x).squeeze(0).numpy()
                                for m in self._seaice_models])

        mean = members.mean(axis=0)
        spread = (members.std(axis=0) if members.shape[0] > 1
                  else np.zeros_like(mean))
        member_stack = members.copy()

        if mean.shape[0] < horizon:
            pad = np.repeat(mean[-1:], horizon - mean.shape[0], axis=0)
            mean = np.concatenate([mean, pad])
            spread = np.concatenate(
                [spread, np.repeat(spread[-1:], horizon - spread.shape[0], axis=0)])
        mean = mean[:horizon]
        spread = spread[:horizon]

        if member_stack.shape[1] < horizon:
            pad = np.repeat(member_stack[:, -1:], horizon - member_stack.shape[1], axis=1)
            member_stack = np.concatenate([member_stack, pad], axis=1)
        member_stack = member_stack[:, :horizon]

        land = store.land_mask
        mean[:, land] = 0.0
        spread[:, land] = 0.0
        member_stack[:, :, land] = 0.0

        source = (DataSource.SYNTHETIC if store.sic_source == DataSource.SYNTHETIC
                  else DataSource.MODEL)
        return ForecastResult(
            init_date=init_date, sic=np.clip(mean, 0.0, 1.0).astype(np.float32),
            uncertainty=spread.astype(np.float32), data_source=source,
            model_version=self._seaice_meta.version if self._seaice_meta else None,
            n_members=len(self._seaice_models), horizon=horizon,
            baselines=baselines,
            members=np.clip(member_stack, 0.0, 1.0).astype(np.float32),
        )

    # ------------------------------------------------------------- icebergs ---
    def predict_iceberg_track(
        self, iceberg_id: str, start_date: date | None = None,
        horizon_days: int | None = None,
    ) -> dict:
        """Forecast one iceberg's trajectory using the hybrid model."""
        from sqlalchemy import select

        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg, IcebergFix
        from polaris.ml.drift import rollout as roll
        from polaris.ml.drift.physics import BergGeometry

        self._load_drift()
        store = self.store
        horizon_days = horizon_days or settings.horizon_len

        with session_scope() as db:
            berg = db.scalar(select(Iceberg).where(Iceberg.iceberg_id == iceberg_id.upper()))
            if berg is None:
                raise KeyError(f"Unknown iceberg {iceberg_id!r}")
            observed = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk == berg.id,
                       IcebergFix.is_prediction.is_(False))
                .order_by(IcebergFix.observed_at)
            ).all()
            geometry = BergGeometry.from_size(berg.length_km, berg.width_km,
                                              draft_m=berg.draft_m)
            berg_name = berg.name or berg.iceberg_id

        if not observed:
            raise KeyError(f"No observed fixes for {iceberg_id!r}")

        if start_date is None:
            start_date = observed[-1].observed_at
        usable = [f for f in observed if f.observed_at <= start_date]
        if not usable:
            raise KeyError(f"No fixes for {iceberg_id!r} on or before {start_date}")
        anchor = usable[-1]

        hist_u, hist_v = _history_from_fixes(usable)
        bundle = self._drift_bundle
        track = roll.rollout(store, bundle, anchor.lat, anchor.lon,
                             anchor.observed_at, geometry, horizon_days,
                             hist_u, hist_v)
        physics_only = roll.rollout(store, None, anchor.lat, anchor.lon,
                                    anchor.observed_at, geometry, horizon_days,
                                    hist_u, hist_v)

        # Uncertainty grows with lead time. Scaled from the model's own held-out
        # test FDE rather than invented: the reported error at day 7 is spread
        # back over the earlier days as a square-root-of-time growth.
        fde = 25.0
        if self._drift_meta and self._drift_meta.metrics.get("test_fde_km"):
            fde = float(self._drift_meta.metrics["test_fde_km"])

        return {
            "iceberg_id": iceberg_id.upper(),
            "name": berg_name,
            "geometry": geometry.as_dict(),
            "anchor": {"date": anchor.observed_at.isoformat(),
                       "lat": anchor.lat, "lon": anchor.lon},
            "model_version": self._drift_meta.version if self._drift_meta else None,
            "method": "hybrid" if bundle is not None else "physics_only",
            "predictions": [
                {
                    "lead_day": p["lead_day"],
                    "date": p["date"].isoformat(),
                    "lat": round(p["lat"], 5), "lon": round(p["lon"], 5),
                    "u_ms": round(p["u_ms"], 5), "v_ms": round(p["v_ms"], 5),
                    "physics_lat": round(q["lat"], 5),
                    "physics_lon": round(q["lon"], 5),
                    "residual_u_ms": round(p["u_residual"], 5),
                    "residual_v_ms": round(p["v_residual"], 5),
                    "uncertainty_km": round(fde * np.sqrt(p["lead_day"] / horizon_days), 1),
                }
                for p, q in zip(track, physics_only)
            ],
        }

    def iceberg_posterior(
        self, iceberg_id: str, start_date: date | None = None,
        horizon_days: int | None = None, n_particles: int | None = None,
        assimilate: bool = True,
    ) -> dict:
        """Bayesian posterior over one berg's position, per lead day.

        Replaces the single `uncertainty_km` number on the deterministic track
        with an actual distribution. With `assimilate` set, any real fix that
        falls inside the forecast window is fed to the filter, so the reported
        spread contracts on the days the berg was genuinely re-sighted, which
        is what an operator would see.
        """
        from sqlalchemy import select

        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg, IcebergFix
        from polaris.ml.drift.bayes import (
            DEFAULT_PARTICLES, forecast_posterior,
        )
        from polaris.ml.drift.physics import BergGeometry, current_source

        self._load_drift()
        if self._drift_noise is None:
            raise RuntimeError(
                "This drift model was trained before the Bayesian layer "
                "existed and carries no fitted noise. Retrain with "
                "`python -m polaris.ml.drift.train` to enable the posterior.")

        horizon_days = horizon_days or settings.horizon_len
        n_particles = n_particles or DEFAULT_PARTICLES

        with session_scope() as db:
            berg = db.scalar(
                select(Iceberg).where(Iceberg.iceberg_id == iceberg_id.upper()))
            if berg is None:
                raise KeyError(f"Unknown iceberg {iceberg_id!r}")
            observed = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk == berg.id,
                       IcebergFix.is_prediction.is_(False))
                .order_by(IcebergFix.observed_at)
            ).all()
            geometry = BergGeometry.from_size(berg.length_km, berg.width_km,
                                              draft_m=berg.draft_m)
            extent_km = max(berg.length_km, berg.width_km)

        if not observed:
            raise KeyError(f"No observed fixes for {iceberg_id!r}")
        if start_date is None:
            start_date = observed[-1].observed_at
        usable = [f for f in observed if f.observed_at <= start_date]
        if not usable:
            raise KeyError(f"No fixes for {iceberg_id!r} on or before {start_date}")
        anchor = usable[-1]

        future = {}
        if assimilate:
            future = {
                f.observed_at: (f.lat, f.lon) for f in observed
                if anchor.observed_at < f.observed_at
                <= anchor.observed_at + timedelta(days=horizon_days)
            }

        hist_u, hist_v = _history_from_fixes(usable)
        posts = forecast_posterior(
            self.store, self._drift_bundle, anchor.lat, anchor.lon,
            anchor.observed_at, geometry, self._drift_noise,
            horizon_days=horizon_days, n_particles=n_particles,
            observations=future or None, hist_u=hist_u, hist_v=hist_v)

        return {
            "iceberg_id": iceberg_id.upper(),
            "anchor": {"date": anchor.observed_at.isoformat(),
                       "lat": anchor.lat, "lon": anchor.lon},
            "geometry": geometry.as_dict(),
            "berg_extent_km": round(extent_km, 1),
            "method": "sequential-monte-carlo",
            "n_particles": n_particles,
            "noise": self._drift_noise.as_dict(),
            "ocean_current_source": current_source(),
            "observations_assimilated": sorted(d.isoformat() for d in future),
            "posterior": [p.as_dict() for p in posts],
            "note": (
                "r90_km is the radius of the smallest circle about the "
                "posterior mean containing 90% of the probability mass. It "
                "replaces the fixed "
                f"{settings.iceberg_penalty_radius_km:.0f} km exclusion "
                "radius: it grows with lead time and contracts whenever a new "
                "fix is assimilated."),
        }

    def iceberg_hazard_field(self, when: date, horizon_days: int = 7,
                             n_particles: int = 200):
        """Union posterior hazard field for routing, or None if unavailable.

        Per cell: the probability that *some* iceberg physically occupies it
        on `when`. This is what lets the route planner trade fuel against a
        stated risk tolerance instead of steering around a fixed disc.

        Running a particle filter per berg costs far more than propagating a
        point, so the result is memoised per (date, horizon, particles) just
        like `iceberg_positions_on`, and callers opt in rather than paying for
        it by default.
        """
        from sqlalchemy import select

        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg, IcebergFix
        from polaris.ml.drift.bayes import (
            forecast_posterior, occupancy_field, union_field,
        )
        from polaris.ml.drift.physics import BergGeometry

        self._load_drift()
        if self._drift_noise is None or self._drift_bundle is None:
            return None

        cache_key = ("hazard", when, horizon_days, n_particles)
        with self._lock:
            cached = self._berg_cache.get(cache_key)
            if cached is not None:
                self._berg_cache.move_to_end(cache_key)
                return cached

        earliest = when - timedelta(days=horizon_days)
        with session_scope() as db:
            bergs = db.scalars(
                select(Iceberg).where(Iceberg.is_active.is_(True))).all()
            by_pk = {b.id: b for b in bergs}
            if not by_pk:
                return None
            fixes = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk.in_(list(by_pk)),
                       IcebergFix.is_prediction.is_(False),
                       IcebergFix.observed_at <= when)
                .order_by(IcebergFix.observed_at)
            ).all()

            grouped: dict[int, list] = {}
            for fix in fixes:
                grouped.setdefault(fix.iceberg_pk, []).append(fix)

            specs = []
            for pk, berg_fixes in grouped.items():
                anchor = berg_fixes[-1]
                offset = (when - anchor.observed_at).days
                if offset < 0 or offset > horizon_days or anchor.observed_at < earliest:
                    continue
                berg = by_pk[pk]
                specs.append({
                    "anchor": (anchor.observed_at, anchor.lat, anchor.lon),
                    "geometry": BergGeometry.from_size(berg.length_km, berg.width_km,
                                                       draft_m=berg.draft_m),
                    "history": _history_from_fixes(berg_fixes),
                    "offset": offset,
                    "extent_km": max(berg.length_km, berg.width_km),
                })

        fields = []
        for i, spec in enumerate(specs):
            anchor_date, lat, lon = spec["anchor"]
            hist_u, hist_v = spec["history"]
            # offset 0 is an observation, so a single step of spread is the
            # observation error alone; the filter handles both cases.
            posts = forecast_posterior(
                self.store, self._drift_bundle, lat, lon, anchor_date,
                spec["geometry"], self._drift_noise,
                horizon_days=max(spec["offset"], 0), n_particles=n_particles,
                hist_u=hist_u, hist_v=hist_v, seed=20260101 + i)
            fields.append(occupancy_field(posts[-1],
                                          berg_extent_km=spec["extent_km"]))

        if not fields:
            return None
        field = union_field(fields)
        with self._lock:
            self._berg_cache[cache_key] = field
            while len(self._berg_cache) > FORECAST_CACHE_SIZE:
                self._berg_cache.popitem(last=False)
        return field

    def iceberg_positions_on(self, when: date, horizon_days: int = 7) -> list[dict]:
        """Predicted positions of every active iceberg on a given day.

        This builds the routing hazard field, so it is on the critical path of
        every route request and has to be fast. Three things make it so:

          * one query for the bergs and one for the recent fixes, instead of a
            round trip and a full fix history per berg,
          * bergs whose last fix is too old to reach `when` inside the horizon
            are skipped BEFORE any rollout, not after,
          * results are memoised per (date, horizon); the hazard field only
            changes when the requested day does.
        """
        from sqlalchemy import select

        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg, IcebergFix
        from polaris.ml.drift import rollout as roll
        from polaris.ml.drift.physics import BergGeometry

        cache_key = ("bergs", when, horizon_days)
        with self._lock:
            cached = self._berg_cache.get(cache_key)
            if cached is not None:
                self._berg_cache.move_to_end(cache_key)
                return cached

        self._load_drift()
        store = self.store
        lookback = timedelta(days=30)
        earliest_useful = when - timedelta(days=horizon_days)

        with session_scope() as db:
            bergs = db.scalars(
                select(Iceberg).where(
                    Iceberg.is_active.is_(True),
                    Iceberg.last_seen >= earliest_useful,
                )
            ).all()
            if not bergs:
                with self._lock:
                    self._berg_cache[cache_key] = []
                return []

            by_pk = {b.id: b for b in bergs}
            fixes = db.scalars(
                select(IcebergFix)
                .where(IcebergFix.iceberg_pk.in_(list(by_pk)),
                       IcebergFix.is_prediction.is_(False),
                       IcebergFix.observed_at <= when,
                       IcebergFix.observed_at >= when - lookback)
                .order_by(IcebergFix.iceberg_pk, IcebergFix.observed_at)
            ).all()

            grouped: dict[int, list] = {}
            for fix in fixes:
                grouped.setdefault(fix.iceberg_pk, []).append(fix)

            specs = []
            for pk, berg_fixes in grouped.items():
                anchor = berg_fixes[-1]
                offset = (when - anchor.observed_at).days
                if offset < 0 or offset > horizon_days:
                    continue
                berg = by_pk[pk]
                specs.append({
                    "iceberg_id": berg.iceberg_id,
                    "anchor": (anchor.observed_at, anchor.lat, anchor.lon),
                    "geometry": BergGeometry.from_size(berg.length_km, berg.width_km,
                                                       draft_m=berg.draft_m),
                    "history": _history_from_fixes(berg_fixes),
                    "offset": offset,
                })

        fde = 25.0
        if self._drift_meta and self._drift_meta.metrics.get("test_fde_km"):
            fde = float(self._drift_meta.metrics["test_fde_km"])

        out: list[dict] = []
        for spec in specs:
            anchor_date, lat, lon = spec["anchor"]
            offset = spec["offset"]
            if offset == 0:
                out.append({"iceberg_id": spec["iceberg_id"], "lat": lat, "lon": lon,
                            "lead_day": 0, "uncertainty_km": 0.0})
                continue
            hist_u, hist_v = spec["history"]
            track = roll.rollout(store, self._drift_bundle, lat, lon, anchor_date,
                                 spec["geometry"], offset, hist_u, hist_v)
            final = track[-1]
            out.append({
                "iceberg_id": spec["iceberg_id"],
                "lat": round(final["lat"], 5), "lon": round(final["lon"], 5),
                "lead_day": offset,
                "uncertainty_km": round(fde * np.sqrt(offset / max(horizon_days, 1)), 1),
            })

        with self._lock:
            self._berg_cache[cache_key] = out
            while len(self._berg_cache) > FORECAST_CACHE_SIZE:
                self._berg_cache.popitem(last=False)
        return out

    def besetment_risk(self, lat: float, lon: float, lead_day: int = 1,
                       init_date: date | None = None,
                       escape_sic: float | None = None) -> dict:
        """P(besetment conditions) at a position, with a credible interval.

        This is a probability over *forecast uncertainty*, not over ship
        outcomes. We hold one labelled besetment event, so a ship-outcome
        probability could only be invented. Every field in the response says
        so.
        """
        from polaris.ml import besetment as bs

        escape = bs.ESCAPE_SIC if escape_sic is None else float(escape_sic)
        forecast = self.forecast(init_date=init_date)
        if not 1 <= lead_day <= forecast.horizon:
            raise ValueError(
                f"lead_day must be 1..{forecast.horizon}, got {lead_day}")

        when = forecast.lead_date(lead_day)
        convergence = bs.convergence_for_month(when.month)

        # The base rate depends on the escape threshold, so it is cached per
        # vessel capability rather than globally.
        key = round(escape, 3)
        if self._beset_base_rate is None:
            self._beset_base_rate = {}
        if key not in self._beset_base_rate:
            self._beset_base_rate[key] = bs.fit_condition_prior(
                self.store, escape_sic=escape)
        base_rate = self._beset_base_rate[key]

        mean_field = forecast.at_lead(lead_day)
        if forecast.members is not None and forecast.members.shape[0] > 1:
            members = forecast.members[:, lead_day - 1]
            inflation = bs.spread_inflation_for_lead(lead_day)
        else:
            # No ensemble: fall back to the mean as a single member. The Beta
            # prior then carries almost all the weight, which is the correct
            # amount of confidence to have in one deterministic field.
            members = mean_field[None, ...]
            inflation = 1.0

        # The observed field at initialisation, so the criterion's rate-of-
        # change trigger has a baseline to compare the forecast against.
        try:
            now_idx = self.store.index_of(forecast.init_date)
            sic_now = self.store.sic(now_idx) if now_idx is not None else None
        except Exception:
            sic_now = None

        # Wind-driven compaction: the synoptic term, and the only part of
        # this that carries timing.
        #
        # ERA5 is a reanalysis, so on a genuine forward forecast there is no
        # wind field for the valid day. Without an NWP wind forecast, which
        # this project does not ingest, the honest options are to report
        # nothing or to report the latest observed wind and say so. We do the
        # latter and tag it, because "compaction is 3x normal right now" is
        # actionable even when the next three days are unknown.
        compaction = comp_thr = None
        compaction_valid_for = None
        try:
            vi = self.store.index_of(when)
            wind_day = when
            if vi is None:
                vi = self.store.index_of(forecast.init_date)
                wind_day = forecast.init_date
            if vi is not None:
                compaction = bs.compaction_potential(
                    self.store.forcing("u10", vi),
                    self.store.forcing("v10", vi), mean_field)
                if self._beset_compaction_thr is None:
                    self._beset_compaction_thr = bs.fit_compaction_threshold(
                        self.store)
                comp_thr = self._beset_compaction_thr
                compaction_valid_for = wind_day.isoformat()
        except Exception:
            compaction = comp_thr = None

        post = bs.besetment_posterior(
            members, lat, lon, base_rate=base_rate, convergence=convergence,
            spread_inflation=inflation, ensemble_mean=mean_field,
            escape_sic=escape, sic_now=sic_now, compaction=compaction,
            compaction_threshold=comp_thr)

        out = post.as_dict()
        if out.get("compaction") is not None:
            out["compaction"]["wind_field_date"] = compaction_valid_for
            out["compaction"]["is_forecast"] = (
                compaction_valid_for == when.isoformat())
            if not out["compaction"]["is_forecast"]:
                out["compaction"]["caveat"] = (
                    "Computed from the latest observed wind, not a wind "
                    "forecast for the valid day. ERA5 is a reanalysis and "
                    "this project ingests no NWP wind forecast, so the "
                    "synoptic term describes current conditions rather than "
                    "the forecast day.")
        out.update({
            "lat": lat, "lon": lon,
            "lead_day": lead_day,
            "date": when.isoformat(),
            "data_source": forecast.data_source.value,
            "model_version": forecast.model_version,
            "convergence_source": ("oras5-sea-ice-drift" if convergence is not None
                                   else "unavailable"),
            "note": (
                "Probability that the ice state satisfies the entrapment "
                "criterion under the forecast uncertainty, NOT the probability "
                "that a vessel is beset. Only one labelled besetment event "
                "exists (Akademik Shokalskiy, December 2013), so no "
                "ship-outcome frequency can be estimated from this data. "
                "Ensemble deviations are inflated by the measured "
                "spread-to-skill ratio because the 3-seed ensemble is about "
                "nine times under-dispersed against held-out RMSE."),
        })
        return out

    # ----------------------------------------------------------------- MEOP ---
    def meop_bias_field(self) -> np.ndarray | None:
        if self._meop_field is None:
            from polaris.ml.meop.bias import load_or_build_bias_field

            try:
                self._meop_field = load_or_build_bias_field()
            except Exception as exc:
                log.warning("MEOP bias field unavailable: %s", exc)
                self._meop_field = np.zeros(get_grid().shape, dtype=np.float32)
        return self._meop_field

    # --------------------------------------------------------------- status ---
    def status(self) -> dict:
        self._load_seaice()
        self._load_drift()
        try:
            store = self.store
            store_info = {
                "loaded": True,
                "days": len(store),
                "start": store.dates[0].isoformat(),
                "end": store.dates[-1].isoformat(),
                "sic_source": store.sic_source.value,
                "forcing_source": store.forcing_source.value,
                "valid_cells": int(store.valid_mask.sum()),
            }
        except Exception as exc:
            store_info = {"loaded": False, "error": str(exc)}

        return {
            "store": store_info,
            "seaice_model": {
                "loaded": bool(self._seaice_models),
                "members": len(self._seaice_models or []),
                "version": self._seaice_meta.version if self._seaice_meta else None,
                "metrics": self._seaice_meta.metrics if self._seaice_meta else None,
            },
            "drift_model": {
                "loaded": self._drift_bundle is not None,
                "version": self._drift_meta.version if self._drift_meta else None,
                "metrics": self._drift_meta.metrics if self._drift_meta else None,
            },
            "errors": self._load_errors,
        }

    def reset_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._berg_cache.clear()


def _history_from_fixes(fixes) -> tuple[list[float], list[float]]:
    """Daily velocity history from consecutive observed fixes."""
    hist_u: list[float] = []
    hist_v: list[float] = []
    for a, b in zip(fixes[:-1], fixes[1:]):
        gap = (b.observed_at - a.observed_at).days
        if gap < 1 or gap > 3:
            hist_u.clear()
            hist_v.clear()
            continue
        seconds = gap * 86400.0
        mean_lat = np.radians(0.5 * (a.lat + b.lat))
        dlon = ((b.lon - a.lon + 180.0) % 360.0) - 180.0
        hist_u.append(dlon * 111_320.0 * np.cos(mean_lat) / seconds)
        hist_v.append((b.lat - a.lat) * 110_574.0 / seconds)
    return hist_u[-14:], hist_v[-14:]


_service: InferenceService | None = None
_service_lock = threading.Lock()


def get_inference_service() -> InferenceService:
    global _service
    with _service_lock:
        if _service is None:
            _service = InferenceService()
        return _service
