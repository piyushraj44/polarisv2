"""Populate the database from the processed data and the demo definitions.

Idempotent: safe to re-run. Existing rows are updated, not duplicated.

Seeds:
  * the bootstrap admin user, from BOOTSTRAP_ADMIN_* settings,
  * the demo vessel fleet,
  * the iceberg registry and observed fixes from the real BYU/NIC tracks,
  * MEOP seal profiles with their observed-minus-model anomalies,
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import select

from polaris.config import settings
from polaris.db.base import init_db, session_scope
from polaris.db.models import (
    DataSource, Iceberg, IcebergFix, SealProfile, User, UserRole,
    Vessel,
)
from polaris.logging_conf import get_logger
from polaris.routing.vessels import DEMO_VESSELS

log = get_logger(__name__)


def seed_admin() -> None:
    from polaris.api.security import hash_password

    with session_scope() as db:
        email = settings.bootstrap_admin_email.lower()
        user = db.scalar(select(User).where(User.email == email))
        if user is not None:
            log.info("Admin %s already exists.", email)
            return
        db.add(User(
            email=email, full_name="POLARIS Administrator",
            hashed_password=hash_password(settings.bootstrap_admin_password),
            role=UserRole.ADMIN, is_active=True,
        ))
        log.info("Created admin %s", email)
        if settings.bootstrap_admin_password == "polaris-admin":
            log.warning("The admin password is the insecure default. "
                        "Set BOOTSTRAP_ADMIN_PASSWORD before any real deployment.")


def seed_vessels() -> int:
    with session_scope() as db:
        written = 0
        for spec in DEMO_VESSELS:
            vessel = db.scalar(select(Vessel).where(Vessel.ship_id == spec["ship_id"]))
            if vessel is None:
                vessel = Vessel(ship_id=spec["ship_id"])
                db.add(vessel)
                written += 1
            for key, value in spec.items():
                if key != "ship_id":
                    setattr(vessel, key, value)
        # Retire seeded demo profiles that are no longer in the fleet, so a
        # database seeded by an older version stops offering them. Vessels an
        # operator registered (is_demo False) are never touched, and a demo
        # profile that stored voyages still reference is kept rather than
        # taking that history with it.
        keep = {spec["ship_id"] for spec in DEMO_VESSELS}
        retired = 0
        for vessel in db.scalars(select(Vessel).where(Vessel.is_demo.is_(True))).all():
            if vessel.ship_id in keep:
                continue
            if vessel.voyages:
                log.warning("Kept retired demo vessel %s: stored voyages use it.",
                            vessel.ship_id)
                continue
            db.delete(vessel)
            retired += 1
        log.info("Vessels seeded (%d new, %d total, %d retired).",
                 written, len(DEMO_VESSELS), retired)
        return written


def seed_icebergs(min_fixes: int = 60, max_bergs: int | None = None) -> int:
    """Load real BYU/NIC tracks into the registry."""
    from polaris.data.sources import icebergs as source
    from polaris.ml.drift.physics import BergGeometry

    tracks = source.load_tracks(start=settings.train_start, end=settings.test_end,
                                min_fixes=min_fixes)
    berg_ids = sorted(tracks["iceberg_id"].unique())
    if max_bergs:
        berg_ids = berg_ids[:max_bergs]

    written = 0
    with session_scope() as db:
        for berg_id in berg_ids:
            grp = tracks[tracks["iceberg_id"] == berg_id].sort_values("date")
            geometry = BergGeometry.from_size(float(grp["length_km"].iloc[0]),
                                              float(grp["width_km"].iloc[0]))
            berg = db.scalar(select(Iceberg).where(Iceberg.iceberg_id == berg_id))
            if berg is None:
                berg = Iceberg(iceberg_id=berg_id)
                db.add(berg)
                db.flush()
                written += 1
            berg.name = berg_id
            berg.length_km = geometry.length_km
            berg.width_km = geometry.width_km
            berg.draft_m = geometry.draft_m
            berg.freeboard_m = geometry.freeboard_m
            berg.source = "BYU/NIC consolidated v8.0"
            berg.first_seen = grp["date"].iloc[0]
            berg.last_seen = grp["date"].iloc[-1]
            berg.is_active = True

            existing = {f.observed_at for f in berg.fixes if not f.is_prediction}
            for row in grp.itertuples():
                if row.date in existing:
                    continue
                db.add(IcebergFix(
                    iceberg_pk=berg.id, observed_at=row.date,
                    lat=float(row.lat), lon=float(row.lon),
                    is_prediction=False, lead_day=0,
                ))
        log.info("Icebergs seeded: %d new, %d total in this window.",
                 written, len(berg_ids))
    return written


def seed_seals(n_profiles: int = 320) -> int:
    """Load seal profiles with their anomalies into the database."""
    from polaris.ml.meop import bias

    built = bias.build_bias_field(n_profiles=n_profiles)
    anomalies = built["anomalies"]
    is_synthetic = built["summary"]["data_source"] == "synthetic"

    written = 0
    with session_scope() as db:
        for row in anomalies.itertuples():
            existing = db.scalar(
                select(SealProfile).where(SealProfile.profile_id == row.profile_id))
            if existing is None:
                existing = SealProfile(profile_id=row.profile_id)
                db.add(existing)
                written += 1
            existing.platform_code = row.platform_code
            existing.species = row.species
            existing.profile_date = row.date
            existing.lat = float(row.lat)
            existing.lon = float(row.lon)
            existing.max_depth_m = float(row.max_depth_m)
            existing.ref_depth_m = float(row.ref_depth_m)
            existing.obs_temperature_c = _maybe(row.obs_temperature_c)
            existing.model_temperature_c = _maybe(row.model_temperature_c)
            existing.temperature_anomaly_c = _maybe(row.temperature_anomaly_c)
            existing.obs_salinity_psu = _maybe(row.obs_salinity_psu)
            existing.model_salinity_psu = _maybe(row.model_salinity_psu)
            existing.salinity_anomaly_psu = _maybe(row.salinity_anomaly_psu)
            existing.n_levels = len(row.levels)
            existing.levels = row.levels
            existing.source = row.source
            existing.data_source = (DataSource.SYNTHETIC if is_synthetic
                                    else DataSource.OBSERVED)
        log.info("Seal profiles seeded: %d new, %d total (%s).",
                 written, len(anomalies),
                 "SYNTHETIC" if is_synthetic else "real MEOP")
    return written


def _maybe(value):
    import math

    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def seed_all(skip_icebergs: bool = False, skip_seals: bool = False) -> None:
    init_db()
    seed_admin()
    seed_vessels()
    if not skip_icebergs:
        seed_icebergs()
    if not skip_seals:
        seed_seals()

    from polaris.ml import registry

    registry.sync_to_database()
    log.info("Seeding complete.")
