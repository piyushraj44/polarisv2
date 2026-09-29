"""Shared pytest fixtures.

Tests run against a temporary SQLite database and never touch the real one.
They use the real processed data store when it exists, and are skipped with a
clear message when it does not, so a fresh clone reports "run the pipeline
first" rather than a wall of confusing failures.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault("LOG_LEVEL", "WARNING")


@pytest.fixture(scope="session")
def settings():
    from polaris.config import get_settings

    return get_settings()


@pytest.fixture(scope="session")
def store_available(settings) -> bool:
    from polaris.data.preprocess import MANIFEST

    return (settings.processed_dir / MANIFEST).exists()


@pytest.fixture(scope="session")
def store(store_available):
    if not store_available:
        pytest.skip("No processed store. Run `python -m scripts.build_dataset` first.")
    from polaris.data.preprocess import MasterStore

    return MasterStore()


@pytest.fixture(scope="session")
def grid():
    from polaris.grid import get_grid

    return get_grid()


@pytest.fixture(scope="session")
def temp_db():
    """An isolated SQLite database for the API tests."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from polaris.db.models import Base

    handle, path = tempfile.mkstemp(suffix=".db", prefix="polaris_test_")
    os.close(handle)
    url = f"sqlite:///{Path(path).as_posix()}"
    engine = create_engine(url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    maker = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    yield maker
    engine.dispose()
    try:
        os.unlink(path)
    except OSError:
        pass


@pytest.fixture(scope="session")
def client(temp_db, store_available):
    """A TestClient wired to the temporary database."""
    if not store_available:
        pytest.skip("No processed store; API tests need one.")

    from fastapi.testclient import TestClient

    from polaris.api.app import create_app
    from polaris.config import settings
    from polaris.db.base import get_db
    from polaris.db.seed import seed_vessels  # noqa: F401

    # The startup warm-up precomputes a forecast on a background thread. That
    # is right for a server and pure cost for a test run, so turn it off.
    settings.warm_forecast_on_start = False

    app = create_app()

    def override_db():
        db = temp_db()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db

    # Seed the temp database directly rather than through session_scope, which
    # is bound to the real engine.
    from datetime import date, timedelta

    from polaris.db.models import Iceberg, IcebergFix, Vessel
    from polaris.routing.vessels import DEMO_VESSELS

    db = temp_db()
    try:
        for spec in DEMO_VESSELS:
            vessel = Vessel(ship_id=spec["ship_id"])
            for key, value in spec.items():
                if key != "ship_id":
                    setattr(vessel, key, value)
            db.add(vessel)

        # Two icebergs with short observed tracks: one drifting, one grounded.
        # Enough for the registry endpoints to be exercised rather than skipped.
        anchor = date(2023, 12, 20)
        for berg_id, lat0, lon0, drift in (("TEST-A", -66.6, 79.0, 0.05),
                                           ("TEST-B", -66.9, 81.5, 0.0)):
            berg = Iceberg(iceberg_id=berg_id, name=berg_id, length_km=30.0,
                           width_km=15.0, draft_m=140.0, freeboard_m=21.0,
                           source="test fixture", first_seen=anchor,
                           last_seen=anchor + timedelta(days=15), is_active=True)
            db.add(berg)
            db.flush()
            for k in range(16):
                db.add(IcebergFix(
                    iceberg_pk=berg.id, observed_at=anchor + timedelta(days=k),
                    lat=lat0 + drift * k * 0.1, lon=lon0 + drift * k,
                    is_prediction=False, lead_day=0))
        db.commit()
    finally:
        db.close()

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def demo_vessel():
    from polaris.routing.vessels import default_profile

    return default_profile()
