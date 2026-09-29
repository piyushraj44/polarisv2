"""SQLAlchemy 2.0 ORM models.

Scope note. Gridded rasters (sea-ice concentration, ERA5 forcing, forecasts)
are NOT in the database, they live as NetCDF/NPZ on disk, which is the right
store for dense float arrays. The database holds the relational entities the
API actually queries: users, vessels, voyages, saved routes, the iceberg
registry and its observed/predicted fixes, MEOP profiles, advisories, the
model registry, and a prediction audit log.
"""

from __future__ import annotations

import enum
from datetime import date, datetime, timezone

from sqlalchemy import (
    Boolean, Date, DateTime, Enum, Float, ForeignKey, Index, Integer,
    JSON, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )


# ------------------------------------------------------------------ enums ---
class UserRole(str, enum.Enum):
    ADMIN = "admin"
    NAVIGATOR = "navigator"
    ANALYST = "analyst"


class IceClass(str, enum.Enum):
    """IACS Polar Class subset plus an open-water default."""
    PC3 = "PC3"
    PC5 = "PC5"
    PC7 = "PC7"
    IA_SUPER = "1A_SUPER"
    IA = "1A"
    NONE = "NONE"


class RouteProfile(str, enum.Enum):
    SAFETY_FIRST = "SAFETY_FIRST"
    BALANCED = "BALANCED"
    SPEED_FIRST = "SPEED_FIRST"


class DataSource(str, enum.Enum):
    """Provenance tag carried on every raster-derived API response."""
    OBSERVED = "observed"      # real satellite / reanalysis input
    MODEL = "model"            # trained ML model output
    BASELINE = "baseline"      # persistence or climatology fallback
    SYNTHETIC = "synthetic"    # generated stand-in, no real observation


class Severity(str, enum.Enum):
    INFO = "info"
    CAUTION = "caution"
    WARNING = "warning"
    CRITICAL = "critical"


# ------------------------------------------------------------------ users ---
class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(255))
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(Enum(UserRole), default=UserRole.NAVIGATOR, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime)

    voyages: Mapped[list["Voyage"]] = relationship(back_populates="owner", cascade="all, delete-orphan")


# ---------------------------------------------------------------- vessels ---
class Vessel(Base, TimestampMixin):
    __tablename__ = "vessels"

    id: Mapped[int] = mapped_column(primary_key=True)
    ship_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    flag: Mapped[str | None] = mapped_column(String(64))
    ice_class: Mapped[IceClass] = mapped_column(Enum(IceClass), default=IceClass.PC5, nullable=False)
    length_m: Mapped[float] = mapped_column(Float, default=100.0)
    draft_m: Mapped[float] = mapped_column(Float, default=7.0)
    service_speed_kn: Mapped[float] = mapped_column(Float, default=12.0)
    # tonnes of fuel per hour at service speed in open water
    base_fuel_tph: Mapped[float] = mapped_column(Float, default=1.1)
    # highest SIC fraction the hull is rated to transit
    max_sic: Mapped[float] = mapped_column(Float, default=0.75)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)

    voyages: Mapped[list["Voyage"]] = relationship(back_populates="vessel")


# ---------------------------------------------------------------- voyages ---
class Voyage(Base, TimestampMixin):
    __tablename__ = "voyages"

    id: Mapped[int] = mapped_column(primary_key=True)
    voyage_ref: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    vessel_id: Mapped[int] = mapped_column(ForeignKey("vessels.id", ondelete="CASCADE"), nullable=False)
    owner_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    origin_name: Mapped[str] = mapped_column(String(128), nullable=False)
    origin_lat: Mapped[float] = mapped_column(Float, nullable=False)
    origin_lon: Mapped[float] = mapped_column(Float, nullable=False)
    dest_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dest_lat: Mapped[float] = mapped_column(Float, nullable=False)
    dest_lon: Mapped[float] = mapped_column(Float, nullable=False)
    departure_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="planned", nullable=False)

    vessel: Mapped[Vessel] = relationship(back_populates="voyages")
    owner: Mapped[User | None] = relationship(back_populates="voyages")
    routes: Mapped[list["Route"]] = relationship(back_populates="voyage", cascade="all, delete-orphan")


class Route(Base, TimestampMixin):
    """A computed route. Geometry is stored as GeoJSON-ready JSON."""
    __tablename__ = "routes"

    id: Mapped[int] = mapped_column(primary_key=True)
    route_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    voyage_id: Mapped[int | None] = mapped_column(ForeignKey("voyages.id", ondelete="CASCADE"))
    profile: Mapped[RouteProfile] = mapped_column(Enum(RouteProfile), nullable=False)
    forecast_date: Mapped[date] = mapped_column(Date, nullable=False)
    lead_day: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    distance_km: Mapped[float] = mapped_column(Float, nullable=False)
    duration_hours: Mapped[float] = mapped_column(Float, nullable=False)
    fuel_tonnes: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    max_sic: Mapped[float] = mapped_column(Float, nullable=False)
    mean_sic: Mapped[float] = mapped_column(Float, nullable=False)
    closest_iceberg_km: Mapped[float | None] = mapped_column(Float)
    data_source: Mapped[DataSource] = mapped_column(Enum(DataSource), default=DataSource.MODEL)

    waypoints: Mapped[list] = mapped_column(JSON, nullable=False)   # [[lon, lat], ...]
    segment_stats: Mapped[list] = mapped_column(JSON, default=list)
    parent_route_id: Mapped[str | None] = mapped_column(String(64))  # set on a reroute

    voyage: Mapped[Voyage | None] = relationship(back_populates="routes")
    advisories: Mapped[list["Advisory"]] = relationship(back_populates="route", cascade="all, delete-orphan")


# --------------------------------------------------------------- icebergs ---
class Iceberg(Base, TimestampMixin):
    __tablename__ = "icebergs"

    id: Mapped[int] = mapped_column(primary_key=True)
    iceberg_id: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    name: Mapped[str | None] = mapped_column(String(64))
    length_km: Mapped[float] = mapped_column(Float, default=20.0)
    width_km: Mapped[float] = mapped_column(Float, default=10.0)
    # keel + sail; sail is what the wind sees
    draft_m: Mapped[float] = mapped_column(Float, default=200.0)
    freeboard_m: Mapped[float] = mapped_column(Float, default=30.0)
    source: Mapped[str] = mapped_column(String(64), default="BYU/NIC")
    first_seen: Mapped[date | None] = mapped_column(Date)
    last_seen: Mapped[date | None] = mapped_column(Date)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    fixes: Mapped[list["IcebergFix"]] = relationship(
        back_populates="iceberg", cascade="all, delete-orphan",
        order_by="IcebergFix.observed_at",
    )


class IcebergFix(Base):
    """One position of one iceberg: observed from the tracking DB, or predicted."""
    __tablename__ = "iceberg_fixes"
    __table_args__ = (
        UniqueConstraint("iceberg_pk", "observed_at", "is_prediction", name="uq_berg_time_kind"),
        Index("ix_fix_time", "observed_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    iceberg_pk: Mapped[int] = mapped_column(ForeignKey("icebergs.id", ondelete="CASCADE"), nullable=False)
    observed_at: Mapped[date] = mapped_column(Date, nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    is_prediction: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    lead_day: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    u_ms: Mapped[float | None] = mapped_column(Float)
    v_ms: Mapped[float | None] = mapped_column(Float)
    uncertainty_km: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str | None] = mapped_column(String(64))

    iceberg: Mapped[Iceberg] = relationship(back_populates="fixes")


# ------------------------------------------------------------------- MEOP ---
class SealProfile(Base):
    """One seal-borne CTD dive profile, reduced to the layer we actually use."""
    __tablename__ = "seal_profiles"
    __table_args__ = (Index("ix_seal_time", "profile_date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    profile_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    platform_code: Mapped[str] = mapped_column(String(64), nullable=False)
    species: Mapped[str | None] = mapped_column(String(64))
    profile_date: Mapped[date] = mapped_column(Date, nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    max_depth_m: Mapped[float] = mapped_column(Float, default=0.0)
    # observed vs model at the reference depth, the whole point of this layer
    ref_depth_m: Mapped[float] = mapped_column(Float, default=100.0)
    obs_temperature_c: Mapped[float | None] = mapped_column(Float)
    model_temperature_c: Mapped[float | None] = mapped_column(Float)
    temperature_anomaly_c: Mapped[float | None] = mapped_column(Float)
    obs_salinity_psu: Mapped[float | None] = mapped_column(Float)
    model_salinity_psu: Mapped[float | None] = mapped_column(Float)
    salinity_anomaly_psu: Mapped[float | None] = mapped_column(Float)
    n_levels: Mapped[int] = mapped_column(Integer, default=0)
    levels: Mapped[list] = mapped_column(JSON, default=list)  # [{depth, temp, sal}, ...]
    source: Mapped[str] = mapped_column(String(64), default="MEOP-CTD")
    data_source: Mapped[DataSource] = mapped_column(Enum(DataSource), default=DataSource.OBSERVED)


# ------------------------------------------------------------- advisories ---
class Advisory(Base, TimestampMixin):
    __tablename__ = "advisories"

    id: Mapped[int] = mapped_column(primary_key=True)
    advisory_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    route_id: Mapped[int | None] = mapped_column(ForeignKey("routes.id", ondelete="CASCADE"))
    severity: Mapped[Severity] = mapped_column(Enum(Severity), default=Severity.INFO, nullable=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    generated_by: Mapped[str] = mapped_column(String(32), default="rules")  # rules | llm

    route: Mapped[Route | None] = relationship(back_populates="advisories")


# --------------------------------------------------------- model registry ---
class ModelArtifact(Base, TimestampMixin):
    """Everything the inference service needs to load and describe a model."""
    __tablename__ = "model_artifacts"
    __table_args__ = (UniqueConstraint("kind", "version", name="uq_model_kind_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(64), nullable=False)     # seaice_convlstm | drift_gbm | ...
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    path: Mapped[str] = mapped_column(String(512), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, default=0)
    hyperparameters: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    notes: Mapped[str] = mapped_column(Text, default="")


class PredictionLog(Base):
    """Audit trail. Every inference call lands here, cheap and useful in a demo."""
    __tablename__ = "prediction_logs"
    __table_args__ = (Index("ix_predlog_time", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    endpoint: Mapped[str] = mapped_column(String(128), nullable=False)
    model_kind: Mapped[str | None] = mapped_column(String(64))
    model_version: Mapped[str | None] = mapped_column(String(64))
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    request_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    data_source: Mapped[str | None] = mapped_column(String(32))
    success: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
