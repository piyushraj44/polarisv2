"""Pydantic request/response models. This file IS the frontend contract.

Cross-cutting conventions, applied everywhere:

* Coordinates are always WGS-84 longitude/latitude in decimal degrees, and
  always in [lon, lat] order in arrays, matching GeoJSON. The polar
  stereographic grid is an internal detail no client needs to know about.
* Distances are kilometres, durations hours, fuel tonnes, speeds knots,
  concentration a fraction in [0, 1] (not a percentage). CO2 is tonnes: the
  fuel figure times 3.206, the IMO factor for gas oil.
* Every substantive response carries a `meta` object naming the data source,
  the model version, and whether the numbers are synthetic. Clients should
  surface `meta.synthetic` prominently.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import (BaseModel, ConfigDict, EmailStr, Field, computed_field,
                      field_validator)

from polaris.routing.vessels import co2_tonnes

# --------------------------------------------------------------------- meta ---
DataSourceLiteral = Literal["observed", "model", "baseline", "synthetic"]


class Meta(BaseModel):
    """Provenance attached to every substantive response."""

    data_source: DataSourceLiteral = Field(
        description="observed = real satellite/reanalysis input; model = trained ML "
                    "output; baseline = persistence/climatology fallback; "
                    "synthetic = generated stand-in, NOT real data.")
    synthetic: bool = Field(
        description="True when any input was generated rather than observed. "
                    "Clients must display a warning when this is true.")
    model_version: str | None = None
    generated_at: datetime
    grid: str = "EPSG:3412 NSIDC South 25 km, 332x316"
    notes: str | None = None

    model_config = ConfigDict(protected_namespaces=())


class ErrorDetail(BaseModel):
    """Uniform error envelope. Every 4xx/5xx uses this shape."""

    error: str = Field(description="Machine-readable error code, e.g. NO_ROUTE_FOUND.")
    message: str = Field(description="Human-readable explanation.")
    detail: dict[str, Any] | None = None


# --------------------------------------------------------------------- auth ---
class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    full_name: str | None = Field(default=None, max_length=255)
    role: Literal["navigator", "analyst"] = "navigator"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    full_name: str | None
    role: str
    is_active: bool

    @field_validator("role", mode="before")
    @classmethod
    def _enum_value(cls, v: Any) -> str:
        return getattr(v, "value", v)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Token lifetime in seconds.")
    user: UserOut


# ------------------------------------------------------------------ health ---
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    version: str
    environment: str
    database: bool
    store: dict[str, Any]
    seaice_model: dict[str, Any]
    drift_model: dict[str, Any]
    llm: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------- sea ice ---
class GridInfo(BaseModel):
    crs: str
    ny: int
    nx: int
    cell_size_m: float
    lat_min: float
    lat_max: float


class SeaIceField(BaseModel):
    """A concentration field, downsampled for transport.

    The native grid is 332x316 = 104 912 cells. Sending that as JSON is ~2 MB
    per layer, so `stride` subsamples it; `stride=4` gives a 83x79 preview that
    is plenty for a web map. `values` is row-major with null for land/no-data.
    """

    date: date
    lead_day: int = Field(description="0 for an observed field; 1..7 for a forecast.")
    stride: int
    ny: int
    nx: int
    values: list[list[float | None]]
    uncertainty: list[list[float | None]] | None = None
    lat_bounds: list[float]
    lon_bounds: list[float]
    extent_km2: float
    meta: Meta


class SeaIcePoint(BaseModel):
    lat: float
    lon: float
    sic: float
    uncertainty: float | None = None
    date: date
    lead_day: int
    navigable_for_ice_class: dict[str, bool]
    meta: Meta


class ForecastSummary(BaseModel):
    init_date: date
    horizon_days: int
    n_ensemble_members: int
    lead_days: list[dict[str, Any]] = Field(
        description="Per lead day: date, extent_km2, mean_sic, mean_uncertainty.")
    meta: Meta


# ---------------------------------------------------------------- icebergs ---
class IcebergSummary(BaseModel):
    iceberg_id: str
    name: str | None
    length_km: float
    width_km: float
    draft_m: float
    lat: float
    lon: float
    last_observed: date
    is_active: bool
    is_grounded: bool = Field(
        description="Derived from recent observed mobility, not from bathymetry.")
    source: str


class IcebergPrediction(BaseModel):
    lead_day: int
    date: date
    lat: float
    lon: float
    u_ms: float
    v_ms: float
    physics_lat: float
    physics_lon: float
    residual_u_ms: float
    residual_v_ms: float
    uncertainty_km: float


class IcebergDetail(BaseModel):
    iceberg_id: str
    name: str | None
    geometry: dict[str, Any]
    anchor: dict[str, Any]
    method: Literal["hybrid", "physics_only"]
    observed_track: list[dict[str, Any]]
    predictions: list[IcebergPrediction]
    meta: Meta


# ----------------------------------------------------------------- vessels ---
class VesselOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    ship_id: str
    name: str
    flag: str | None
    ice_class: str
    length_m: float
    draft_m: float
    service_speed_kn: float
    base_fuel_tph: float | None = None
    max_sic: float | None = None
    is_demo: bool
    notes: str | None = None

    @field_validator("ice_class", mode="before")
    @classmethod
    def _enum_value(cls, v: Any) -> str:
        return getattr(v, "value", v)


class VesselCreate(BaseModel):
    """A vessel added by an operator at the console.

    `ship_id` is optional: most users are adding their own ship and should not
    have to invent a stable identifier, so one is derived from the name when
    it is omitted. Bounds are deliberately wide enough for anything from a
    small expedition charter to a heavy icebreaker, and tight enough that a
    typo does not silently produce a hull that outruns physics.
    """

    name: str = Field(min_length=2, max_length=120)
    ice_class: Literal["PC3", "PC5", "PC7", "1A_SUPER", "1A", "NONE"] = "PC5"
    length_m: float = Field(default=100.0, gt=5.0, le=400.0)
    draft_m: float = Field(default=7.0, gt=0.5, le=25.0)
    service_speed_kn: float = Field(default=12.0, gt=1.0, le=30.0)
    base_fuel_tph: float = Field(
        default=1.1, gt=0.0, le=20.0,
        description="Tonnes of fuel per hour at service speed in open water.")
    flag: str | None = Field(default=None, max_length=64)
    ship_id: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=500)


# ------------------------------------------------------------------ routes ---
class Waypoint(BaseModel):
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=-40, description="Southern Ocean only.")


class RouteRequest(BaseModel):
    origin: Waypoint
    destination: Waypoint
    ship_id: str = Field(default="POLARIS-DEMO-1")
    departure_date: date | None = Field(
        default=None, description="Defaults to the latest day in the store.")
    lead_day: int = Field(default=1, ge=0, le=7,
                          description="0 uses the observed field; 1..7 use the forecast.")
    profiles: list[Literal["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"]] | None = None
    include_icebergs: bool = True
    include_segments: bool = False
    diversify: bool = Field(
        default=False,
        description="Force visually distinct corridors when the weight profiles "
                    "converge. Off by default: in light ice the profiles legitimately "
                    "agree, and manufacturing a different route there produces one "
                    "that is worse on every axis.")
    persist: bool = Field(default=False,
                          description="Save the route to the database and return its id.")
    include_baseline: bool = Field(
        default=True,
        description="Compute the conventional climatology-planned passage so "
                    "each option can report what it saves against it. Costs "
                    "one extra search; turn it off for bulk planning where "
                    "the saving is not being shown.")
    berg_block_probability: float | None = Field(
        default=None, ge=0.01, le=0.95,
        description="Iceberg risk tolerance: cells where the posterior "
                    "probability of a berg exceeds this are blocked. Lower is "
                    "more cautious and widens every exclusion zone. Only has "
                    "an effect when use_iceberg_posterior is set. Defaults to "
                    "the server setting.")
    use_iceberg_posterior: bool = Field(
        default=False,
        description="Plan against the Bayesian posterior hazard field instead "
                    "of a fixed exclusion radius. The exclusion zone then "
                    "follows a stated risk tolerance and tightens on recently "
                    "observed bergs. Off by default: it runs a particle filter "
                    "per iceberg, so the first request for a given day is slow.")

    @field_validator("profiles")
    @classmethod
    def _dedupe(cls, v: list[str] | None) -> list[str] | None:
        return list(dict.fromkeys(v)) if v else v


class RouteOptionOut(BaseModel):
    route_id: str | None = None
    profile: str
    waypoints: list[list[float]] = Field(description="[[lon, lat], ...] GeoJSON order.")
    distance_km: float
    duration_hours: float
    fuel_tonnes: float
    risk_score: float
    risk_band: str
    max_sic: float
    mean_sic: float
    heavy_ice_km: float
    closest_iceberg_km: float | None
    mean_speed_kn: float
    risk_breakdown: dict[str, float]
    weights: dict[str, float]
    diversified: bool
    saving: dict[str, Any] = Field(
        default_factory=dict,
        description="What this corridor saves against the conventional "
                    "climatology-planned passage: fuel in tonnes and percent, "
                    "and hours. `available` is false when no conventional "
                    "route exists for this hull on this date.")
    polar_code: dict[str, Any] | None = Field(
        default=None,
        description="IMO POLARIS (MSC.1/Circ.1519) along this route at the ice "
                    "the hull meets on arrival: the minimum Risk Index Outcome, "
                    "the worst operation level from Table 1.1, km at each level, "
                    "and the ice-type assumption it rests on (the forecast gives "
                    "concentration, not ice type). None where not computed.")
    escape: dict[str, Any] | None = Field(
        default=None,
        description="The way back to the open sea along this route, at the "
                    "times the hull reaches each leg: hours to water under "
                    "15% ice joined to the ocean, through water this hull may "
                    "enter, at its own speed. `cut_off` means the corridor "
                    "behind closes somewhere before the final approach. None "
                    "where not computed.")
    ice_risk: dict[str, Any] | None = Field(
        default=None,
        description="The calibrated chance that the ice is above this hull's "
                    "limit where the ship will be, per leg at arrival time: "
                    "the worst leg and the expected km above the limit, from a "
                    "table of how often forecasts like these were above it "
                    "(fitted 2021-01..2023-06, scored on Jul-Dec 2023). None "
                    "where not computed.")
    stress: dict[str, Any] | None = Field(
        default=None,
        description="Probabilistic stress test: for each drifting berg near the "
                    "route, the share of its particle cloud whose closest "
                    "approach to the ship, in space and time, is under its "
                    "half-length plus the standoff. `fragility` is the largest "
                    "share, `robustness` one minus it. Not a probability of "
                    "collision. None where not computed.")
    segments: list[dict[str, Any]] | None = None

    @computed_field(description="CO2 from the fuel burned, in tonnes: "
                                "`fuel_tonnes` times 3.206, the IMO factor for "
                                "diesel/gas oil (MEPC.364(79)). Heavy fuel oil "
                                "is banned south of 60 S (MARPOL Annex I, "
                                "regulation 43).")
    @property
    def co2_tonnes(self) -> float:
        return round(co2_tonnes(self.fuel_tonnes), 3)


class AdvisoryOut(BaseModel):
    advisory_id: str
    code: str
    severity: Literal["info", "caution", "warning", "critical"]
    title: str
    message: str
    lat: float | None = None
    lon: float | None = None
    evidence: dict[str, Any]
    generated_by: str


class RouteResponse(BaseModel):
    request: RouteRequest
    vessel: VesselOut
    forecast_date: date
    lead_day: int
    options: list[RouteOptionOut]
    comparison: dict[str, Any]
    advisories: list[AdvisoryOut]
    iceberg_count: int
    relaxation: dict[str, Any] = Field(
        default_factory=dict,
        description="Present only when no route exists inside the vessel's "
                    "own limits. Carries a route found by lifting the iceberg "
                    "exclusion and, if needed, the ice-class limit, together "
                    "with exactly what was lifted and how much of the track "
                    "the hull could not actually transit. Advisory only: it "
                    "shows where the closure is, it is not a route to sail.")
    baseline: dict[str, Any] = Field(
        default_factory=dict,
        description="The conventional passage every option's saving is "
                    "measured against: planned on the day-of-year "
                    "climatology, scored on the field that verified. It is a "
                    "real navigable route under the same land mask and "
                    "ice-class limit, not a geometric shortest path.")
    computation_ms: float
    meta: Meta


class ConflictRequest(BaseModel):
    """A planned track, for checking against the drifting iceberg field."""

    waypoints: list[Waypoint] = Field(
        min_length=2,
        description="The planned track. Usually the waypoints of a route "
                    "option returned by /routes/optimize.")
    ship_id: str = Field(default="POLARIS-DEMO-1")
    departure_date: date | None = None
    lead_day: int = Field(default=1, ge=0, le=7)
    horizon_days: int = Field(default=7, ge=1, le=14)
    max_bergs: int = Field(
        default=8, ge=1, le=30,
        description="Cap on how many of the nearest bergs are rolled out. "
                    "Each costs a drift forecast and a particle filter.")


class ConflictResponse(BaseModel):
    departure_date: date
    total_hours: float
    conflicts: list[dict[str, Any]]
    screened: int = Field(description="Bergs in the catalogue considered.")
    quantity: str
    not_a_claim_about: str
    meta: Meta


class AvoidRequest(BaseModel):
    """Plan a passage that keeps clear of specific, named icebergs.

    This is the request behind the console's Divert action. It differs from
    /routes/optimize in kind, not in degree: the named bergs become a hard
    exclusion that cannot be traded against fuel or time, and the result is
    verified against the conflict engine before it is returned.
    """

    origin: Waypoint
    destination: Waypoint
    ship_id: str = Field(default="POLARIS-DEMO-1")
    iceberg_ids: list[str] = Field(
        min_length=1, max_length=20,
        description="The bergs to keep clear of entirely. Normally the ids "
                    "the console flagged as breaching their credible radius.")
    departure_date: date | None = None
    lead_day: int = Field(default=1, ge=0, le=7)
    profile: Literal["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"] = "SAFETY_FIRST"
    horizon_days: int = Field(default=7, ge=1, le=14)
    include_segments: bool = False
    sailed_segments: list[dict[str, Any]] | None = Field(
        default=None, max_length=20000,
        description="The part of the passage already sailed, departure to the "
                    "vessel's position, as scored segments carrying `hours`. "
                    "When given, `origin` must be where they end, the named "
                    "bergs are checked at the times the hull will actually "
                    "reach each point, and the route returned is the WHOLE "
                    "voyage: these segments unchanged, then the diversion, "
                    "scored as one passage.")


class AvoidResponse(BaseModel):
    found: bool
    partial: bool = Field(
        default=False,
        description="True when no route clears the bergs entirely and `route` "
                    "is instead the widest berth available. Not verified "
                    "clear: the least bad option, not a safe one.")
    achieved_km: float = Field(
        default=0.0,
        description="On a partial result, the standoff the track actually "
                    "achieves, measured against the berg envelopes.")
    route: RouteOptionOut | None
    avoided_ids: list[str]
    residual_ids: list[str] = Field(
        description="Bergs still inside their credible radius. Empty whenever "
                    "`found` is true, by construction.")
    clearance_km: float
    attempts: int
    excluded_cells: int
    reason: str
    cost: dict[str, Any] = Field(
        default_factory=dict,
        description="What the diversion costs against the route it replaces: "
                    "extra distance, hours and fuel. Avoidance is rarely free "
                    "and the navigator is told the price.")
    advisories: list[AdvisoryOut] = Field(default_factory=list)
    meta: Meta


class RerouteRequest(BaseModel):
    current_position: Waypoint
    destination: Waypoint
    ship_id: str = "POLARIS-DEMO-1"
    original_route_id: str | None = None
    trigger: str = Field(default="manual",
                         description="Why the reroute was requested, echoed back.")
    departure_date: date | None = None
    lead_day: int = Field(default=1, ge=0, le=7)
    profile: Literal["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"] = "BALANCED"


class RerouteResponse(BaseModel):
    trigger: str
    reason: str
    new_route: RouteOptionOut
    original: RouteOptionOut | None
    delta: dict[str, float]
    advisories: list[AdvisoryOut]
    meta: Meta


# ------------------------------------------------------------------- seals ---
class SealProfileOut(BaseModel):
    profile_id: str
    platform_code: str
    species: str | None
    date: date
    lat: float
    lon: float
    max_depth_m: float
    ref_depth_m: float
    obs_temperature_c: float | None
    model_temperature_c: float | None
    temperature_anomaly_c: float | None
    obs_salinity_psu: float | None
    salinity_anomaly_psu: float | None
    source: str
    data_source: str


class SealProfileDetail(SealProfileOut):
    levels: list[dict[str, Any]]


class SealCoverage(BaseModel):
    n_profiles: int
    date_range: list[str]
    ref_depth_m: float
    decorrelation_radius_km: float
    mean_anomaly_c: float
    std_anomaly_c: float
    coverage_fraction: float
    data_source: str
    caveat: str


# ------------------------------------------------------------- briefing/ml ---
class BriefingRequest(BaseModel):
    advisories: list[AdvisoryOut] = Field(min_length=1, max_length=25)


class BriefingResponse(BaseModel):
    text: str
    generated_by: Literal["llm", "rules"]
    model: str | None
    deterministic: bool
    fallback_reason: str | None
    source_advisory_ids: list[str]

    model_config = ConfigDict(protected_namespaces=())


class ModelInfo(BaseModel):
    kind: str
    version: str
    trained_at: str
    is_active: bool
    train_rows: int
    hyperparameters: dict[str, Any]
    metrics: dict[str, Any]
    data_source: str
    notes: str


# ----------------------------------------------------------------- voyages ---
class VoyageCreate(BaseModel):
    """Start monitoring a voyage along a route the navigator has chosen.

    `segments` are the chosen option's scored segments, exactly as
    /routes/optimize returns them with `include_segments`. The route is
    re-validated here - geometry, then every hard constraint at the times the
    hull will reach each part of it - before it is accepted as the active
    route. A route that fails is not silently replaced: the voyage opens
    ROUTE_INVALID with a proposal for the navigator, or NO_SAFE_ROUTE.
    """

    origin: Waypoint
    destination: Waypoint
    ship_id: str = Field(default="POLARIS-DEMO-1")
    departure_date: date | None = None
    objective: Literal["SAFETY_FIRST", "BALANCED", "SPEED_FIRST"] = "BALANCED"
    segments: list[dict[str, Any]] = Field(min_length=1)
    start_hours: float = Field(
        default=0.0, ge=0.0,
        description="Advance the new voyage to this time straight away, for a "
                    "client that selects a route with its passage clock "
                    "already running.")
    forecast_policy: Literal["daily_reissue", "issued_at_departure"] = Field(
        default="daily_reissue",
        description="daily_reissue: each voyage day the forecast is re-run on "
                    "that day's ARCHIVED observation and iceberg fixes up to "
                    "that day - a hindcast, logged as such, using nothing "
                    "later than the simulated day. issued_at_departure: one "
                    "7-day forecast for the whole voyage; beyond its horizon "
                    "the route is reported unassessed.")


class VoyageAdvance(BaseModel):
    to_hours: float = Field(ge=0.0, description="Hours since departure.")


class VoyageDecision(BaseModel):
    proposal_id: str = Field(min_length=1, max_length=32)
    approve: bool


class VoyageState(BaseModel):
    """The whole voyage as the engine holds it. Fields are documented in
    `polaris.voyage.engine.Voyage.snapshot`."""

    voyage_id: str
    state: Literal["NORMAL", "WATCH", "REPLAN_RECOMMENDED",
                   "AWAITING_NAVIGATOR_APPROVAL", "ROUTE_INVALID",
                   "NO_SAFE_ROUTE", "ARRIVED"]
    route_valid: bool
    paused_for_decision: bool
    objective: str
    reroute_objective: str
    clock_hours: float
    sim_time: str
    position: dict[str, float]
    next_check_hours: float
    vessel: dict[str, Any]
    forecast: dict[str, Any]
    active_route: dict[str, Any]
    assessment: dict[str, Any] | None
    pending_proposal: dict[str, Any] | None
    proposal_declined_route_invalid: bool
    last_decision: dict[str, Any] | None
    counters: dict[str, int]
    events: list[dict[str, Any]]
    meta: Meta
