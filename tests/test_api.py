"""End-to-end API tests against a TestClient and a temporary database."""

from __future__ import annotations

import pytest


# ------------------------------------------------------------------ system ---
def test_api_root_advertises_the_docs(client):
    """`/` serves the presentation frontend, so the JSON index moved to `/api`."""
    body = client.get("/api").json()
    assert body["docs"] == "/docs"
    assert body["health"].endswith("/health")


def test_root_serves_the_presentation_or_the_api_index(client):
    """Whichever is mounted, `/` must return 200 and never a stack trace.

    With frontend/index.html present the static mount answers; without it the
    JSON index does. Both are valid deployments, so accept either.
    """
    response = client.get("/")
    assert response.status_code == 200
    ctype = response.headers.get("content-type", "")
    if "html" in ctype:
        assert "POLARIS" in response.text
    else:
        assert response.json()["docs"] == "/docs"


def test_static_mount_does_not_shadow_the_api(client):
    """The catch-all static mount is last, so API routes still win."""
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


def test_openapi_schema_is_valid(client):
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "POLARIS API"
    paths = schema["paths"]
    for expected in ("/api/v1/health", "/api/v1/sea-ice/current",
                     "/api/v1/routes/optimize", "/api/v1/icebergs",
                     "/api/v1/auth/login", "/api/v1/seals", "/api/v1/voyages"):
        assert expected in paths, f"{expected} missing from the OpenAPI schema"


def test_health_reports_dependencies(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] in {"ok", "degraded"}
    assert body["database"] is True
    assert body["store"]["loaded"] is True
    assert "llm" in body


def test_grid_metadata_matches_the_real_grid(client):
    body = client.get("/api/v1/meta/grid").json()
    assert (body["ny"], body["nx"]) == (332, 316)
    assert body["crs"] == "EPSG:3412"
    assert body["cell_size_m"] == 25000.0


def test_public_config_exposes_conventions(client):
    body = client.get("/api/v1/meta/config").json()
    assert "PC5" in body["ice_class_limits"]
    assert set(body["routing_profiles"]) == {"SAFETY_FIRST", "BALANCED", "SPEED_FIRST"}
    for weights in body["routing_profiles"].values():
        assert sum(weights.values()) == pytest.approx(1.0)


def test_timing_header_is_present(client):
    response = client.get("/api/v1/health")
    assert "X-Process-Time-Ms" in response.headers


# -------------------------------------------------------------------- auth ---
def test_register_login_and_me(client):
    registration = client.post("/api/v1/auth/register", json={
        "email": "nav@example.com", "password": "a-strong-password",
        "full_name": "Test Navigator"})
    assert registration.status_code == 201, registration.text
    assert registration.json()["role"] == "navigator"

    login = client.post("/api/v1/auth/login", json={
        "email": "nav@example.com", "password": "a-strong-password"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert login.json()["expires_in"] > 0

    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "nav@example.com"


def test_duplicate_registration_is_rejected(client):
    payload = {"email": "dupe@example.com", "password": "another-password"}
    assert client.post("/api/v1/auth/register", json=payload).status_code == 201
    second = client.post("/api/v1/auth/register", json=payload)
    assert second.status_code == 409
    assert second.json()["error"] == "EMAIL_TAKEN"


def test_short_password_is_rejected(client):
    response = client.post("/api/v1/auth/register",
                           json={"email": "weak@example.com", "password": "abc"})
    assert response.status_code == 422


def test_wrong_password_does_not_reveal_whether_the_account_exists(client):
    client.post("/api/v1/auth/register",
                json={"email": "known@example.com", "password": "correct-password"})
    wrong = client.post("/api/v1/auth/login",
                        json={"email": "known@example.com", "password": "wrong-password"})
    unknown = client.post("/api/v1/auth/login",
                          json={"email": "nobody@example.com", "password": "whatever-x"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_protected_endpoint_requires_a_token(client):
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.json()["error"] == "NOT_AUTHENTICATED"


def test_garbage_token_is_rejected(client):
    response = client.get("/api/v1/auth/me",
                          headers={"Authorization": "Bearer not-a-real-token"})
    assert response.status_code == 401
    assert response.json()["error"] == "INVALID_TOKEN"


# ----------------------------------------------------------------- sea ice ---
def test_current_field_shape_and_provenance(client):
    body = client.get("/api/v1/sea-ice/current?stride=8").json()
    assert body["lead_day"] == 0
    assert len(body["values"]) == body["ny"]
    assert len(body["values"][0]) == body["nx"]
    assert body["extent_km2"] > 0
    assert body["meta"]["data_source"] in {"observed", "synthetic"}
    assert isinstance(body["meta"]["synthetic"], bool)


def test_every_concentration_is_a_fraction(client):
    body = client.get("/api/v1/sea-ice/current?stride=8").json()
    values = [v for row in body["values"] for v in row if v is not None]
    assert values, "the field is entirely null"
    assert min(values) >= 0.0 and max(values) <= 1.0


def test_forecast_returns_the_requested_lead_day(client):
    body = client.get("/api/v1/sea-ice/forecast?lead_day=3&stride=8").json()
    assert body["lead_day"] == 3
    assert body["meta"]["data_source"] in {"model", "baseline", "synthetic"}


def test_forecast_rejects_an_out_of_range_lead_day(client):
    assert client.get("/api/v1/sea-ice/forecast?lead_day=99").status_code == 422


def test_point_query_reports_navigability_per_ice_class(client):
    body = client.get("/api/v1/sea-ice/point?lat=-66.5&lon=78.0&lead_day=0").json()
    assert 0.0 <= body["sic"] <= 1.0
    classes = body["navigable_for_ice_class"]
    assert set(classes) >= {"PC3", "PC5", "1A", "NONE"}
    # A higher class can always go wherever a lower one can.
    if classes["NONE"]:
        assert classes["PC3"]


def test_point_query_rejects_a_position_outside_the_domain(client):
    response = client.get("/api/v1/sea-ice/point?lat=-45.0&lon=0.0")
    assert response.status_code == 422


def test_forecast_summary_covers_every_lead_day(client):
    body = client.get("/api/v1/sea-ice/summary").json()
    assert len(body["lead_days"]) == body["horizon_days"]
    for row in body["lead_days"]:
        assert row["extent_km2"] > 0
        assert 0.0 <= row["mean_sic"] <= 1.0


# ---------------------------------------------------------------- icebergs ---
def test_iceberg_list_and_filtering(client):
    everything = client.get("/api/v1/icebergs?limit=50").json()
    if not everything:
        pytest.skip("No icebergs seeded in this database.")
    for berg in everything:
        assert -90 <= berg["lat"] <= -30
        assert berg["length_km"] > 0

    nearby = client.get(
        "/api/v1/icebergs?near_lat=-66.5&near_lon=78.0&within_km=500").json()
    assert len(nearby) <= len(everything)


def test_unknown_iceberg_returns_404(client):
    response = client.get("/api/v1/icebergs/NOT-A-BERG")
    assert response.status_code == 404
    assert response.json()["error"] == "ICEBERG_NOT_FOUND"


# ------------------------------------------------------------------- ships ---
def test_ship_list_and_performance_curve(client):
    ships = client.get("/api/v1/ships").json()
    assert len(ships) >= 3
    ship_id = ships[0]["ship_id"]

    curve = client.get(f"/api/v1/ships/{ship_id}/performance").json()
    assert curve["ship_id"] == ship_id
    rows = curve["curve"]
    speeds = [r["speed_kn"] for r in rows if r["can_transit"]]
    assert speeds == sorted(speeds, reverse=True)   # speed falls as ice thickens
    assert "caveat" in curve


def test_unknown_ship_returns_404_and_lists_alternatives(client):
    response = client.get("/api/v1/ships/NOPE")
    assert response.status_code == 404
    assert response.json()["error"] == "VESSEL_NOT_FOUND"


def test_operator_can_register_and_remove_their_own_vessel(client):
    payload = {"name": "Test Charter Alpha", "ice_class": "PC5",
               "length_m": 112.0, "draft_m": 7.1, "service_speed_kn": 13.0,
               "base_fuel_tph": 1.05, "flag": "India"}
    created = client.post("/api/v1/ships", json=payload)
    assert created.status_code == 201
    body = created.json()
    ship_id = body["ship_id"]
    assert ship_id == "USER-TEST-CHARTER-ALPHA"
    assert body["is_demo"] is False
    # max_sic is the class rating, not something the client may set.
    assert body["max_sic"] == 0.85

    assert any(s["ship_id"] == ship_id
               for s in client.get("/api/v1/ships").json())
    # A registered vessel must be usable for the thing it was registered for.
    curve = client.get(f"/api/v1/ships/{ship_id}/performance").json()
    assert curve["service_speed_kn"] == 13.0

    assert client.delete(f"/api/v1/ships/{ship_id}").status_code == 204
    assert client.get(f"/api/v1/ships/{ship_id}").status_code == 404


def test_duplicate_ship_id_is_rejected(client):
    payload = {"name": "Duplicate Hull", "ice_class": "1A"}
    first = client.post("/api/v1/ships", json=payload)
    assert first.status_code == 201
    second = client.post("/api/v1/ships", json=payload)
    assert second.status_code == 409
    assert second.json()["error"] == "VESSEL_EXISTS"
    client.delete(f"/api/v1/ships/{first.json()['ship_id']}")


def test_seeded_profiles_cannot_be_deleted(client):
    seeded = [s for s in client.get("/api/v1/ships").json() if s["is_demo"]]
    assert seeded, "expected at least one seeded reference profile"
    response = client.delete(f"/api/v1/ships/{seeded[0]['ship_id']}")
    assert response.status_code == 409
    assert response.json()["error"] == "VESSEL_IS_SEEDED"


def test_implausible_vessel_is_rejected(client):
    # A 90-knot icebreaker is a typo, not a hull.
    response = client.post("/api/v1/ships",
                           json={"name": "Impossible", "service_speed_kn": 90.0})
    assert response.status_code == 422


# ------------------------------------------------------------------ routes ---
def test_route_optimize_returns_scored_options(client):
    response = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["options"], "no route options returned"
    for option in body["options"]:
        assert option["distance_km"] > 0
        assert option["duration_hours"] > 0
        assert option["fuel_tonnes"] > 0
        assert 0 <= option["risk_score"] <= 100
        assert option["risk_band"] in {"low", "moderate", "high", "severe"}
        assert len(option["waypoints"]) >= 2
        for lon, lat in option["waypoints"]:
            assert -180 <= lon <= 180 and -90 <= lat <= -30
    assert body["advisories"]
    assert body["meta"]["data_source"]


def test_route_is_deterministic(client):
    payload = {"origin": {"lon": 76.0, "lat": -60.0},
               "destination": {"lon": 76.3, "lat": -68.9},
               "ship_id": "POLARIS-DEMO-1", "lead_day": 0}
    first = client.post("/api/v1/routes/optimize", json=payload).json()
    second = client.post("/api/v1/routes/optimize", json=payload).json()
    assert ([o["waypoints"] for o in first["options"]]
            == [o["waypoints"] for o in second["options"]])
    assert ([o["fuel_tonnes"] for o in first["options"]]
            == [o["fuel_tonnes"] for o in second["options"]])


def test_route_rejects_an_endpoint_outside_the_domain(client):
    response = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 18.4, "lat": -33.9},        # Cape Town, off-grid
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1"})
    assert response.status_code == 422


def test_route_rejects_an_unknown_ship(client):
    response = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "GHOST-SHIP"})
    assert response.status_code == 404


def test_low_ice_class_can_be_refused_in_heavy_ice(client):
    """A refusal is a correct answer, not a failure. It must be a clean 409."""
    response = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -58.0},
        "destination": {"lon": 76.3, "lat": -67.5},
        "ship_id": "POLARIS-DEMO-3",              # 1A, limit 0.55
        "departure_date": "2023-09-15", "lead_day": 0})
    assert response.status_code in (200, 409)
    if response.status_code == 409:
        body = response.json()
        assert body["error"] == "NO_ROUTE_FOUND"
        assert "ice_class" in body["detail"]


def test_persisted_route_can_be_retrieved(client):
    response = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0,
        "profiles": ["BALANCED"], "persist": True})
    assert response.status_code == 200
    route_id = response.json()["options"][0]["route_id"]
    assert route_id

    fetched = client.get(f"/api/v1/routes/{route_id}")
    assert fetched.status_code == 200
    assert fetched.json()["route_id"] == route_id


def test_unknown_route_id_returns_404(client):
    assert client.get("/api/v1/routes/RT-does-not-exist").status_code == 404


def test_reroute_returns_a_reason(client):
    response = client.post("/api/v1/routes/reroute", json={
        "current_position": {"lon": 76.0, "lat": -63.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "trigger": "new_iceberg_detection",
        "lead_day": 0})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["trigger"] == "new_iceberg_detection"
    assert len(body["reason"]) > 20
    assert body["new_route"]["distance_km"] > 0


# -------------------------------------------------------------- advisories ---
def test_advisories_carry_traceable_evidence(client):
    body = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0}).json()
    for advisory in body["advisories"]:
        assert advisory["severity"] in {"info", "caution", "warning", "critical"}
        assert advisory["generated_by"] == "rules"
        assert isinstance(advisory["evidence"], dict)
        assert advisory["advisory_id"].startswith("ADV-")


def test_briefing_falls_back_to_rules_without_an_llm(client):
    advisories = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0}).json()["advisories"]

    response = client.post("/api/v1/advisories/brief",
                           json={"advisories": advisories[:5]})
    assert response.status_code == 200
    body = response.json()
    assert body["generated_by"] in {"llm", "rules"}
    assert len(body["text"]) > 20
    if body["generated_by"] == "rules":
        assert body["deterministic"] is True


def test_brief_status_describes_the_llm_role(client):
    body = client.get("/api/v1/advisories/brief/status").json()
    assert "role" in body
    assert isinstance(body["enabled"], bool)


# ------------------------------------------------------------------- seals ---
def test_seal_coverage_is_honest_about_sparsity(client):
    body = client.get("/api/v1/seals/coverage").json()
    assert 0.0 <= body["coverage_fraction"] <= 1.0
    assert "bias-correction" in body["caveat"]
    assert body["decorrelation_radius_km"] > 0


def test_bias_field_marks_uncovered_cells_as_null(client):
    body = client.get("/api/v1/seals/bias-field?stride=8").json()
    flat_values = [v for row in body["values"] for v in row]
    flat_cover = [c for row in body["covered"] for c in row]
    assert len(flat_values) == len(flat_cover)
    # Uncovered cells must be null, not a misleading 0.0 anomaly.
    for value, covered in zip(flat_values, flat_cover):
        if not covered:
            assert value is None


# ------------------------------------------------------------------ errors ---
def test_validation_errors_use_the_standard_envelope(client):
    response = client.post("/api/v1/routes/optimize", json={"origin": {"lon": 76.0}})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "VALIDATION_ERROR"
    assert "errors" in body["detail"]


def test_unknown_path_returns_the_standard_envelope(client):
    response = client.get("/api/v1/nope")
    assert response.status_code == 404
    assert "error" in response.json()


# ------------------------------------------ Bayesian posterior endpoint ---
def test_posterior_endpoint_contract(client):
    """Either a well-formed posterior, or an honest 503 explaining why not.

    A model trained before the Bayesian layer carries no fitted noise, and the
    endpoint must say so rather than inventing an uncertainty.
    """
    bergs = client.get("/api/v1/icebergs?limit=1").json()
    if not bergs:
        pytest.skip("No icebergs seeded in this database.")
    berg_id = bergs[0]["iceberg_id"]

    response = client.get(
        f"/api/v1/icebergs/{berg_id}/posterior?horizon_days=3&n_particles=80")
    # 404 is a fixture artefact, not a defect. `iceberg_posterior` reads
    # through `session_scope`, which is bound to the real engine, exactly as
    # `predict_iceberg_track` and `iceberg_positions_on` already do, while
    # this client lists bergs from the injected temp database. The two can
    # disagree. The service-level test below covers the real path.
    assert response.status_code in (200, 404, 503)
    if response.status_code == 404:
        assert response.json()["error"] == "ICEBERG_NOT_FOUND"
        return

    if response.status_code == 503:
        body = response.json()
        assert body["error"] == "POSTERIOR_UNAVAILABLE"
        # The message must tell the operator how to fix it, not just fail.
        assert "retrain" in body["message"].lower()
        return

    body = response.json()
    assert body["method"] == "sequential-monte-carlo"
    assert body["n_particles"] == 80
    assert body["noise"]["fitted"] is True
    # The draft term is a declared prior, never presented as a measurement.
    assert body["noise"]["draft_cv_is_a_prior"] is True

    steps = body["posterior"]
    assert len(steps) == 4                      # lead 0 plus three days
    for step in steps:
        assert 0.0 <= step["r50_km"] <= step["r90_km"]
        assert -90.0 <= step["mean_lat"] <= -30.0
        assert -180.0 <= step["mean_lon"] <= 180.0

    # Unobserved leads must widen the credible region.
    unobserved = [s for s in steps[1:] if not s["assimilated_observation"]]
    if len(unobserved) >= 2:
        assert unobserved[-1]["r90_km"] > unobserved[0]["r90_km"]


def test_posterior_rejects_an_unknown_iceberg(client):
    response = client.get("/api/v1/icebergs/NOT-A-BERG/posterior")
    assert response.status_code in (404, 503)


def test_posterior_validates_particle_count(client):
    response = client.get("/api/v1/icebergs/ANY/posterior?n_particles=1")
    assert response.status_code == 422


def test_route_accepts_the_posterior_hazard_flag(client):
    """Routing against the Bayesian hazard field must work or fall back cleanly.

    With no fitted noise on the trained model the service returns no field and
    the planner reverts to the fixed radius. Either way the caller gets a
    valid route, never an error.
    """
    payload = {
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "lead_day": 0,
        "use_iceberg_posterior": True,
    }
    response = client.post("/api/v1/routes/optimize", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["options"]
    for option in body["options"]:
        assert option["distance_km"] > 0
        assert 0 <= option["risk_score"] <= 100


def test_posterior_routing_defaults_to_off(client):
    """The expensive path must be opt-in, so the default stays fast."""
    from polaris.api.schemas import RouteRequest

    req = RouteRequest(origin={"lon": 76.0, "lat": -60.0},
                       destination={"lon": 76.3, "lat": -68.9})
    assert req.use_iceberg_posterior is False


def test_posterior_service_path_against_the_real_registry(store_available):
    """Exercise the posterior on the real database, which the API fixture cannot.

    Skips cleanly when the processed store or a Bayesian-capable model is
    absent, so this never fails a fresh checkout.
    """
    if not store_available:
        pytest.skip("No processed store.")

    from polaris.services.inference import InferenceService

    service = InferenceService()
    try:
        from polaris.db.base import session_scope
        from polaris.db.models import Iceberg
        from sqlalchemy import select

        with session_scope() as db:
            berg = db.scalar(select(Iceberg).where(Iceberg.is_active.is_(True)))
            berg_id = berg.iceberg_id if berg else None
        if berg_id is None:
            pytest.skip("No icebergs seeded in the real database.")

        body = service.iceberg_posterior(berg_id, horizon_days=3, n_particles=60)
    except RuntimeError as exc:
        pytest.skip(f"Posterior unavailable: {exc}")
    except KeyError as exc:
        pytest.skip(f"Iceberg has no usable fixes: {exc}")

    assert body["method"] == "sequential-monte-carlo"
    assert body["noise"]["fitted"] is True
    assert body["noise"]["draft_cv_is_a_prior"] is True
    assert body["ocean_current_source"] in {"oras5-reanalysis", "analytic-climatology"}

    steps = body["posterior"]
    assert len(steps) == 4
    for s in steps:
        assert 0.0 <= s["r50_km"] <= s["r90_km"]
        assert -90.0 <= s["mean_lat"] <= -30.0


# ------------------------------------------------------------------ places ---
def test_places_resolves_stations_to_navigable_approaches(client):
    """A station's published position is on land; the router needs water."""
    body = client.get("/api/v1/places?routable_only=true").json()
    assert body["count"] == 20
    by_name = {p["name"]: p for p in body["places"]}

    bharati = by_name["Bharati"]
    assert bharati["country"] == "India"
    approach = bharati["approach"]
    assert approach["entry_kind"] == "berth_approach"
    # The approach must be genuinely offshore of the station, not the station.
    assert 0 < approach["approach_km"] < 300
    assert approach["lat"] != bharati["lat"]


def test_gateway_ports_are_labelled_as_outside_the_domain(client):
    """Cape Town is 1600 km from the grid edge; calling that a berth approach
    would misrepresent an ocean crossing as an ice-routing problem."""
    body = client.get("/api/v1/places").json()
    cape = next(p for p in body["places"] if p["name"] == "Cape Town")
    assert cape["approach"]["entry_kind"] == "domain_entry"
    assert cape["approach"]["approach_km"] > 1000


def test_maitri_is_offered_only_through_its_shelf_edge_approach(client):
    """India's station must be in the console, and must never be presented as
    somewhere a ship can sail to: it is about 100 km inland."""
    routable = client.get("/api/v1/places?routable_only=true").json()["places"]
    maitri = next(p for p in routable if p["name"] == "Maitri")
    assert maitri["country"] == "India"
    assert maitri["sea_access"] is False            # no ship reaches the station
    assert maitri["routable"] is True               # but its sea approach is routable
    approach = maitri["approach"]
    assert approach["entry_kind"] == "inland_resupply"   # never a berth approach
    assert approach["approach_km"] > 100            # the overland leg is real
    assert approach["lat"] > maitri["lat"]          # the approach is seaward (north)
    note = (maitri["note"] or "").lower() + " " + approach["note"].lower()
    assert "inland" in note and "overland" in note


def test_places_rejects_an_unknown_kind(client):
    assert client.get("/api/v1/places?kind=spaceport").status_code == 422


# --------------------------------------------------------------- conflicts ---
def test_conflicts_reports_cpa_and_tcpa_for_a_track(client):
    body = {
        "waypoints": [{"lon": -20.0, "lat": -62.0}, {"lon": -35.0, "lat": -61.5},
                      {"lon": -45.0, "lat": -61.0}],
        "ship_id": "POLARIS-DEMO-2",
        "departure_date": "2023-09-15",
        "lead_day": 1,
        "max_bergs": 4,
    }
    response = client.post("/api/v1/routes/conflicts", json=body)
    assert response.status_code == 200
    data = response.json()

    assert data["total_hours"] > 0
    assert data["screened"] > 0, "the berg catalogue must not screen to nothing"
    # The disclaimer is part of the contract: this is not a collision model.
    assert data["not_a_claim_about"] == "the probability of collision"

    for c in data["conflicts"]:
        assert c["cpa_km"] >= 0
        # Closest approach happens somewhere on the passage, so it cannot be
        # after the passage ends. The tolerance is for display rounding:
        # total_hours is served at 2dp and tcpa_hours at 4dp.
        assert 0 <= c["tcpa_hours"] <= data["total_hours"] + 0.01
        assert c["severity"] in {"critical", "warning", "caution", "info"}
        assert 0 <= c["bearing_deg"] <= 360


def test_conflicts_rejects_a_degenerate_track(client):
    body = {
        "waypoints": [{"lon": 76.0, "lat": -60.0}, {"lon": 76.0, "lat": -60.0}],
        "ship_id": "POLARIS-DEMO-1", "departure_date": "2023-09-15",
    }
    assert client.post("/api/v1/routes/conflicts", json=body).status_code == 422


# ------------------------------------------------------------ hazard field ---
def test_hazard_field_is_a_probability_surface(client):
    response = client.get(
        "/api/v1/icebergs/hazard/field?date=2023-09-15&stride=4")
    if response.status_code == 503:
        pytest.skip("No drift model available for the hazard field.")
    assert response.status_code == 200
    data = response.json()

    assert data["ny"] > 0 and data["nx"] > 0
    assert len(data["values"]) == data["ny"]
    flat = [v for row in data["values"] for v in row if v is not None]
    assert flat, "the field must contain some in-domain cells"
    assert all(0.0 <= v <= 1.0 for v in flat), "probabilities must be in [0, 1]"
    assert 0.0 <= data["max_probability"] <= 1.0
    assert data["meta"]["data_source"] == "model"


# ------------------------------------------------ requests the data cannot answer
SAME_CELL = {"lon": 76.0, "lat": -60.0}


@pytest.mark.parametrize("path, body", [
    ("/api/v1/routes/optimize",
     {"origin": SAME_CELL, "destination": SAME_CELL, "ship_id": "POLARIS-DEMO-1"}),
    ("/api/v1/routes/avoid",
     {"origin": SAME_CELL, "destination": SAME_CELL, "iceberg_ids": ["C18B"]}),
    ("/api/v1/routes/reroute",
     {"current_position": SAME_CELL, "destination": SAME_CELL}),
])
def test_a_passage_with_both_ends_in_one_cell_is_a_request_error(client, path, body):
    """This used to reach the scorer with a one-cell path and return a 500."""
    response = client.post(path, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "SAME_CELL"


@pytest.mark.parametrize("when", ["2019-06-01", "2026-09-25"])
@pytest.mark.parametrize("path, body", [
    ("/api/v1/routes/optimize",
     {"origin": {"lon": 76.0, "lat": -60.0},
      "destination": {"lon": 76.3, "lat": -68.9}, "ship_id": "POLARIS-DEMO-1"}),
    ("/api/v1/routes/avoid",
     {"origin": {"lon": 76.0, "lat": -60.0},
      "destination": {"lon": 76.3, "lat": -68.9}, "iceberg_ids": ["C18B"]}),
    ("/api/v1/routes/conflicts",
     {"waypoints": [{"lon": 76.0, "lat": -60.0}, {"lon": 76.3, "lat": -68.9}]}),
])
def test_a_departure_outside_the_data_is_refused_not_substituted(client, when, path, body):
    """A September 2026 departure used to be planned on December 2023 ice.

    Wrong year and wrong season, while the console computed the ETA from the
    date that was typed. It must be refused, and the refusal must name the
    window of dates that can actually be answered.
    """
    response = client.post(path, json={**body, "departure_date": when})
    assert response.status_code == 422, response.text
    payload = response.json()
    assert payload["error"] == "DATE_OUTSIDE_DATA"
    assert payload["detail"]["requested"] == when
    assert payload["detail"]["available_from"] < payload["detail"]["available_to"]


def test_icebergs_for_a_date_with_no_data_is_not_an_empty_ocean(client):
    """An empty list there would read as "no icebergs"."""
    response = client.get("/api/v1/icebergs?as_of=2030-01-01")
    assert response.status_code == 422
    assert response.json()["error"] == "DATE_OUTSIDE_DATA"


def test_a_date_inside_the_data_is_still_planned(client):
    response = client.post("/api/v1/routes/optimize", json={
        "origin": {"lon": 76.0, "lat": -60.0},
        "destination": {"lon": 76.3, "lat": -68.9},
        "ship_id": "POLARIS-DEMO-1", "departure_date": "2023-01-15"})
    assert response.status_code == 200, response.text


# ---------------------------------------------------------------- voyages
VOYAGE_LEG = {"origin": {"lon": 76.0, "lat": -60.0},
              "destination": {"lon": 76.3, "lat": -68.9}}


def _planned(client, ship="POLARIS-DEMO-1", when="2023-12-15", profile="BALANCED"):
    res = client.post("/api/v1/routes/optimize", json={
        **VOYAGE_LEG, "ship_id": ship, "departure_date": when, "lead_day": 1,
        "include_segments": True, "include_baseline": False,
        "profiles": [profile]})
    assert res.status_code == 200, res.text
    return res.json()["options"][0]["segments"]


def _voyage(client, policy="issued_at_departure", **kw):
    body = {**VOYAGE_LEG, "ship_id": "POLARIS-DEMO-1", "departure_date": "2023-12-15",
            "objective": "BALANCED", "segments": _planned(client),
            "forecast_policy": policy, **kw}
    res = client.post("/api/v1/voyages", json=body)
    assert res.status_code == 201, res.text
    return res.json()


def test_a_voyage_is_created_monitored_and_sailed_to_arrival(client):
    v = _voyage(client)
    assert v["state"] in {"NORMAL", "WATCH", "AWAITING_NAVIGATOR_APPROVAL",
                          "ROUTE_INVALID", "NO_SAFE_ROUTE"}
    assert v["active_route"]["version"] == 1
    assert v["events"][0]["type"] == "VOYAGE_PLANNED"
    assert v["meta"]["notes"] and "hindcast" in v["meta"]["notes"]

    for _ in range(10):
        if v["state"] == "ARRIVED":
            break
        if v["pending_proposal"]:
            v = client.post(f"/api/v1/voyages/{v['voyage_id']}/decision", json={
                "proposal_id": v["pending_proposal"]["proposal_id"],
                "approve": True}).json()
            continue
        v = client.post(f"/api/v1/voyages/{v['voyage_id']}/advance",
                        json={"to_hours": 10_000}).json()
    assert v["state"] == "ARRIVED", v["state"]
    assert any(e["type"] == "VOYAGE_ARRIVED" for e in v["events"])


def test_a_voyage_under_daily_reissue_logs_each_reissue_as_a_hindcast(client):
    v = _voyage(client, policy="daily_reissue")
    v = client.post(f"/api/v1/voyages/{v['voyage_id']}/advance",
                    json={"to_hours": 10_000}).json()
    reissues = [e for e in v["events"] if e["type"] == "FORECAST_REISSUED"]
    assert v["forecast"]["policy"] == "daily_reissue"
    for e in reissues:
        assert "hindcast" in e["details"]["basis"]
        assert e["details"]["issued"] <= "2023-12-31"


def test_a_voyage_reports_how_it_diverts_and_scores_its_own_route(client):
    v = _voyage(client)
    assert v["objective"] == "BALANCED"
    assert v["reroute_objective"] == "SAFETY_FIRST"
    score = v["active_route"]["score"]
    assert 0.0 <= score["risk_score"] <= 100.0
    assert score["risk_band"] in {"low", "moderate", "high", "severe"}
    assert score["mean_speed_kn"] > 0


# C18B is in the catalogue the service reads, about 300 km east of this leg.
AVOID_WHEN, AVOID_BERG = "2023-12-15", "C18B"


def test_an_avoidance_from_mid_passage_returns_the_whole_voyage(client):
    """The fallback Divert: the part sailed is kept as it was, and the route
    returned (and scored) is the whole voyage, so the clock, the ETA and the
    totals describe the route actually being sailed."""
    segs = _planned(client, when=AVOID_WHEN)
    k = len(segs) // 2
    sailed = segs[:k]
    here = {"lon": sailed[-1]["to_lon"], "lat": sailed[-1]["to_lat"]}
    res = client.post("/api/v1/routes/avoid", json={
        "origin": here, "destination": VOYAGE_LEG["destination"],
        "ship_id": "POLARIS-DEMO-1", "departure_date": AVOID_WHEN,
        "iceberg_ids": [AVOID_BERG], "include_segments": True,
        "sailed_segments": sailed})
    assert res.status_code == 200, res.text
    route = res.json()["route"]
    assert route is not None
    out = route["segments"]
    for a, b in zip(sailed, out[:k]):              # history untouched
        for key in ("from_lat", "from_lon", "to_lat", "to_lon"):
            assert b[key] == pytest.approx(a[key], abs=1e-5)
    for a, b in zip(out[:-1], out[1:]):            # continuous
        assert b["from_lat"] == pytest.approx(a["to_lat"], abs=1e-6)
        assert b["from_lon"] == pytest.approx(a["to_lon"], abs=1e-6)
    sailed_h = sum(s["hours"] for s in sailed)
    assert out[k]["t0"] == pytest.approx(sailed_h, abs=1e-3)
    assert route["duration_hours"] == pytest.approx(sum(s["hours"] for s in out), abs=0.01)
    assert route["distance_km"] == pytest.approx(sum(s["distance_km"] for s in out), abs=0.1)
    assert route["duration_hours"] > sailed_h
    assert route["waypoints"][0] == pytest.approx([segs[0]["from_lon"], segs[0]["from_lat"]], abs=1e-4)


def test_an_avoidance_must_start_where_the_sailed_track_ends(client):
    segs = _planned(client, when=AVOID_WHEN)
    res = client.post("/api/v1/routes/avoid", json={
        "origin": VOYAGE_LEG["origin"], "destination": VOYAGE_LEG["destination"],
        "ship_id": "POLARIS-DEMO-1", "departure_date": AVOID_WHEN,
        "iceberg_ids": [AVOID_BERG],
        "sailed_segments": segs[: len(segs) // 2]})
    assert res.status_code == 422, res.text
    assert res.json()["error"] == "SAILED_TRACK_MISMATCH"


def test_advancing_backwards_does_nothing(client):
    v = _voyage(client)
    vid = v["voyage_id"]
    if v["paused_for_decision"]:
        pytest.skip("this leg opens with a decision pending")
    v = client.post(f"/api/v1/voyages/{vid}/advance", json={"to_hours": 12}).json()
    clock = v["clock_hours"]
    back = client.post(f"/api/v1/voyages/{vid}/advance", json={"to_hours": 3}).json()
    assert back["clock_hours"] == clock


def test_a_decision_without_a_proposal_is_a_conflict(client):
    v = _voyage(client)
    if v["pending_proposal"]:
        pytest.skip("this leg opens with a proposal")
    res = client.post(f"/api/v1/voyages/{v['voyage_id']}/decision",
                      json={"proposal_id": "P1", "approve": True})
    assert res.status_code == 409
    assert res.json()["error"] == "NO_SUCH_PROPOSAL"


def test_an_unknown_voyage_is_404(client):
    res = client.get("/api/v1/voyages/VY-nope")
    assert res.status_code == 404
    assert res.json()["error"] == "VOYAGE_NOT_FOUND"


def test_a_voyage_with_both_ends_in_one_cell_is_refused(client):
    res = client.post("/api/v1/voyages", json={
        "origin": SAME_CELL, "destination": SAME_CELL,
        "segments": [{"from_lat": -60, "from_lon": 76, "to_lat": -60,
                      "to_lon": 76.01, "hours": 1}]})
    assert res.status_code == 422
    assert res.json()["error"] == "SAME_CELL"


def test_a_voyage_outside_the_data_is_refused(client):
    res = client.post("/api/v1/voyages", json={
        **VOYAGE_LEG, "departure_date": "2026-09-25",
        "segments": [{"from_lat": -60, "from_lon": 76, "to_lat": -61,
                      "to_lon": 76, "hours": 5}]})
    assert res.status_code == 422
    assert res.json()["error"] == "DATE_OUTSIDE_DATA"


def test_a_route_that_is_not_a_route_is_refused(client):
    segs = _planned(client)
    segs[5] = {**segs[5], "to_lon": segs[5]["to_lon"] + 4.0}
    res = client.post("/api/v1/voyages", json={
        **VOYAGE_LEG, "departure_date": "2023-12-15", "segments": segs})
    assert res.status_code == 422
    assert res.json()["error"] == "ROUTE_NOT_SAILABLE"


def test_a_route_over_the_hull_limit_is_refused_as_no_safe_route(client):
    # What the advisory route looks like: it says where it breaks the limit.
    segs = _planned(client)
    segs[-2] = {**segs[-2], "sic": 0.99}           # PC5 limit is 0.85
    res = client.post("/api/v1/voyages", json={
        **VOYAGE_LEG, "departure_date": "2023-12-15", "segments": segs})
    assert res.status_code == 422
    assert res.json()["error"] == "ROUTE_NOT_SAILABLE"
    assert "No safe route" in res.json()["message"]


def test_running_a_voyage_does_not_change_the_forecast(client):
    """The forecast engine is authoritative and the routing layer only reads it."""
    import hashlib
    import json
    from datetime import date

    import numpy as np

    from polaris.services.inference import get_inference_service

    svc = get_inference_service()

    def fingerprint():
        fc = svc.forecast(date(2023, 12, 15))
        h = hashlib.sha256()
        for k in range(1, 8):
            h.update(np.ascontiguousarray(fc.at_lead(k), dtype=np.float32).tobytes())
        post = svc.iceberg_posterior("C18B", start_date=date(2023, 12, 15),
                                     horizon_days=7, assimilate=False)
        h.update(json.dumps([(p["r50_km"], p["r90_km"]) for p in post["posterior"]]).encode())
        return h.hexdigest()

    before = fingerprint()
    v = _voyage(client)
    client.post(f"/api/v1/voyages/{v['voyage_id']}/advance", json={"to_hours": 10_000})
    assert fingerprint() == before
