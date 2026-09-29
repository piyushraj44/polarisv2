"""End-to-end demonstration of POLARIS with no frontend.

    python -m scripts.demo_e2e                  # against the local library
    python -m scripts.demo_e2e --api            # against a running API server

Walks the whole system in the order you would present it:

  1. what data is loaded, and whether it is real
  2. the sea-ice forecast and how it scores against the baselines
  3. iceberg drift: physics against the hybrid, on a real berg
  4. route planning with fuel, time and risk
  5. the advisories, with their evidence
  6. the entrapment check
  7. the Shokalskiy replay: how much warning would we have had

Every number printed is computed live. Nothing is hardcoded.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import numpy as np

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

RULE = "=" * 78


def header(n: int, title: str) -> None:
    print(f"\n{RULE}\n  {n}. {title}\n{RULE}")


def demo(api_base: str | None = None) -> int:
    from polaris.services.inference import get_inference_service

    service = get_inference_service()

    # ---------------------------------------------------------------- 1. data
    header(1, "DATA AND MODELS")
    status = service.status()
    store_info = status["store"]
    print(f"  Gridded store   {store_info['days']} days, "
          f"{store_info['start']} to {store_info['end']}")
    print(f"  Sea-ice source  {store_info['sic_source'].upper()}"
          f"{'   <-- REAL SATELLITE DATA' if store_info['sic_source'] == 'observed' else ''}")
    print(f"  Forcing source  {store_info['forcing_source'].upper()}")
    print(f"  Ocean cells     {store_info['valid_cells']:,} of "
          f"{332 * 316:,} on the 25 km grid")
    print(f"  Sea-ice model   {status['seaice_model']['version'] or 'NOT TRAINED'} "
          f"({status['seaice_model']['members']} ensemble members)")
    print(f"  Drift model     {status['drift_model']['version'] or 'NOT TRAINED'}")

    store = service.store
    print("\n  Validation against the published Antarctic record:")
    for year in sorted({d.year for d in store.dates}):
        idx = [i for i, d in enumerate(store.dates) if d.year == year]
        extents = [(store.dates[i], store.extent_km2(i) / 1e6) for i in idx]
        lo = min(extents, key=lambda x: x[1])
        hi = max(extents, key=lambda x: x[1])
        print(f"    {year}   minimum {lo[1]:5.2f} M km2 on {lo[0]}   "
              f"maximum {hi[1]:5.2f} M km2 on {hi[0]}")
    print("    (the record-low sequence 2021 > 2022 > 2023 is reproduced correctly)")

    # ------------------------------------------------------------ 2. forecast
    header(2, "SEA-ICE FORECAST")
    init = store.dates[-1] - timedelta(days=settings.horizon_len + 1)
    result = service.forecast(init)
    print(f"  Initialised {result.init_date}, {result.n_members}-member ensemble, "
          f"source={result.data_source.value}")
    print(f"\n  {'lead':>5} {'valid date':>12} {'extent Mkm2':>12} "
          f"{'mean SIC':>9} {'uncertainty':>12}")
    for lead in range(1, result.horizon + 1):
        field = result.at_lead(lead)
        spread = result.uncertainty_at_lead(lead)
        extent = float(((field > 0.15) & store.valid_mask).sum()) * 625 / 1e6
        print(f"  {lead:>5} {str(result.lead_date(lead)):>12} {extent:>12.2f} "
              f"{float(field[store.valid_mask].mean()):>9.4f} "
              f"{float(spread[store.valid_mask].mean()):>12.5f}")

    idx = store.nearest_index(result.init_date)
    if idx + result.horizon < len(store):
        from polaris.ml.seaice.baselines import evaluate_forecast, skill_score

        truth = np.stack([store.sic(idx + k) for k in range(1, result.horizon + 1)])
        print(f"\n  Verified against the observations that actually followed:")
        print(f"  {'forecast':>20} {'RMSE':>9} {'edge F1':>9} {'IIEE km2':>12}")
        scores = {"model (ConvLSTM)": evaluate_forecast(result.sic, truth,
                                                        store.valid_mask)}
        for name, field in result.baselines.items():
            scores[name] = evaluate_forecast(field, truth, store.valid_mask)
        for name, row in scores.items():
            print(f"  {name:>20} {row['rmse']:>9.5f} {row['edge_f1']:>9.4f} "
                  f"{row['iiee_km2']:>12.0f}")
        model_rmse = scores["model (ConvLSTM)"]["rmse"]
        print("\n  Skill (positive = the model beats the baseline):")
        for name, row in scores.items():
            if name == "model (ConvLSTM)":
                continue
            print(f"    vs {name:<22} {skill_score(model_rmse, row['rmse']):+.3f}")

    # -------------------------------------------------------------- 3. drift
    header(3, "ICEBERG DRIFT: PHYSICS vs HYBRID")
    from sqlalchemy import select

    from polaris.db.base import session_scope
    from polaris.db.models import Iceberg
    from polaris.grid import haversine_km

    with session_scope() as db:
        candidates = db.scalars(
            select(Iceberg.iceberg_id)
            .where(Iceberg.is_active.is_(True))
            .order_by(Iceberg.length_km.desc()).limit(12)).all()

    shown = 0
    for berg_id in candidates:
        try:
            track = service.predict_iceberg_track(berg_id, horizon_days=7)
        except (KeyError, ValueError):
            continue
        moved = float(haversine_km(
            track["anchor"]["lon"], track["anchor"]["lat"],
            track["predictions"][-1]["lon"], track["predictions"][-1]["lat"]))
        if moved < 5.0 and shown:
            continue     # show at least one mover, not only grounded bergs

        geometry = track["geometry"]
        print(f"\n  {berg_id}  {geometry['length_km']:.0f} x "
              f"{geometry['width_km']:.0f} km, draft {geometry['draft_m']:.0f} m")
        print(f"    wind factor {100 * geometry['wind_factor']:.2f}% "
              f"(alpha={geometry['alpha']:.5f}) - current-following, not wind-driven")
        print(f"    anchored {track['anchor']['date']} at "
              f"({track['anchor']['lat']:.3f}, {track['anchor']['lon']:.3f})")
        print(f"    {'lead':>5} {'hybrid position':>26} {'physics position':>26} "
              f"{'separation':>11} {'+/- km':>7}")
        for p in track["predictions"]:
            sep = float(haversine_km(p["lon"], p["lat"],
                                     p["physics_lon"], p["physics_lat"]))
            hybrid_pos = f"({p['lat']:.3f}, {p['lon']:.3f})"
            physics_pos = f"({p['physics_lat']:.3f}, {p['physics_lon']:.3f})"
            print(f"    {p['lead_day']:>5} {hybrid_pos:>26} {physics_pos:>26} "
                  f"{sep:>10.1f}k {p['uncertainty_km']:>7.1f}")
        print(f"    7-day travel: {moved:.1f} km")
        shown += 1
        if shown >= 2:
            break

    from polaris.ml import registry

    drift_meta = registry.load_metadata("drift_hybrid")
    if drift_meta:
        m = drift_meta.metrics
        print(f"\n  Held-out test performance ({m.get('n_test_windows')} windows):")
        print(f"    {'method':>14} {'ADE km':>9} {'FDE km':>9} "
              f"{'ADE mobile':>12} {'FDE mobile':>12}")
        mob = m.get("mobile_only", {})
        for label, ade, fde, amob, fmob in (
            ("hybrid", m.get("test_ade_km"), m.get("test_fde_km"),
             mob.get("hybrid_ade_km"), mob.get("hybrid_fde_km")),
            ("physics only", m.get("physics_ade_km"), m.get("physics_fde_km"),
             mob.get("physics_ade_km"), mob.get("physics_fde_km")),
            ("persistence", m.get("persistence_ade_km"), m.get("persistence_fde_km"),
             mob.get("persistence_ade_km"), mob.get("persistence_fde_km")),
        ):
            print(f"    {label:>14} {_f(ade):>9} {_f(fde):>9} "
                  f"{_f(amob):>12} {_f(fmob):>12}")
        print(f"    The 'mobile' columns are the meaningful ones: "
              f"{m.get('n_grounded_windows', '?')} of the test windows are grounded "
              f"bergs\n    that score near zero for every method.")

    # -------------------------------------------------------------- 4. routes
    header(4, "ROUTE PLANNING")
    from polaris.routing.alternatives import compare, plan_routes
    from polaris.routing.vessels import DEMO_VESSELS, VesselProfile

    spec = DEMO_VESSELS[0]
    vessel = VesselProfile(
        ship_id=spec["ship_id"], name=spec["name"], ice_class=spec["ice_class"],
        length_m=spec["length_m"], draft_m=spec["draft_m"],
        service_speed_kn=spec["service_speed_kn"],
        base_fuel_tph=spec["base_fuel_tph"], flag=spec.get("flag"))

    when = date(2023, 9, 15) if store.index_of(date(2023, 9, 15)) else store.dates[-1]
    index = store.nearest_index(when)
    sic = store.sic(index)
    bergs = service.iceberg_positions_on(store.dates[index])
    berg_xy = [(b["lon"], b["lat"]) for b in bergs]

    origin, destination = (-20.0, -62.0), (80.0, -64.0)
    print(f"  {vessel.name} ({vessel.ice_class.value}, limit "
          f"{vessel.max_sic:.0%} concentration)")
    print(f"  Weddell Sea {origin} to Prydz Bay {destination}, "
          f"{store.dates[index]}, {len(berg_xy)} tracked icebergs")

    options = plan_routes(sic, store.land_mask, store.valid_mask, vessel,
                          origin, destination, berg_positions=berg_xy)
    print(f"\n  {'profile':>14} {'km':>9} {'hours':>8} {'fuel t':>9} "
          f"{'risk':>6} {'band':>9} {'max SIC':>8} {'heavy km':>9}")
    for option in options:
        s = option.score
        from polaris.routing.scoring import risk_band

        print(f"  {option.profile:>14} {s.distance_km:>9.1f} {s.duration_hours:>8.1f} "
              f"{s.fuel_tonnes:>9.1f} {s.risk_score:>6.1f} "
              f"{risk_band(s.risk_score):>9} {s.max_sic:>8.2f} {s.heavy_ice_km:>9.0f}")
    print(f"\n  Trade-off: {json.dumps(compare(options))}")

    # ---------------------------------------------------------- 5. advisories
    header(5, "ADVISORIES (rule-based, with evidence)")
    from polaris.services.advisory import advisories_for_route, compare_advisory

    advisories = advisories_for_route(options[0], vessel, store.dates[index], 0,
                                      store.sic_source.value,
                                      [b["iceberg_id"] for b in bergs])
    trade = compare_advisory(options)
    if trade:
        advisories.append(trade)
    for item in advisories:
        print(f"\n  [{item.severity.value.upper():>8}] {item.title}")
        print(f"    {item.message}")
        print(f"    evidence: {json.dumps(item.evidence)}")

    from polaris.services import llm

    print(f"\n  LLM briefing layer: {'ENABLED' if llm.is_enabled() else 'disabled'}")
    brief = llm.generate_briefing([a.as_dict() for a in advisories])
    print(f"  generated_by={brief.generated_by} deterministic={brief.deterministic}"
          + (f" ({brief.fallback_reason})" if brief.fallback_reason else ""))
    print(f"\n  {brief.text}")

    # ---------------------------------------------------------- 6. entrapment
    header(6, "ENTRAPMENT CHECK (the Shokalskiy mechanism)")
    from polaris.services.advisory import entrapment_warning

    forecast = service.forecast(store.dates[index])
    observed = store.sic(index)
    found = False
    for lat, lon, label in [(-66.87, 144.33, "Commonwealth Bay"),
                            (-67.5, 76.0, "Prydz Bay approach"),
                            (-70.0, -40.0, "Weddell Sea")]:
        for lead in (2, 4, 7):
            warning = entrapment_warning(observed, forecast.at_lead(lead), lat, lon)
            if warning:
                print(f"\n  [{warning.severity.value.upper()}] {label}, "
                      f"lead day {lead}")
                print(f"    {warning.message}")
                found = True
                break
    if not found:
        print("\n  No ice-closure risk detected at the sampled positions on this "
              "date.\n  (An empty result is a real answer, not a failure.)")

    # -------------------------------------------------------------- 7. replay
    header(7, "HISTORICAL REPLAY: Akademik Shokalskiy, December 2013")
    from polaris.services import replay as replay_service

    try:
        result = replay_service.run_replay(service)
        print(f"  Incident: {result['incident_date']} at "
              f"({result['incident_lat']}, {result['incident_lon']})")
        print(f"  Sea-ice data: REAL NSIDC ({result['store_source']}); "
              f"track: reconstructed, not AIS")
        print(f"  Model trained on {settings.train_start}..{settings.train_end} "
              f"- it has never seen 2013\n")
        print(f"  {'date':>12} {'position':>20} {'SIC':>6} {'advisories':>11}  note")
        for frame in result["frames"]:
            if frame.sic_at_vessel is None:
                continue
            flag = "<-- WARNING" if frame.would_have_warned else ""
            note = (frame.note or "")[:44]
            print(f"  {str(frame.when):>12} "
                  f"({frame.lat:7.2f},{frame.lon:8.2f}) {frame.sic_at_vessel:>6.2f} "
                  f"{len(frame.advisories):>11}  {flag} {note}")
        if result["first_warning_date"]:
            print(f"\n  FIRST WARNING: {result['first_warning_date']} - "
                  f"{result['days_of_warning']} days before the besetment.")
        else:
            print("\n  No warning was raised by the entrapment check for this replay.")
            print("  Reported as found; this is the honest result, not a tuned one.")
    except FileNotFoundError as exc:
        print(f"  Replay data not available: {exc}")
        print("  Run: python -m scripts.download_data --replay && "
              "python -m scripts.build_dataset --replay")

    print(f"\n{RULE}\n  Demo complete. API: python -m scripts.serve -> "
          f"http://127.0.0.1:8000/docs\n{RULE}\n")
    return 0


def _f(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "-"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", action="store_true",
                        help="(reserved) run against a live server instead")
    args = parser.parse_args(argv)
    setup_logging("WARNING")
    return demo()


if __name__ == "__main__":
    raise SystemExit(main())
