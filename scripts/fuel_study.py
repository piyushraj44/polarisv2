"""Fuel-saving study: how much fuel does POLARIS routing actually save?

THE COUNTERFACTUAL PROBLEM
--------------------------
"Fuel saved by POLARIS" is only meaningful against a stated alternative. This
script computes three routes between the same origin and destination, over the
same real observed sea-ice field, scored by the same vessel model, so the only
difference is what the planner knew:

  A. CLIMATOLOGY-PLANNED  <- the honest "before POLARIS" baseline
      The route is planned on the 2021-2022 day-of-year sea-ice CLIMATOLOGY
      (the training years; `MasterStore.climatology_for`),
      which is what a master had before skilful short-range ice forecasts: you
      know roughly where the edge usually sits on this date, and you plan
      around that. The route is then SAILED INTO, and scored against, the
      ACTUAL observed field. Where climatology and reality disagree the ship
      pays for it. This is the status quo POLARIS is meant to improve on.

  B. POLARIS
      Planned on the actual field (the operational stand-in for the model's
      forecast), taking the lowest-fuel option across the three weight
      profiles, with the way back to the open sea priced exactly as the
      router prices it. Scored on the same actual field.

  C. ICE-BLIND SHORTEST PATH  <- reported, but NOT the headline
      Uniform cost in every legally-enterable cell, so A* minimises distance
      alone. Retained as an upper bound only. On open-sea legs this baseline is
      a strawman - it will happily drive 6,000 km through nine-tenths ice when
      open water lies a few hundred km north, which no competent navigator
      would do - so savings measured against it are NOT quoted as POLARIS
      savings. It is here to bracket the range and to make the strawman
      visible rather than hide it.

Besetment is tracked separately: if the climatology-planned track crosses a
cell whose ACTUAL concentration exceeds the hull's rated limit, the ship could
not have proceeded independently there. Fuel for those legs is a floor (the
model clamps to the class limit: minimum speed, maximum power), because the
real outcome is escort, delay, or entrapment, none of which the fuel curve
represents. Those legs are flagged and excluded from the fuel headline.

VESSEL PROFILES
---------------
The demo fleet in `vessels.py` is explicitly fictional. The profiles here are
calibrated so that propulsion + hotel reproduces PUBLISHED consumption for a
real reference vessel of each class; provenance is in `ANCHORS` and is written
out alongside the results. Propulsion runs through the POLARIS model; the
auxiliary/hotel load is held separately because it scales with time at sea,
not with shaft power.

KNOWN CONSERVATISM
------------------
`MAX_POWER_FACTOR` in `vessels.py` is 1.85, so the model tops out near
31 t/day for a Nuyina-class hull, against published heavy-icebreaking figures
of 40-60 t/day. The model therefore understates the penalty for being in ice,
which makes every saving below an understatement rather than an inflation.

These are modelled figures from a parametric performance curve, not sea-trial
measurements. No vessel has sailed a POLARIS route.

Run:  python -m scripts.fuel_study
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

from polaris.data.preprocess import MasterStore
from polaris.db.models import IceClass
from polaris.grid import get_grid, haversine_km
from polaris.routing import astar
from polaris.routing.alternatives import plan_routes
from polaris.routing.escape import retreat_field
from polaris.routing.ice_cost import build_cost_grid
from polaris.routing.scoring import score_route
from polaris.routing.vessels import VesselProfile

OUT_DIR = Path("exports")


ANCHORS: dict[str, dict] = {
    "PC3": {
        "reference_vessel": "RSV Nuyina (Polar Class 3)",
        "particulars": "160.3 m LOA, 25,500 t displacement, 2 x 9,600 kW",
        "published": (
            "1,900,000 L / 1,671 t bunker capacity, 90-day endurance, range in "
            "excess of 30,000 nm at 12 kn economical open-water transit, which "
            "implies roughly 16-19 t/day on transit. General icebreaker "
            "consumption in Arctic operation is quoted at 40-60 t/day."
        ),
        "sources": [
            "https://www.antarctica.gov.au/nuyina/the-ship/",
            "https://documents.ats.aq/ATCM42/att/ATCM42_att096_e.pdf",
        ],
    },
    "PC5": {
        "reference_vessel": "S.A. Agulhas II (Polar Class 5)",
        "particulars": "134 m LOA, 12,000 kW diesel-electric",
        "published": "14-25 t/day at 14 kn cruising; 40 t/day at 18 kn maximum.",
        "sources": [
            "https://en.wikipedia.org/wiki/S._A._Agulhas_II",
            "https://www.ship-technology.com/projects/polarsupplyandresear/",
        ],
    },
    "1A": {
        "reference_vessel": "M/S Expedition (Finnish-Swedish ice class 1A)",
        "particulars": "105 m LOA, expedition cruise vessel",
        "published": (
            "6.28 t/day propulsion at 9.1 kn economical service speed plus "
            "2.02 t/day auxiliary (MGO) at sea; 0.19 t/h at 7 kn manoeuvring."
        ),
        "sources": ["https://expeditionsonline.com/vessels/ms-expedition"],
    },
}


@dataclass
class StudyVessel:
    key: str
    label: str
    profile: VesselProfile
    hotel_tpd: float
    home_port: str
    home_lonlat: tuple[float, float]
    gateway_lonlat: tuple[float, float]
    station: str
    port_days: float          # days alongside/at station per round trip

    @property
    def open_water_tpd(self) -> float:
        return self.profile.base_fuel_tph * 24.0 + self.hotel_tpd

    @property
    def heavy_ice_tpd(self) -> float:
        pf = float(self.profile.power_factor(self.profile.max_sic))
        return self.profile.base_fuel_tph * pf * 24.0 + self.hotel_tpd


def build_fleet() -> list[StudyVessel]:
    """Three classes calibrated to the published anchors.

    `base_fuel_tph` is PROPULSION ONLY at service speed, so that
    base_fuel_tph * 24 + hotel_tpd reproduces the published all-in daily
    figure for the reference vessel.
    """
    return [
        StudyVessel(
            key="PC3", label="PC3 heavy icebreaker",
            # 0.62*24 = 14.9 + 3.5 hotel = 18.4 t/day transit (Nuyina implies
            # 16-19). At the class limit: 0.62*1.85*24 + 3.5 = 31.0 t/day.
            profile=VesselProfile(
                ship_id="STUDY-PC3", name="PC3 heavy icebreaker",
                ice_class=IceClass.PC3, length_m=160.3, draft_m=9.3,
                service_speed_kn=12.0, base_fuel_tph=0.62),
            hotel_tpd=3.5,
            home_port="Hobart", home_lonlat=(147.33, -42.88),
            gateway_lonlat=(145.0, -60.0),
            station="Commonwealth Bay sector", port_days=10.0,
        ),
        StudyVessel(
            key="PC5", label="PC5 resupply vessel",
            # 0.68*24 = 16.3 + 3.0 hotel = 19.3 t/day at 14 kn, inside
            # Agulhas II's published 14-25 t/day cruising band.
            profile=VesselProfile(
                ship_id="STUDY-PC5", name="PC5 resupply vessel",
                ice_class=IceClass.PC5, length_m=134.0, draft_m=7.65,
                service_speed_kn=14.0, base_fuel_tph=0.68),
            hotel_tpd=3.0,
            home_port="Cape Town", home_lonlat=(18.42, -33.92),
            gateway_lonlat=(76.0, -60.0),
            station="Bharati (Prydz Bay)", port_days=14.0,
        ),
        StudyVessel(
            key="1A", label="1A expedition vessel",
            # Published exactly: 6.28 t/day propulsion at 9.1 kn = 0.2617 t/h,
            # plus 2.02 t/day auxiliary.
            profile=VesselProfile(
                ship_id="STUDY-1A", name="1A expedition vessel",
                ice_class=IceClass.IA, length_m=105.0, draft_m=4.9,
                service_speed_kn=9.1, base_fuel_tph=6.28 / 24.0),
            hotel_tpd=2.02,
            home_port="Ushuaia", home_lonlat=(-68.30, -54.80),
            gateway_lonlat=(-63.0, -60.0),
            station="west Peninsula (Gerlache/Anvers)", port_days=4.0,
        ),
    ]


# Station-approach legs: reaching the station REQUIRES crossing the pack, so
# the only question is where and how you cross. This is where an ice router
# can legitimately help. The long-haul open-sea leg is kept separate because
# its ice-blind baseline is not a realistic alternative.
APPROACH_VOYAGES = [
    {"name": "Gateway 60S to Bharati approach (Prydz Bay)",
     "origin": (76.0, -60.0), "destination": (76.3, -68.9), "kind": "approach"},
    {"name": "Gateway 58S to Maitri approach (Dronning Maud Land)",
     "origin": (11.0, -58.0), "destination": (11.6, -69.5), "kind": "approach"},
    {"name": "Commonwealth Bay approach (Shokalskiy area)",
     "origin": (145.0, -60.0), "destination": (144.4, -66.6), "kind": "approach"},
    {"name": "Drake Passage to west Peninsula (Gerlache/Anvers approach)",
     "origin": (-63.0, -60.0), "destination": (-68.0, -65.5), "kind": "approach"},
]

# The approach leg each home port actually serves. Used for the round-trip
# budget; the full matrix above still runs every class on every leg so the
# classes stay directly comparable.
HOME_LEG = {
    "PC3": "Commonwealth Bay approach (Shokalskiy area)",
    "PC5": "Gateway 60S to Bharati approach (Prydz Bay)",
    "1A": "Drake Passage to west Peninsula (Gerlache/Anvers approach)",
}
OPEN_SEA_VOYAGES = [
    {"name": "Weddell Sea to Prydz Bay long haul",
     "origin": (-20.0, -62.0), "destination": (80.0, -64.0), "kind": "open_sea"},
]

SEASON_DATES = [date(2023, m, 15) for m in range(1, 13)]

# The austral operating season for Antarctic station work and expedition
# cruising. Out-of-season months are still computed (they show what the hulls
# would face) but they are excluded from the round-trip headline, because no
# operator sails a resupply run in September.
IN_SEASON_MONTHS = {10, 11, 12, 1, 2, 3, 4}

# Ice severity bands, keyed on the mean concentration the CLIMATOLOGY-planned
# track actually encountered. Savings are meaningless without this split: in
# open water there is nothing to route around.
def severity(mean_sic: float) -> str:
    if mean_sic < 0.05:
        return "open water"
    if mean_sic < 0.30:
        return "marginal ice"
    if mean_sic < 0.60:
        return "moderate pack"
    return "heavy pack"


def _rc(lonlat: tuple[float, float]) -> tuple[int, int]:
    return tuple(int(x) for x in get_grid().lonlat_to_rowcol(*lonlat))


def ice_blind_cells(cost, start_rc, goal_rc):
    """Shortest legal path: uniform cost in every navigable cell."""
    flat = replace(cost, density=np.where(cost.blocked, np.inf, 1.0).astype(np.float32))
    return astar.find_path(flat, start_rc, goal_rc).cells


def blocked_crossings(cells, actual_cost) -> int:
    """How many cells of this track are impassable in the ACTUAL field."""
    return int(sum(1 for rc in cells if actual_cost.blocked[rc]))


def transit_fuel(v: StudyVessel) -> dict:
    """Open-ocean port-to-gateway transit. No ice, so no saving is available."""
    d_km = float(haversine_km(v.home_lonlat[0], v.home_lonlat[1],
                              v.gateway_lonlat[0], v.gateway_lonlat[1]))
    hours = d_km / v.profile.service_speed_kmh
    fuel = v.profile.base_fuel_tph * hours + v.hotel_tpd * hours / 24.0
    return {"distance_km": d_km, "hours": hours, "fuel_t": fuel}


def study() -> None:
    store = MasterStore()
    print(f"Store: {len(store)} days, {store.dates[0]} to {store.dates[-1]}, "
          f"SIC source = {store.sic_source.value.upper()}")

    fleet = build_fleet()
    print("\nProfiles calibrated to published figures (propulsion + hotel):")
    for v in fleet:
        print(f"  {v.key:4s} {v.label:22s} {v.profile.service_speed_kn:4.1f} kn  "
              f"open water {v.open_water_tpd:5.1f} t/day  "
              f"class limit {v.heavy_ice_tpd:5.1f} t/day  "
              f"(max SIC {v.profile.max_sic:.0%})  ref: "
              f"{ANCHORS[v.key]['reference_vessel']}")

    rows: list[dict] = []
    all_voyages = APPROACH_VOYAGES + OPEN_SEA_VOYAGES

    for voyage in all_voyages:
        print(f"\n--- {voyage['name']}  [{voyage['kind']}] ---")
        for when in SEASON_DATES:
            index = store.index_of(when)
            if index is None:
                continue
            actual = store.sic(index)
            clim = store.climatology_for(when)

            for v in fleet:
                rec = {
                    "ice_class": v.key, "vessel": v.label,
                    "voyage": voyage["name"], "leg_kind": voyage["kind"],
                    "date": when.isoformat(), "month": when.strftime("%b"),
                }
                try:
                    start_rc, goal_rc = _rc(voyage["origin"]), _rc(voyage["destination"])

                    # Scoring surface: the ACTUAL field. Every route is scored
                    # on this, whatever it was planned on.
                    act = build_cost_grid(actual, store.land_mask, store.valid_mask,
                                          v.profile, "BALANCED")

                    # (A) climatology-planned: plan on climatology, sail reality
                    cl = build_cost_grid(clim, store.land_mask, store.valid_mask,
                                         v.profile, "BALANCED")
                    clim_cells = astar.find_path(cl, start_rc, goal_rc).cells
                    beset = blocked_crossings(clim_cells, act)
                    a = score_route(clim_cells, act, v.profile, has_icebergs=False)

                    # (B) POLARIS: plan on the actual field, lowest-fuel option,
                    # with the way back to the open sea priced as the router
                    # prices it (polaris.routing.escape), on the same field.
                    retreat, _ = retreat_field(actual, store.land_mask,
                                               store.valid_mask, v.profile)
                    options = plan_routes(actual, store.land_mask, store.valid_mask,
                                          v.profile, voyage["origin"],
                                          voyage["destination"], escape_hours=retreat)
                    best = min(options, key=lambda o: o.score.fuel_tonnes)
                    b = best.score

                    # (C) ice-blind shortest legal path
                    blind_cells = ice_blind_cells(act, start_rc, goal_rc)
                    c = score_route(blind_cells, act, v.profile, has_icebergs=False)
                except Exception as exc:
                    rec.update({"routable": False, "failure": type(exc).__name__})
                    rows.append(rec)
                    print(f"  {v.key:4s} {when}  NOT ROUTABLE ({type(exc).__name__})")
                    continue

                def total(s):
                    return s.fuel_tonnes + v.hotel_tpd * s.duration_hours / 24.0

                a_t, b_t, c_t = total(a), total(b), total(c)
                rec.update({
                    "routable": True, "failure": None,
                    "polaris_profile": best.profile,
                    "beset_cells_on_clim_track": beset,
                    "clim_fuel_t": round(a_t, 2),
                    "polaris_fuel_t": round(b_t, 2),
                    "iceblind_fuel_t": round(c_t, 2),
                    "clim_distance_km": round(a.distance_km, 1),
                    "polaris_distance_km": round(b.distance_km, 1),
                    "iceblind_distance_km": round(c.distance_km, 1),
                    "clim_hours": round(a.duration_hours, 2),
                    "polaris_hours": round(b.duration_hours, 2),
                    "clim_mean_sic": round(a.mean_sic, 4),
                    "polaris_mean_sic": round(b.mean_sic, 4),
                    "iceblind_mean_sic": round(c.mean_sic, 4),
                    "clim_max_sic": round(a.max_sic, 4),
                    "polaris_max_sic": round(b.max_sic, 4),
                    "clim_heavy_ice_km": round(a.heavy_ice_km, 1),
                    "polaris_heavy_ice_km": round(b.heavy_ice_km, 1),
                    "clim_risk": round(a.risk_score, 1),
                    "polaris_risk": round(b.risk_score, 1),
                    "saved_vs_clim_t": round(a_t - b_t, 2),
                    "saved_vs_clim_pct": round(100.0 * (a_t - b_t) / a_t, 2)
                    if a_t > 0 else 0.0,
                    "saved_vs_iceblind_pct": round(100.0 * (c_t - b_t) / c_t, 2)
                    if c_t > 0 else 0.0,
                })
                rec["in_season"] = when.month in IN_SEASON_MONTHS
                rec["severity"] = severity(a.mean_sic)
                rows.append(rec)
                flag = f"  BESET x{beset}" if beset else ""
                print(f"  {v.key:4s} {when}  clim {a_t:7.1f} t | polaris {b_t:7.1f} t | "
                      f"blind {c_t:7.1f} t   saved vs clim {a_t - b_t:6.1f} t "
                      f"({100.0 * (a_t - b_t) / a_t:5.1f}%){flag}")

    OUT_DIR.mkdir(exist_ok=True)
    order = ["ice_class", "vessel", "voyage", "leg_kind", "date", "month",
             "in_season", "severity",
             "routable", "failure", "polaris_profile", "beset_cells_on_clim_track",
             "clim_fuel_t", "polaris_fuel_t", "iceblind_fuel_t",
             "clim_distance_km", "polaris_distance_km", "iceblind_distance_km",
             "clim_hours", "polaris_hours", "clim_mean_sic", "polaris_mean_sic",
             "iceblind_mean_sic", "clim_max_sic", "polaris_max_sic",
             "clim_heavy_ice_km", "polaris_heavy_ice_km", "clim_risk",
             "polaris_risk", "saved_vs_clim_t", "saved_vs_clim_pct",
             "saved_vs_iceblind_pct"]
    present = {k for r in rows for k in r}
    fields = [f for f in order if f in present] + sorted(present - set(order))
    with (OUT_DIR / "fuel_study_legs.csv").open("w", newline="",
                                                encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_DIR / 'fuel_study_legs.csv'} ({len(rows)} rows)")
    (OUT_DIR / "fuel_study_anchors.json").write_text(
        json.dumps(ANCHORS, indent=2), encoding="utf-8")

    # ------------------------------------------------- round-trip budgets ---
    print("\n" + "=" * 78)
    print("  ROUND-TRIP FUEL BUDGET  (station-approach legs only, clean legs)")
    print("=" * 78)
    budgets = []
    for v in fleet:
        t = transit_fuel(v)
        port = v.hotel_tpd * v.port_days
        fixed = 2 * t["fuel_t"] + port      # identical under both planners

        home = [r for r in rows
                if r["ice_class"] == v.key and r.get("routable")
                and r["voyage"] == HOME_LEG[v.key]
                and not r["beset_cells_on_clim_track"]]
        in_season = [r for r in home if r["in_season"]]
        if not in_season:
            print(f"  {v.key}: no clean in-season legs on {HOME_LEG[v.key]}")
            continue

        # Two operating cases, because one average hides the whole story:
        #   typical  - the median in-season month
        #   worst    - the hardest in-season month this hull can still sail
        def case(sel):
            clim = float(np.median([r["clim_fuel_t"] for r in sel]))
            pol = float(np.median([r["polaris_fuel_t"] for r in sel]))
            return clim, pol

        typ_clim, typ_pol = case(in_season)
        hardest = max(in_season, key=lambda r: r["clim_mean_sic"])
        wor_clim, wor_pol = hardest["clim_fuel_t"], hardest["polaris_fuel_t"]

        # All in-season ice-leg savings on this hull's own leg, for the range.
        leg_pcts = [r["saved_vs_clim_pct"] for r in in_season]

        row = {
            "ice_class": v.key, "vessel": v.label,
            "reference_vessel": ANCHORS[v.key]["reference_vessel"],
            "home_port": v.home_port, "station": v.station,
            "home_leg": HOME_LEG[v.key],
            "n_in_season_legs": len(in_season),
            "open_water_tpd": round(v.open_water_tpd, 2),
            "class_limit_tpd": round(v.heavy_ice_tpd, 2),
            "ocean_transit_km_one_way": round(t["distance_km"], 0),
            "ocean_transit_fuel_t_one_way": round(t["fuel_t"], 1),
            "station_hotel_t": round(port, 1),
            # typical in-season round trip
            "typical_ice_leg_clim_t": round(typ_clim, 1),
            "typical_ice_leg_polaris_t": round(typ_pol, 1),
            "typical_roundtrip_clim_t": round(fixed + 2 * typ_clim, 1),
            "typical_roundtrip_polaris_t": round(fixed + 2 * typ_pol, 1),
            "typical_roundtrip_saved_t": round(2 * (typ_clim - typ_pol), 1),
            "typical_roundtrip_saved_pct": round(
                100.0 * 2 * (typ_clim - typ_pol) / (fixed + 2 * typ_clim), 2),
            # hardest in-season month
            "worst_month": hardest["month"],
            "worst_clim_mean_sic": hardest["clim_mean_sic"],
            "worst_ice_leg_clim_t": round(wor_clim, 1),
            "worst_ice_leg_polaris_t": round(wor_pol, 1),
            "worst_roundtrip_clim_t": round(fixed + 2 * wor_clim, 1),
            "worst_roundtrip_polaris_t": round(fixed + 2 * wor_pol, 1),
            "worst_roundtrip_saved_t": round(2 * (wor_clim - wor_pol), 1),
            "worst_roundtrip_saved_pct": round(
                100.0 * 2 * (wor_clim - wor_pol) / (fixed + 2 * wor_clim), 2),
            # ice-leg saving range across the season
            "ice_leg_saved_pct_min": round(float(np.min(leg_pcts)), 2),
            "ice_leg_saved_pct_median": round(float(np.median(leg_pcts)), 2),
            "ice_leg_saved_pct_max": round(float(np.max(leg_pcts)), 2),
        }
        budgets.append(row)

        print(f"\n  {v.key:4s} {v.home_port} -> {v.station}   "
              f"n={len(in_season)} in-season legs")
        print(f"       fixed (2 x ocean transit {t['fuel_t']:.1f} t + "
              f"{v.port_days:.0f} d station {port:.1f} t) = {fixed:.1f} t, "
              f"no saving available")
        print(f"       TYPICAL month   round trip "
              f"{fixed + 2 * typ_clim:7.1f} t -> {fixed + 2 * typ_pol:7.1f} t   "
              f"saved {2 * (typ_clim - typ_pol):5.1f} t "
              f"({100.0 * 2 * (typ_clim - typ_pol) / (fixed + 2 * typ_clim):4.1f}%)")
        print(f"       HARDEST ({hardest['month']}, mean SIC "
              f"{hardest['clim_mean_sic']:.2f}) round trip "
              f"{fixed + 2 * wor_clim:7.1f} t -> {fixed + 2 * wor_pol:7.1f} t   "
              f"saved {2 * (wor_clim - wor_pol):5.1f} t "
              f"({100.0 * 2 * (wor_clim - wor_pol) / (fixed + 2 * wor_clim):4.1f}%)")
        print(f"       ice-leg saving across the season: "
              f"{np.min(leg_pcts):.1f}% / {np.median(leg_pcts):.1f}% / "
              f"{np.max(leg_pcts):.1f}%  (min/median/max)")

    with (OUT_DIR / "fuel_study_roundtrip.csv").open("w", newline="",
                                                     encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(budgets[0]))
        w.writeheader()
        w.writerows(budgets)
    print(f"\nWrote {OUT_DIR / 'fuel_study_roundtrip.csv'}")

    # ------------------------------------------- saving by ice severity ----
    print("\n" + "=" * 78)
    print("  ICE-LEG SAVING BY SEVERITY  (all approach legs, all classes)")
    print("=" * 78)
    sev_rows = []
    bands = ["open water", "marginal ice", "moderate pack", "heavy pack"]
    for band in bands:
        sel = [r for r in rows if r.get("routable")
               and r["leg_kind"] == "approach" and r["severity"] == band
               and not r["beset_cells_on_clim_track"]]
        if not sel:
            continue
        pcts = [r["saved_vs_clim_pct"] for r in sel]
        sev_rows.append({
            "severity": band, "n_legs": len(sel),
            "mean_clim_sic": round(float(np.mean([r["clim_mean_sic"] for r in sel])), 3),
            "saved_pct_median": round(float(np.median(pcts)), 2),
            "saved_pct_mean": round(float(np.mean(pcts)), 2),
            "saved_pct_max": round(float(np.max(pcts)), 2),
            "saved_t_median": round(float(np.median(
                [r["saved_vs_clim_t"] for r in sel])), 2),
        })
        print(f"  {band:15s} n={len(sel):3d}  mean SIC "
              f"{np.mean([r['clim_mean_sic'] for r in sel]):.3f}  "
              f"saved median {np.median(pcts):5.2f}%  mean {np.mean(pcts):5.2f}%  "
              f"max {np.max(pcts):5.2f}%")
    with (OUT_DIR / "fuel_study_by_severity.csv").open("w", newline="",
                                                       encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sev_rows[0]))
        w.writeheader()
        w.writerows(sev_rows)
    print(f"Wrote {OUT_DIR / 'fuel_study_by_severity.csv'}")

    # ------------------------------------------------ refusals by class ----
    print("\nLegs the hull could not make at all (a capability limit, not a "
          "fuel result):")
    for v in fleet:
        ref = [r for r in rows if r["ice_class"] == v.key and not r.get("routable")]
        tot = [r for r in rows if r["ice_class"] == v.key]
        print(f"  {v.key:4s} {len(ref):2d} of {len(tot):2d} cases refused "
              f"(max SIC the class may enter: {v.profile.max_sic:.0%})")

    # ------------------------------------------------------- besetment ------
    beset = [r for r in rows if r.get("beset_cells_on_clim_track")]
    print(f"\nClimatology-planned tracks that cross ice the hull cannot legally "
          f"enter: {len(beset)} of "
          f"{len([r for r in rows if r.get('routable')])} routable cases")
    for r in beset:
        print(f"  {r['ice_class']:4s} {r['date']} {r['voyage'][:38]:40s} "
              f"{r['beset_cells_on_clim_track']:3d} cells above the class limit")


if __name__ == "__main__":
    study()
