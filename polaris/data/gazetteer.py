"""Places a voyage can start from or end at.

Two problems this solves.

FIRST, the obvious one: a console that only offers four hard-coded voyages is
a demo, not a planner. An operator plans between real places, so this is a
gazetteer of Southern Ocean gateway ports and Antarctic stations. It is
curated to twenty: the six gateway ports that matter and one or two stations
per sector (Indian operations, Dronning Maud Land, Prydz Bay and East
Antarctica, the Ross Sea and the Peninsula), chosen for operational
importance, coverage and whether a ship can actually get there in the data:
stations no hull in the fleet can reach on any demonstration date teach a
judge nothing and were left out.

SECOND, and less obvious: **you cannot sail to a research station.** Stations
sit on rock, ice shelf or a few kilometres inland, and the router blocks land
plus a one-cell coastal buffer. Routing to a station's published coordinate
therefore fails every time. Each sea-accessible place is resolved to the
nearest navigable cell on the master grid, and that approach point is what
the router is actually given. The distance from the station to its approach
is reported, because a 40 km approach means something operationally: it is
the over-ice leg the ship cannot sail.

Stations that are genuinely inland are marked `sea_access=False`: no ship
can sail to them, and the console never says one can. Maitri, India's
station in the Schirmacher Oasis, is the one kept, because it matters: it is
reached through its established sea approach, the ice-shelf edge where ships
discharge, with the overland leg reported as such (`entry_kind` is
`inland_resupply`, never a berth approach).

Coordinates are published positions rounded to two decimals, which is well
inside one 25 km grid cell and therefore exact enough for planning at this
resolution. They are not a navigational source.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache

import numpy as np

from polaris.grid import get_grid, haversine_km
from polaris.logging_conf import get_logger

log = get_logger(__name__)

# Beyond this, the nearest navigable cell is not a berth approach at all: it
# is where the vessel ENTERS the analysis domain, after an open-ocean passage
# this project does not route. Cape Town to the grid edge is roughly 2,000 km
# of blue water with no ice in it, and pretending that leg is an ice-routing
# problem would be dishonest.
LOCAL_APPROACH_KM = 300.0


@dataclass(frozen=True)
class Place:
    place_id: str
    name: str
    country: str
    lat: float
    lon: float
    kind: str            # "port" | "station"
    sea_access: bool = True
    note: str | None = None
    # Inland stations only: resupplied through the nearest navigable water,
    # with the rest of the way over the ice shelf.
    inland_resupply: bool = False


# --------------------------------------------------------------------- ports
# The traditional Antarctic gateways, plus the two Indian Ocean staging points
# that matter for an NCPOR voyage.
PORTS: list[Place] = [
    Place("PORT-CPT", "Cape Town", "South Africa", -33.92, 18.42, "port",
          note="Primary staging port for Indian, South African and German "
               "Antarctic voyages to Dronning Maud Land and Prydz Bay."),
    Place("PORT-HBA", "Hobart", "Australia", -42.88, 147.33, "port",
          note="Australian Antarctic Division home port; serves Casey, Davis "
               "and Mawson."),
    Place("PORT-LYT", "Lyttelton", "New Zealand", -43.60, 172.72, "port",
          note="Christchurch gateway; serves the Ross Sea sector."),
    Place("PORT-USH", "Ushuaia", "Argentina", -54.80, -68.30, "port",
          note="Busiest Antarctic gateway; almost all Peninsula expedition "
               "traffic departs here."),
    Place("PORT-PUQ", "Punta Arenas", "Chile", -53.16, -70.91, "port",
          note="Chilean gateway to the Peninsula and Bellingshausen Sea."),
    Place("PORT-PLU", "Port Louis", "Mauritius", -20.16, 57.50, "port",
          note="Indian Ocean staging point used on some Indian Antarctic "
               "expedition legs."),
]

# ------------------------------------------------------------------ stations
# One or two per sector, chosen for operational weight and coverage.
STATIONS: list[Place] = [
    # Indian Antarctic operations
    Place("STN-MAI", "Maitri", "India", -70.77, 11.73, "station",
          sea_access=False, inland_resupply=True,
          note="India's station in the Schirmacher Oasis, roughly 100 km "
               "inland. Ships cannot reach it: they discharge at the "
               "ice-shelf edge (India Bay) and cargo continues overland."),
    Place("STN-BHA", "Bharati", "India", -69.40, 76.19, "station",
          note="Indian station, Larsemann Hills, Prydz Bay. Sea resupply."),
    # Dronning Maud Land
    Place("STN-NEU", "Neumayer III", "Germany", -70.67, -8.27, "station",
          note="On the Ekstrom Ice Shelf; discharge is at the shelf edge."),
    # Prydz Bay and East Antarctica
    Place("STN-ZHO", "Zhongshan", "China", -69.37, 76.38, "station",
          note="Larsemann Hills, beside Bharati."),
    Place("STN-DAV", "Davis", "Australia", -68.58, 77.97, "station"),
    Place("STN-MAW", "Mawson", "Australia", -67.60, 62.87, "station"),
    Place("STN-MIR", "Mirny", "Russia", -66.55, 93.01, "station"),
    Place("STN-CAS", "Casey", "Australia", -66.28, 110.53, "station"),
    Place("STN-DDU", "Dumont d'Urville", "France", -66.66, 140.00, "station"),
    # Ross Sea
    Place("STN-MCM", "McMurdo", "United States", -77.85, 166.67, "station",
          note="Ross Island. The largest Antarctic station; sea access "
               "depends on the annual fast-ice breakout."),
    Place("STN-JBG", "Jang Bogo", "Republic of Korea", -74.62, 164.20, "station",
          note="Terra Nova Bay, Victoria Land."),
    # Antarctic Peninsula
    Place("STN-ROT", "Rothera", "United Kingdom", -67.57, -68.13, "station"),
    Place("STN-ESP", "Esperanza", "Argentina", -63.40, -56.98, "station",
          note="Hope Bay, at the northern tip of the Peninsula."),
    Place("STN-GRW", "Great Wall", "China", -62.22, -58.96, "station",
          note="King George Island, the densest cluster of stations on the "
               "Peninsula and its air and sea logistics hub."),
]

ALL_PLACES: list[Place] = PORTS + STATIONS


def _navigable_mask() -> np.ndarray:
    """Cells a hull may occupy: in the domain, not land, not the land buffer.

    This deliberately mirrors the router's own hard blocks rather than
    approximating them. An approach point the router would refuse is worse
    than no approach point at all.
    """
    from polaris.data.preprocess import MasterStore
    from polaris.routing.ice_cost import LAND_BUFFER_CELLS, dilate

    store = MasterStore()
    blocked = dilate(store.land_mask, LAND_BUFFER_CELLS) | ~store.valid_mask
    # The grid's corner cells reach a little north of 40 S, and every
    # route request is validated as "Southern Ocean only" (latitude -40 or
    # further south). An approach there was accepted by the grid and then
    # refused by the request schema - Port Louis's approach sat at 39.4 S,
    # so every leg from it came back 422. Exclude those cells here, where
    # the approach is chosen.
    from polaris.grid import get_grid
    lat, _ = get_grid().lat_lon
    blocked |= lat > -40.0
    return ~blocked


@lru_cache(maxsize=1)
def _approach_index() -> dict[str, dict]:
    """Resolve every sea-accessible place to its nearest navigable cell.

    Computed once and cached: the land mask does not change between requests,
    and a nearest-navigable search over a 332x316 grid per place is not worth
    repeating.
    """
    grid = get_grid()
    lat, lon = grid.lat_lon
    navigable = _navigable_mask()
    rows, cols = np.nonzero(navigable)
    nav_lat = lat[rows, cols]
    nav_lon = lon[rows, cols]

    out: dict[str, dict] = {}
    for place in ALL_PLACES:
        if not place.sea_access and not place.inland_resupply:
            continue
        d = haversine_km(place.lon, place.lat, nav_lon, nav_lat)
        k = int(np.argmin(d))
        best_km = float(d[k])
        local = best_km <= LOCAL_APPROACH_KM
        if place.inland_resupply:
            # The ship's end of an inland station's supply line: the nearest
            # water a hull can reach. Everything beyond it is overland.
            out[place.place_id] = {
                "row": int(rows[k]), "col": int(cols[k]),
                "lat": round(float(nav_lat[k]), 4),
                "lon": round(float(nav_lon[k]), 4),
                "approach_km": round(best_km, 1),
                "entry_kind": "inland_resupply",
                "note": (
                    f"{place.name} is inland. The route ends at the nearest "
                    f"navigable water, {best_km:.0f} km from the station, where "
                    f"ships discharge at the ice-shelf edge; cargo continues "
                    f"overland. No vessel sails to the station itself."),
            }
            continue
        out[place.place_id] = {
            "row": int(rows[k]), "col": int(cols[k]),
            "lat": round(float(nav_lat[k]), 4),
            "lon": round(float(nav_lon[k]), 4),
            "approach_km": round(best_km, 1),
            # What that distance actually means, so the UI can label it
            # rather than presenting 2,000 km as a berth approach.
            "entry_kind": "berth_approach" if local else "domain_entry",
            "note": (
                "Nearest navigable water to the station. The remainder is an "
                "over-ice or small-craft leg the router does not plan."
                if local else
                "This port lies outside the 25 km analysis domain. The figure "
                "is the open-ocean passage to the first routable water; ice "
                "routing begins there."
            ),
        }
    return out


def approach_for(place_id: str) -> dict | None:
    """The navigable point the router should actually be given."""
    return _approach_index().get(place_id)


def places(kind: str | None = None, sea_access_only: bool = False) -> list[dict]:
    """The gazetteer, each entry carrying its resolved sea approach."""
    index = _approach_index()
    out = []
    for p in ALL_PLACES:
        if kind and p.kind != kind:
            continue
        approach = index.get(p.place_id)
        if sea_access_only and approach is None:
            continue
        item = asdict(p)
        item["approach"] = approach
        item["routable"] = approach is not None
        out.append(item)
    out.sort(key=lambda x: (x["kind"] != "port", x["country"], x["name"]))
    return out
