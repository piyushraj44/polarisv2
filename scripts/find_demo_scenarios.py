"""Search the running API for voyages that are worth demonstrating.

Picking demo routes by intuition does not work here. Most legs return three
identical corridors, because in light ice there genuinely is no trade-off to
make; most icebergs are nowhere near most passages; and which hulls are
refused changes completely with the month. The only reliable way to find a
good scenario is to try a matrix of them against the real engine and read the
numbers back.

"Worth demonstrating" is scored on four things a reviewer actually reacts to:

  * CORRIDOR SPREAD, the three weight profiles returning materially different
    routes rather than one line drawn three times,
  * ICEBERG CONFLICTS close enough to matter, ideally one that breaches a
    berg's 90% credible radius so the severity ramp has something to show,
  * REFUSALS, which are their own kind of good demo: the same leg that a PC3
    completes is closed to a PC5, and saying so is the honest answer,
  * HEAVY ICE actually transited, since a route through open water
    demonstrates nothing.

Needs the API running:  python -m scripts.serve
Then:                   python -m scripts.find_demo_scenarios

Writes exports/demo_scenarios.json.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from itertools import product
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "exports" / "demo_scenarios.json"

# Legs chosen to span the sectors a real programme works in: the Indian
# NCPOR run, the Australian sector, the Peninsula and Weddell where the berg
# catalogue is dense, and the Ross Sea.
LEGS = [
    ("PORT-CPT", "STN-BHA", "Cape Town to Bharati (NCPOR resupply)"),
    ("PORT-CPT", "STN-MAI", "Cape Town to Maitri (via the shelf edge)"),
    ("PORT-CPT", "STN-NEU", "Cape Town to Neumayer III"),
    ("PORT-HBA", "STN-DAV", "Hobart to Davis"),
    ("PORT-HBA", "STN-CAS", "Hobart to Casey"),
    ("PORT-HBA", "STN-DDU", "Hobart to Dumont d'Urville"),
    ("PORT-USH", "STN-ROT", "Ushuaia to Rothera (Peninsula)"),
    ("PORT-USH", "STN-GRW", "Ushuaia to Great Wall (King George Island)"),
    ("PORT-USH", "STN-ESP", "Ushuaia to Esperanza (Weddell side)"),
    ("PORT-LYT", "STN-JBG", "Lyttelton to Jang Bogo (Ross Sea)"),
    ("PORT-PUQ", "STN-GRW", "Punta Arenas to Great Wall"),
    ("PORT-LYT", "STN-MCM", "Lyttelton to McMurdo (Ross Sea)"),
    ("STN-ROT", "STN-ESP", "Rothera to Esperanza (round the Peninsula tip)"),
]

# One month near the maximum, one near the minimum, one shoulder.
DATES = ["2023-09-15", "2023-02-20", "2023-11-20"]
SHIPS = ["POLARIS-DEMO-2", "POLARIS-DEMO-1", "POLARIS-DEMO-3"]  # PC3, PC5, 1A


def _post(base: str, path: str, body: dict, timeout: float = 300.0):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), 200
    except urllib.error.HTTPError as exc:
        try:
            return json.load(exc), exc.code
        except Exception:  # noqa: BLE001
            return {"message": exc.reason}, exc.code
    except Exception as exc:  # noqa: BLE001
        return {"message": str(exc)}, 0


def _get(base: str, path: str, timeout: float = 120.0):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.load(r)


def survey(base: str, with_conflicts: bool = True, tolerance: float | None = None
           ) -> list[dict]:
    places = {p["place_id"]: p
              for p in _get(base, "/places?routable_only=true")["places"]}
    ships = {s["ship_id"]: s for s in _get(base, "/ships")}

    def point(pid: str) -> dict:
        a = places[pid]["approach"]
        return {"lon": a["lon"], "lat": a["lat"]}

    rows: list[dict] = []
    total = len(DATES) * len(LEGS) * len(SHIPS)
    n = 0

    for date, (a, b, label), ship in product(DATES, LEGS, SHIPS):
        n += 1
        if a not in places or b not in places:
            continue
        body = {
            "origin": point(a), "destination": point(b), "ship_id": ship,
            "departure_date": date, "lead_day": 1, "diversify": True,
            "include_segments": with_conflicts,
        }
        if tolerance is not None:
            body["use_iceberg_posterior"] = True
            body["berg_block_probability"] = tolerance

        data, code = _post(base, "/routes/optimize", body)
        base_row = {"date": date, "leg": label, "from": a, "to": b,
                    "ship_id": ship, "ship": ships[ship]["name"],
                    "ice_class": ships[ship]["ice_class"]}

        if code != 200:
            rows.append({**base_row, "status": "refused",
                         "reason": (data.get("message") or "")[:160]})
            print(f"  [{n:3d}/{total}] {date} {base_row['ice_class']:8s} "
                  f"{label[:38]:40s} REFUSED")
            continue

        opts = data["options"]
        cmp_ = data.get("comparison", {})
        row = {
            **base_row, "status": "ok", "n_options": len(opts),
            "distance_km": round(min(o["distance_km"] for o in opts), 1),
            "duration_hours": round(min(o["duration_hours"] for o in opts), 1),
            "fuel_tonnes": round(min(o["fuel_tonnes"] for o in opts), 1),
            "max_sic": round(max(o["max_sic"] for o in opts), 3),
            "risk_score": round(max(o["risk_score"] for o in opts), 1),
            "distance_spread_km": round(cmp_.get("distance_spread_km", 0.0), 1),
            "fuel_spread_tonnes": round(cmp_.get("fuel_spread_tonnes", 0.0), 2),
            "hours_spread": round(cmp_.get("hours_spread", 0.0), 2),
            "closest_iceberg_km": opts[0].get("closest_iceberg_km"),
        }

        if with_conflicts:
            chosen = next((o for o in opts if o["profile"] == "BALANCED"), opts[0])
            segs = chosen.get("segments") or []
            if segs:
                path = ([[segs[0]["from_lon"], segs[0]["from_lat"]]]
                        + [[s["to_lon"], s["to_lat"]] for s in segs])
                cf, ccode = _post(base, "/routes/conflicts", {
                    "waypoints": [{"lon": w[0], "lat": w[1]} for w in path],
                    "ship_id": ship, "departure_date": date, "lead_day": 1,
                    "max_bergs": 6})
                if ccode == 200:
                    cs = cf["conflicts"]
                    row["conflicts"] = [
                        {k: c[k] for k in ("iceberg_id", "severity", "cpa_km",
                                           "tcpa_hours", "inside_r90",
                                           "is_grounded", "length_km")}
                        for c in cs]
                    row["n_conflicts"] = len(cs)
                    row["worst_severity"] = cs[0]["severity"] if cs else None

        rows.append(row)
        print(f"  [{n:3d}/{total}] {date} {row['ice_class']:8s} {label[:38]:40s} "
              f"spread {row['distance_spread_km']:6.0f} km  "
              f"maxSIC {row['max_sic']:.2f}  "
              f"conflicts {row.get('n_conflicts', '-')}")
    return rows


def report(rows: list[dict]) -> None:
    ok = [r for r in rows if r["status"] == "ok"]
    refused = [r for r in rows if r["status"] == "refused"]

    def show(title, items, fmt):
        print(f"\n--- {title} ---")
        for r in items:
            print("  " + fmt(r))

    show("biggest corridor spread, a real trade-off to show",
         sorted(ok, key=lambda x: -x["distance_spread_km"])[:6],
         lambda r: f"{r['date']} {r['ice_class']:8s} {r['leg'][:40]:42s} "
                   f"{r['distance_spread_km']:6.0f} km / "
                   f"{r['fuel_spread_tonnes']:6.1f} t")

    show("heaviest ice actually transited",
         sorted(ok, key=lambda x: -x["max_sic"])[:6],
         lambda r: f"{r['date']} {r['ice_class']:8s} {r['leg'][:40]:42s} "
                   f"maxSIC {r['max_sic']:.2f}  risk {r['risk_score']:.0f}")

    breaching = [r for r in ok if r.get("worst_severity")
                 in {"critical", "warning"}]
    show("conflicts that breach a credible radius",
         breaching[:6],
         lambda r: f"{r['date']} {r['ice_class']:8s} {r['leg'][:40]:42s} "
                   f"{r['worst_severity']}")

    withberg = [r for r in ok if r.get("n_conflicts")]
    show("most iceberg conflicts",
         sorted(withberg, key=lambda x: -x["n_conflicts"])[:6],
         lambda r: f"{r['date']} {r['ice_class']:8s} {r['leg'][:40]:42s} "
                   f"{r['n_conflicts']} bergs")

    print(f"\n{len(refused)} of {len(rows)} combinations were refused, which is "
          f"a capability limit rather than a failure.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8000/api/v1")
    ap.add_argument("--no-conflicts", action="store_true",
                    help="Skip the conflict pass, which is the slow half.")
    ap.add_argument("--tolerance", type=float, default=None,
                    help="Iceberg blocking probability. Loosen it (0.9) to "
                         "let the router cut close and surface a breach.")
    args = ap.parse_args(argv)

    try:
        _get(args.base, "/health")
    except Exception as exc:  # noqa: BLE001
        print(f"API not reachable at {args.base}: {exc}\n"
              f"Start it with: python -m scripts.serve")
        return 1

    rows = survey(args.base, with_conflicts=not args.no_conflicts,
                  tolerance=args.tolerance)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nWrote {OUT} ({len(rows)} rows)")
    report(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
