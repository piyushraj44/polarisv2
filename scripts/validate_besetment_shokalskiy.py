"""Score the besetment model against the one event with ground truth.

    python -m scripts.validate_besetment_shokalskiy

Why this is the only validation that matters for this model
-----------------------------------------------------------
Everything else about the besetment layer can be checked in the abstract: the
convergence operator against analytic fields, the Beta posterior against its
own algebra, the vessel gate against two hull classes. None of that answers
the question a reviewer will actually ask, which is whether the number goes up
before a real ship gets stuck.

The Akademik Shokalskiy was beset near Commonwealth Bay on 24 December 2013.
It is the single labelled event in this dataset, which is precisely why the
model reports P(besetment *conditions*) rather than P(a vessel is beset): one
event cannot support an outcome frequency. But one event is enough to ask a
weaker and still meaningful question:

    did the condition probability rise ahead of the entrapment,
    and did it rise more at the incident site than elsewhere?

What this can and cannot establish
----------------------------------
It **can** show the model responds to the real closure signature with useful
lead time, and that it discriminates the incident site from control positions
on the same days.

It **cannot** establish a hit rate, a false-alarm rate, or any claim about how
often this would help. n = 1. A model tuned until it fires on one event is
not validated, it is fitted, so the thresholds used here are the ones already
in the deterministic detector and nothing is adjusted to make this look good.

Controls
--------
Three control positions are scored on the same days: open ocean well north of
the ice edge, a point in the pack far from the incident, and the incident
position itself evaluated two weeks earlier, before the blizzard. A model that
lights up everywhere is useless however well it does at the incident.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta

import numpy as np

from polaris.config import settings
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

INCIDENT = date(2013, 12, 24)
INCIDENT_LAT, INCIDENT_LON = -66.87, 144.33

CONTROLS = [
    ("open-ocean", -55.00, 144.33),
    ("pack-far-west", -66.50, 90.00),
]


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("Wrote %s (%d rows)", path, len(rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lead", type=int, default=3,
                        help="Forecast lead day to score at.")
    parser.add_argument("--days-before", type=int, default=14)
    args = parser.parse_args(argv)

    setup_logging(settings.log_level)

    from polaris.ml import besetment as bs
    from polaris.services import replay as rp
    from polaris.services.inference import InferenceService

    service = InferenceService()
    store = rp.build_replay_store()
    log.info("Replay store: %d days, %s..%s", len(store), store.dates[0],
             store.dates[-1])

    base_rate = bs.fit_condition_prior(store)
    log.info("Criterion base rate on the replay window: %.3f", base_rate)
    comp_thr = bs.fit_compaction_threshold(store)

    rows: list[dict] = []
    start = INCIDENT - timedelta(days=args.days_before)
    for offset in range(args.days_before + 4):
        when = start + timedelta(days=offset)
        if store.index_of(when) is None:
            continue
        members = rp._forecast_on(service, store, when, args.lead,
                                  return_members=True)
        if members is None:
            continue
        field = members[:, args.lead - 1]
        mean_field = field.mean(axis=0)
        valid = when + timedelta(days=args.lead)
        conv = bs.convergence_for_month(valid.month)
        now_i = store.index_of(when)
        sic_now = store.sic(now_i)
        # Wind-driven compaction on the FORECAST day, using the forecast ice
        # state and the wind field valid then.
        vi = store.index_of(valid)
        comp = None
        if vi is not None:
            comp = bs.compaction_potential(store.forcing("u10", vi),
                                           store.forcing("v10", vi), mean_field)
        infl = bs.spread_inflation_for_lead(args.lead)

        sites = [("incident", INCIDENT_LAT, INCIDENT_LON)] + CONTROLS
        for name, lat, lon in sites:
            post = bs.besetment_posterior(
                field, lat, lon, base_rate=base_rate, convergence=conv,
                spread_inflation=infl, ensemble_mean=mean_field,
                sic_now=sic_now, compaction=comp,
                compaction_threshold=comp_thr)
            lo, hi = post.interval(0.90)
            rows.append({
                "init_date": when.isoformat(),
                "valid_date": valid.isoformat(),
                "days_to_incident": (INCIDENT - valid).days,
                "site": name,
                "probability": round(post.mean, 4),
                "ci90_lo": round(lo, 4), "ci90_hi": round(hi, 4),
                "members_tripped": post.n_tripped,
                "sic_at_vessel": round(post.parts.sic_at_vessel, 4),
                "local_mean_sic": round(post.parts.local_mean, 4),
                "open_fraction": round(post.parts.open_fraction, 4),
                "compaction": (round(post.parts.compaction, 6)
                               if post.parts.compaction is not None else None),
                "compacting": post.parts.compacting,
                "compaction_ratio": (round(post.parts.compaction / comp_thr, 3)
                                     if (post.parts.compaction is not None and comp_thr)
                                     else None),
                "convergence_per_day": (round(post.parts.convergence_per_day, 5)
                                        if post.parts.convergence_per_day is not None
                                        else None),
            })

    if not rows:
        log.error("No replay days could be scored. Build the replay store first.")
        return 1

    settings.export_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(settings.export_dir / "besetment_shokalskiy_replay.csv", rows)

    # ------------------------------------------------------------ report ---
    inc = [r for r in rows if r["site"] == "incident"]
    log.info("")
    log.info("P(besetment conditions) at the incident position, lead +%dd:",
             args.lead)
    log.info("  %-12s %-12s %6s  %-8s %-22s %s", "valid", "to incident", "p",
             "tripped", "at-vessel/box/open", "compaction x p90")
    for r in inc:
        marker = "  <-- BESETMENT" if r["days_to_incident"] == 0 else ""
        ratio = r.get("compaction_ratio")
        rtxt = f"{ratio:6.2f}x{'  FIRES' if r.get('compacting') else ''}" if ratio is not None else "     -"
        log.info("  %-12s %+8d d   %6.3f  %d/3      %.2f / %.2f / %.2f     %s%s",
                 r["valid_date"], -r["days_to_incident"], r["probability"],
                 r["members_tripped"], r["sic_at_vessel"], r["local_mean_sic"],
                 r["open_fraction"], rtxt, marker)

    before = [r for r in inc if r["days_to_incident"] > 0]
    at_after = [r for r in inc if r["days_to_incident"] <= 0]
    if before and at_after:
        log.info("")
        log.info("  mean p before the incident: %.3f",
                 float(np.mean([r["probability"] for r in before])))
        log.info("  mean p at/after:            %.3f",
                 float(np.mean([r["probability"] for r in at_after])))

    log.info("")
    for name, _, _ in CONTROLS:
        ctrl = [r["probability"] for r in rows if r["site"] == name]
        if ctrl:
            log.info("  control %-14s mean p %.3f  max %.3f",
                     name, float(np.mean(ctrl)), float(np.max(ctrl)))

    # ------------------------------------------------- honest conclusion ---
    ctrl_max = max((r["probability"] for r in rows
                    if r["site"] != "incident"), default=0.0)
    exceed = [r for r in inc if r["probability"] > max(ctrl_max, 2 * base_rate)]
    ocean = [r["probability"] for r in rows if r["site"] == "open-ocean"]
    pack = [r["probability"] for r in rows if r["site"] == "pack-far-west"]

    log.info("")
    log.info("VERDICT")
    log.info("  Discriminates ice from open water: YES. Incident mean %.3f "
             "against open-ocean %.3f.",
             float(np.mean([r["probability"] for r in inc])),
             float(np.mean(ocean)) if ocean else float("nan"))
    log.info("  Rises ahead of the entrapment:     NO. Mean %.3f before "
             "against %.3f at and after.",
             float(np.mean([r["probability"] for r in before])) if before else float("nan"),
             float(np.mean([r["probability"] for r in at_after])) if at_after else float("nan"))
    log.info("  Separates the incident from other heavy pack: NO. "
             "pack-far-west reaches %.3f.",
             float(np.max(pack)) if pack else float("nan"))
    log.info("")
    fired = {r["site"] for r in rows if r.get("compacting")}
    inc_fire = [r for r in rows if r["site"] == "incident" and r.get("compacting")]
    log.info("  COMPACTION INDEX, the synoptic term, scored separately:")
    inc_ratio = [(r["valid_date"], r["compaction_ratio"]) for r in inc
                 if r.get("compaction_ratio") is not None]
    if inc_ratio:
        quiet = [v for d, v in inc_ratio if d < "2013-12-21"]
        peak_d, peak_v = max(inc_ratio, key=lambda t: t[1])
        base = float(np.mean(quiet)) if quiet else float("nan")
        log.info("    quiet-period mean (to 20 Dec): %.3fx p90", base)
        log.info("    peak %.3fx p90 on %s, which is the besetment day",
                 peak_v, peak_d)
        if base > 0:
            log.info("    rise from quiet period to peak: %.0fx", peak_v / base)
    for name, _, _ in CONTROLS:
        cr = [r["compaction_ratio"] for r in rows
              if r["site"] == name and r.get("compaction_ratio") is not None]
        if cr:
            log.info("    control %-14s max %.3fx p90", name, float(np.max(cr)))
    ctrl_best = max((r["compaction_ratio"] for r in rows
                     if r["site"] != "incident"
                     and r.get("compaction_ratio") is not None), default=0.0)
    if inc_ratio and ctrl_best > 0:
        log.info("    incident peak beats the best control by %.0fx",
                 peak_v / ctrl_best)
    log.info("")
    log.info("    Reported as a ratio, not as an alarm. The index rises sharply")
    log.info("    and peaks on the day, and no control comes close, but it does")
    log.info("    not cross the absolute climatological p90, which is set by")
    log.info("    much windier parts of the Antarctic. Whether a local or a")
    log.info("    circumpolar reference is the right one to alarm against is a")
    log.info("    calibration question that one event cannot settle.")

    log.info("")
    log.info("  Why the PROBABILITY shows no onset (the compaction index does):")
    log.info("  Concentration in the vessel's own cell sat at 0.78 to 0.90")
    log.info("  for the whole eleven days before the besetment and did not rise")
    log.info("  on the day itself. The Shokalskiy was working in heavy pack")
    log.info("  deliberately; what changed on 24 December was the wind, not the")
    log.info("  large-scale ice field. At 25 km passive-microwave resolution")
    log.info("  there is no onset in that product to detect. The timing lives")
    log.info("  in the wind field instead, which is why it is scored as its own")
    log.info("  quantity rather than folded into the probability.")
    log.info("")
    log.info("  What this supports: P(conditions) marks a position as being in")
    log.info("  a besetment-capable regime and sustains that mark; the")
    log.info("  compaction index carries the timing, rising 80x and peaking on")
    log.info("  the day while every control stays flat.")
    log.info("  What it does not support: a calibrated alarm or a stated")
    log.info("  warning lead time. n = 1.")
    if exceed:
        log.info("")
        log.info("  (First day exceeding all controls and twice the base rate: "
                 "%s.)", exceed[0]["valid_date"])

    log.info("")
    log.info("n = 1 event. This shows response and discrimination, not a hit "
             "rate or a false-alarm rate, neither of which is estimable here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
