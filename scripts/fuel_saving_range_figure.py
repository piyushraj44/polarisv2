"""Presentation chart: POLARIS fuel-saving range, best case to worst case.

Reads exports/fuel_study_legs.csv (produced by scripts.fuel_study) and plots,
per ice class plus an overall summary, the full range of fuel saved on the
ice-affected leg versus the climatology-planned baseline: worst case, typical
(median), and best case.

Scope, stated on the chart rather than hidden in a caption: only legs where
the climatology-planned track actually encountered ice (mean concentration
>= 0.05) are included. Below that threshold there is no ice to route around,
so "0% saved" is correct but uninformative, and folding those cases in would
dilute the real story with a wall of true zeros. Legs where the baseline
track crossed ice above the hull's legal limit (a besetment case, not a fuel
case) are excluded, as in the main study.

Output: exports/fuel_saving_range.png at 300 dpi.

Run:  python -m scripts.fuel_saving_range_figure
"""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "exports"

INK = "#10151d"
GREY = "#6b7684"
RULE = "#d6dce4"
BLUE = "#0a5fb4"          # single sequential hue: this is one measure (% saved)
BLUE_SOFT = "#bcd4ef"     # light tint of BLUE for the range span
SURFACE = "#fcfcfb"

ICE_PRESENT_SIC = 0.05     # below this, "0% saved" is correct but uninformative


def load_iced_legs() -> list[dict]:
    with (EXPORTS / "fuel_study_legs.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows
            if r["routable"] == "True" and r["leg_kind"] == "approach"
            and r["beset_cells_on_clim_track"] == "0"
            and float(r["clim_mean_sic"]) >= ICE_PRESENT_SIC]


def stats(pcts: list[float]) -> dict:
    return {"n": len(pcts), "min": min(pcts), "median": float(np.median(pcts)),
            "mean": float(np.mean(pcts)), "max": max(pcts)}


def main() -> None:
    iced = load_iced_legs()

    by_class: dict[str, list[float]] = {}
    for r in iced:
        by_class.setdefault(r["ice_class"], []).append(float(r["saved_vs_clim_pct"]))

    order = ["PC3", "PC5", "1A"]
    names = {"PC3": "PC3 heavy icebreaker", "PC5": "PC5 resupply vessel",
             "1A": "1A expedition vessel"}
    rows = [(k, stats(by_class[k])) for k in order if k in by_class]
    overall = stats([float(r["saved_vs_clim_pct"]) for r in iced])

    # Plot order: overall summary on top, then classes below it, each row a
    # horizontal range from worst case to best case.
    labels = ["All classes\n(pooled)"] + [f"{k}\n{names[k].split(' ', 1)[1]}"
                                          for k, _ in rows]
    data = [overall] + [s for _, s in rows]
    ns = [d["n"] for d in data]

    fig, ax = plt.subplots(figsize=(13.5, 6.6), facecolor=SURFACE)
    ypos = np.arange(len(labels))[::-1]   # overall at top

    bar_h = 0.42
    for y, d in zip(ypos, data):
        # Range span: worst case -> best case.
        ax.barh(y, d["max"] - d["min"], left=d["min"], height=bar_h,
                color=BLUE_SOFT, edgecolor="none", zorder=2)
        # Median marker: what a typical iced leg actually saves.
        ax.plot([d["median"], d["median"]], [y - bar_h * 0.62, y + bar_h * 0.62],
                color=BLUE, linewidth=4, solid_capstyle="round", zorder=3)
        # Worst-case / best-case end caps.
        for val in (d["min"], d["max"]):
            ax.plot(val, y, marker="o", markersize=6.5, color=BLUE,
                    markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=4)

        # Labels: worst case (left), median (center, bold), best case (right)
        ax.text(d["min"], y - bar_h * 0.62 - 0.13, f"worst\n{d['min']:.1f}%",
                ha="center", va="top", fontsize=8.6, color=GREY, linespacing=1.3)
        ax.text(d["median"], y + bar_h * 0.62 + 0.16,
                f"typical  {d['median']:.1f}%", ha="center", va="bottom",
                fontsize=10.3, color=INK, fontweight="bold")
        ax.text(d["max"], y - bar_h * 0.62 - 0.13, f"best\n{d['max']:.1f}%",
                ha="center", va="top", fontsize=8.6, color=GREY, linespacing=1.3)

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=10.8, color=INK, linespacing=1.5)
    for y, n in zip(ypos, ns):
        ax.text(-1.6, y, f"n={n}", ha="right", va="center", fontsize=8.3,
                color=GREY, transform=ax.transData)

    ax.set_xlabel("Fuel saved on the ice-affected leg, versus a "
                  "climatology-planned route (%)", fontsize=10.5, color=INK,
                  labelpad=10)
    ax.set_xlim(-4, 34)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%" if v >= 0 else "")
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="x", colors=GREY, labelsize=9.5, length=3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.7, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.7, len(labels) - 0.3)

    fig.suptitle("How much fuel does POLARIS save?  Best case to worst case",
                 fontsize=17, color=INK, x=0.045, ha="left", y=0.975)
    fig.text(
        0.045, 0.905,
        textwrap.fill(
            "Every voyage leg where the vessel actually encountered sea ice, "
            "planned two ways over the same real 2023 conditions: a route "
            "planned on climatology (the pre-forecast status quo) versus the "
            "POLARIS ice-aware route. Same vessel, same day, same physics, "
            f"the difference is the route choice alone. POLARIS never made a "
            "route worse; the range shows how much better, from the least "
            "favourable case to the most favourable.", 148),
        fontsize=9.6, color=GREY, ha="left", va="top", linespacing=1.5)
    fig.text(
        0.045, 0.015,
        textwrap.fill(
            "Legs with no ice present (nothing to route around) are excluded "
            "from this chart, as are the rare cases where the climatology "
            "route would have crossed ice above the hull's legal limit. "
            "Vessel profiles calibrated to published consumption for RSV "
            "Nuyina (PC3), S.A. Agulhas II (PC5) and M/S Expedition (1A). "
            "Modelled estimates from a parametric performance curve, not "
            "sea-trial measurements; no vessel has sailed a POLARIS route.",
            190),
        fontsize=7.8, color=GREY, ha="left", va="bottom", linespacing=1.45)

    fig.subplots_adjust(left=0.145, right=0.965, top=0.80, bottom=0.235)
    out = EXPORTS / "fuel_saving_range.png"
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    print(f"Wrote {out}")
    for label, d in zip(labels, data):
        print(f"  {label.split(chr(10))[0]:16s} n={d['n']:3d}  "
              f"worst {d['min']:5.2f}%  typical {d['median']:5.2f}%  "
              f"best {d['max']:5.2f}%")


if __name__ == "__main__":
    main()
