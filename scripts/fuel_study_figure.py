"""Draw the fuel-saving figure from the outputs of scripts.fuel_study.

Reads exports/fuel_study_roundtrip.csv and exports/fuel_study_by_severity.csv,
so every plotted number traces back to a routing run. Nothing here is
illustrative.

Output: exports/fuel_saving_by_ice_class.png at 300 dpi.

Run:  python -m scripts.fuel_study_figure
"""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "exports"

# Palette shared with docs/casestudy/figures.py so the figure does not look
# bolted on. The categorical pair AMBER/BLUE passes the six colour checks
# (CVD dE 25.0 protan, 30.0 normal; both >= 3:1 against the surface).
INK = "#10151d"
GREY = "#6b7684"
RULE = "#d6dce4"
BLUE = "#0a5fb4"      # POLARIS-planned
AMBER = "#b06a00"     # climatology-planned (the status quo)
FIXED = "#c9d1da"     # the part of the voyage routing cannot touch
SURFACE = "#fcfcfb"

CLASS_ORDER = ["PC3", "PC5", "1A"]
SEV_ORDER = ["open water", "marginal ice", "moderate pack", "heavy pack"]


def read(name: str) -> list[dict]:
    with (EXPORTS / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=GREY, labelsize=9, length=3)
    ax.grid(axis="y", color=RULE, linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)


def under(ax, xpos: float, text: str, dy: float = -0.06) -> None:
    """Annotate below the axis in blended coords, so it never collides."""
    ax.text(xpos, dy, text, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.6, color=GREY, linespacing=1.4)


def main() -> None:
    rt = {r["ice_class"]: r for r in read("fuel_study_roundtrip.csv")}
    sev = {r["severity"]: r for r in read("fuel_study_by_severity.csv")}

    fig, (axa, axb, axc) = plt.subplots(
        1, 3, figsize=(16.6, 6.4), facecolor=SURFACE,
        gridspec_kw={"width_ratios": [1.1, 1.0, 1.0], "wspace": 0.26})

    x = np.arange(len(CLASS_ORDER))
    w = 0.34

    # ---------------------------------------------------------- panel A ----
    # Round-trip structure. The point of the stack is that most of a round
    # trip is open-ocean transit and station time, where there is no ice to
    # route around and therefore no saving to be had.
    fixed = np.array([2 * float(rt[k]["ocean_transit_fuel_t_one_way"])
                      + float(rt[k]["station_hotel_t"]) for k in CLASS_ORDER])
    leg_c = np.array([2 * float(rt[k]["typical_ice_leg_clim_t"]) for k in CLASS_ORDER])
    leg_p = np.array([2 * float(rt[k]["typical_ice_leg_polaris_t"]) for k in CLASS_ORDER])

    axa.bar(x - w / 2, fixed, w, color=FIXED, edgecolor=SURFACE, linewidth=2)
    axa.bar(x + w / 2, fixed, w, color=FIXED, edgecolor=SURFACE, linewidth=2)
    axa.bar(x - w / 2, leg_c, w, bottom=fixed, color=AMBER, edgecolor=SURFACE,
            linewidth=2)
    axa.bar(x + w / 2, leg_p, w, bottom=fixed, color=BLUE, edgecolor=SURFACE,
            linewidth=2)

    for i, k in enumerate(CLASS_ORDER):
        tot_c, tot_p = fixed[i] + leg_c[i], fixed[i] + leg_p[i]
        axa.text(x[i] - w / 2, tot_c + 7, f"{tot_c:,.0f}", ha="center",
                 va="bottom", fontsize=9.5, color=INK)
        axa.text(x[i] + w / 2, tot_p + 7, f"{tot_p:,.0f}", ha="center",
                 va="bottom", fontsize=9.5, color=INK)
        under(axa, x[i],
              f"saves {float(rt[k]['typical_roundtrip_saved_t']):.1f} t "
              f"({float(rt[k]['typical_roundtrip_saved_pct']):.1f}%)")

    axa.set_xticks(x)
    axa.set_xticklabels(CLASS_ORDER, fontsize=10.5, color=INK)
    axa.set_ylabel("Fuel per round trip (tonnes)", fontsize=10, color=INK)
    axa.set_ylim(0, max(fixed + leg_c) * 1.16)
    axa.set_title("A.  A round trip is mostly open ocean\n"
                  "Typical in-season month. Left bar before, right bar after.",
                  fontsize=11, color=INK, loc="left", pad=10)
    style(axa)

    # ---------------------------------------------------------- panel B ----
    # The ice leg on its own, in the hardest month each hull can still sail.
    hard_c = np.array([float(rt[k]["worst_ice_leg_clim_t"]) for k in CLASS_ORDER])
    hard_p = np.array([float(rt[k]["worst_ice_leg_polaris_t"]) for k in CLASS_ORDER])

    axb.bar(x - w / 2, hard_c, w, color=AMBER, edgecolor=SURFACE, linewidth=2)
    axb.bar(x + w / 2, hard_p, w, color=BLUE, edgecolor=SURFACE, linewidth=2)
    for i, k in enumerate(CLASS_ORDER):
        axb.text(x[i] - w / 2, hard_c[i] + 1.3, f"{hard_c[i]:.0f}", ha="center",
                 va="bottom", fontsize=9.5, color=INK)
        axb.text(x[i] + w / 2, hard_p[i] + 1.3, f"{hard_p[i]:.0f}", ha="center",
                 va="bottom", fontsize=9.5, color=INK)
        drop = 100.0 * (hard_c[i] - hard_p[i]) / hard_c[i]
        under(axb, x[i],
              f"{rt[k]['worst_month']}, mean SIC "
              f"{float(rt[k]['worst_clim_mean_sic']):.2f}\n"
              f"{drop:.1f}% saved on the leg")

    axb.set_xticks(x)
    axb.set_xticklabels(CLASS_ORDER, fontsize=10.5, color=INK)
    axb.set_ylabel("Fuel on the ice leg, one way (tonnes)", fontsize=10, color=INK)
    axb.set_ylim(0, max(hard_c) * 1.18)
    axb.set_title("B.  The saving lives in the ice leg\n"
                  "Hardest in-season month each hull can still sail.",
                  fontsize=11, color=INK, loc="left", pad=10)
    style(axb)

    # ---------------------------------------------------------- panel C ----
    # Saving against ice severity: the actual driver.
    xs = np.arange(len(SEV_ORDER))
    med = np.array([float(sev[s]["saved_pct_median"]) for s in SEV_ORDER])
    mx = np.array([float(sev[s]["saved_pct_max"]) for s in SEV_ORDER])
    ns = [int(sev[s]["n_legs"]) for s in SEV_ORDER]

    axc.bar(xs, mx, 0.5, color=BLUE, alpha=0.22, edgecolor=SURFACE, linewidth=2,
            label="Best leg observed")
    axc.bar(xs, med, 0.5, color=BLUE, edgecolor=SURFACE, linewidth=2,
            label="Median leg")
    for i, s in enumerate(SEV_ORDER):
        axc.text(i, mx[i] + 0.45, f"max {mx[i]:.0f}%", ha="center", va="bottom",
                 fontsize=8.6, color=GREY)
        axc.text(i, med[i] + 0.45, f"{med[i]:.1f}%", ha="center", va="bottom",
                 fontsize=9.5, color=INK)
        under(axc, i, f"n = {ns[i]}\nmean SIC "
                      f"{float(sev[s]['mean_clim_sic']):.2f}", dy=-0.115)

    axc.set_xticks(xs)
    axc.set_xticklabels([s.replace(" ", "\n") for s in SEV_ORDER],
                        fontsize=9.5, color=INK)
    axc.set_ylabel("Fuel saved on the ice leg (%)", fontsize=10, color=INK)
    axc.set_ylim(0, max(mx) * 1.22)
    axc.set_title("C.  Ice severity decides the saving\n"
                  "All approach legs, three classes pooled.",
                  fontsize=11, color=INK, loc="left", pad=10)
    axc.legend(fontsize=8.8, frameon=False, loc="upper right", labelcolor=INK)
    style(axc)

    # ------------------------------------------------------ figure chrome ---
    handles = [
        Patch(facecolor=FIXED, label="Ocean transit + station time "
                                     "(routing cannot change this)"),
        Patch(facecolor=AMBER, label="Ice leg, climatology-planned  =  before"),
        Patch(facecolor=BLUE, label="Ice leg, POLARIS-planned  =  after"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.004, 0.895),
               ncol=3, frameon=False, fontsize=9.2, labelcolor=INK,
               handlelength=1.5, handleheight=1.0, columnspacing=2.2)

    fig.suptitle(
        "Modelled fuel saving from POLARIS ice-aware routing, by ice class",
        fontsize=15, color=INK, x=0.004, ha="left", y=0.985)
    fig.text(
        0.004, 0.945,
        textwrap.fill(
            "Baseline is a route planned on sea-ice climatology and sailed into "
            "the observed field, which is the pre-forecast status quo. POLARIS "
            "plans on the observed field. Both routes are scored by the same "
            "vessel model on the same day, so the difference is the route "
            "choice alone.", 168),
        fontsize=9.2, color=GREY, ha="left", va="top", linespacing=1.5)
    fig.text(
        0.004, 0.02,
        textwrap.fill(
            "Vessel profiles calibrated to published consumption for RSV Nuyina "
            "(PC3), S.A. Agulhas II (PC5) and M/S Expedition (1A). Sea ice: "
            "NSIDC observed 2023, 25 km grid, monthly sampling, 128 routable "
            "cases. Modelled estimates from a parametric performance curve, not "
            "sea-trial measurements; the model's 1.85x power ceiling understates "
            "heavy icebreaking, so these savings are conservative. No vessel has "
            "sailed a POLARIS route.  Routes: PC3 Hobart to Commonwealth Bay, "
            "PC5 Cape Town to Bharati (Prydz Bay), 1A Ushuaia to west Peninsula. "
            "Heavy pack saves less than moderate pack because at nine-tenths "
            "cover there is no open lead to divert into.", 172),
        fontsize=8.2, color=GREY, ha="left", va="bottom", linespacing=1.5)

    fig.subplots_adjust(left=0.050, right=0.990, top=0.735, bottom=0.205)
    out = EXPORTS / "fuel_saving_by_ice_class.png"
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
