"""Generate every data figure in the POLARIS technical case study.

Each figure is drawn from the project's own exported artefacts. Nothing here
is illustrative: if a number is plotted, it came out of a training or
evaluation run and can be traced to a file in exports/ or to
frontend/data/presentation.json.

Output: 300 dpi PNG into docs/casestudy/fig/.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "exports"
SNAPSHOT = ROOT / "frontend" / "data" / "presentation.json"
OUT = Path(__file__).resolve().parent / "fig"
OUT.mkdir(parents=True, exist_ok=True)

# Palette shared with the PDF body so figures do not look bolted on.
INK = "#10151d"
GREY = "#6b7684"
RULE = "#d6dce4"
BLUE = "#0a5fb4"     # model output
TEAL = "#0c7f72"     # observed data
AMBER = "#b06a00"    # counterfactual / hypothetical
CRIMSON = "#9d2235"
SLATE = "#8a94a3"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "Corbel", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 8.2,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "grid.color": RULE,
    "grid.linewidth": 0.6,
})


def _clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.7)
    ax.grid(True, axis=grid_axis, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def _rows(name):
    with open(EXPORTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _snap():
    with open(SNAPSHOT, encoding="utf-8") as fh:
        return json.load(fh)


def _save(fig, name):
    path = OUT / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path.name)


# ---------------------------------------------------------------- figures ---

def fig_seaice_rmse_by_lead():
    """RMSE per lead day, model against all three baselines."""
    rows = _rows("seaice_evaluation_by_lead.csv")
    series = {}
    for r in rows:
        series.setdefault(r["model"], []).append((int(r["lead_day"]), float(r["rmse"])))
    for k in series:
        series[k].sort()

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(6.9, 2.65), gridspec_kw={"width_ratios": [1.15, 1]})

    style = [
        ("model", "POLARIS ConvLSTM ensemble", BLUE, "-", 2.0, "o"),
        ("persistence", "Persistence", SLATE, "-", 1.2, "s"),
        ("damped_persistence", "Damped persistence", AMBER, "--", 1.2, "^"),
        ("climatology", "Climatology", CRIMSON, ":", 1.2, "D"),
    ]
    for key, label, colour, ls, lw, mk in style:
        xs = [d for d, _ in series[key]]
        ys = [v for _, v in series[key]]
        ax.plot(xs, ys, ls, color=colour, linewidth=lw, marker=mk,
                markersize=3.1, label=label)
    ax.set_xlabel("Forecast lead (days)")
    ax.set_ylabel("RMSE (concentration)")
    ax.set_title("(a)  Forecast error against baselines")
    ax.set_xticks(range(1, 8))
    ax.legend(loc="center right", bbox_to_anchor=(1.02, 0.52))
    _clean(ax)

    for key, label, colour, ls, lw, mk in style[:3]:
        xs = [d for d, _ in series[key]]
        ys = [v for _, v in series[key]]
        ax2.plot(xs, ys, ls, color=colour, linewidth=lw, marker=mk,
                 markersize=3.1, label=label)
    ax2.set_xlabel("Forecast lead (days)")
    ax2.set_ylabel("RMSE (concentration)")
    ax2.set_title("(b)  Crossover detail, climatology omitted")
    ax2.set_xticks(range(1, 8))
    ax2.axvspan(0.7, 1.45, color=CRIMSON, alpha=0.07, lw=0)
    ax2.annotate("persistence still\nwins at day 1",
                 xy=(1, 0.0325), xytext=(1.75, 0.0455),
                 fontsize=7.0, color=CRIMSON,
                 arrowprops=dict(arrowstyle="-", color=CRIMSON, lw=0.7))
    ax2.annotate("model ahead\nfrom day 2", xy=(4.4, 0.0655), xytext=(3.0, 0.0345),
                 fontsize=7.0, color=BLUE,
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    _clean(ax2)
    _save(fig, "f_seaice_rmse.png")


def fig_seaice_skill_and_spread():
    """Skill against persistence, and ensemble spread growth."""
    skill = {int(r["lead_day"]): float(r["skill_vs_persistence"]) * 100.0
             for r in _rows("seaice_skill_by_lead.csv")}
    spread = {int(r["lead_day"]): float(r["mean_ensemble_spread"])
              for r in _rows("seaice_ensemble_spread.csv")}
    days = sorted(skill)

    fig, ax = plt.subplots(figsize=(6.9, 2.5))
    vals = [skill[d] for d in days]
    colours = [CRIMSON if v < 0 else BLUE for v in vals]
    bars = ax.bar([d - 0.17 for d in days], vals, width=0.34, color=colours, zorder=3)
    ax.axhline(0, color=INK, linewidth=0.8, zorder=4)
    ax.set_ylabel("Skill vs persistence (%)", color=BLUE)
    ax.set_xlabel("Forecast lead (days)")
    ax.set_xticks(days)
    ax.set_ylim(-2.6, 6.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.24 if v >= 0 else -0.62),
                f"{v:+.1f}", ha="center", fontsize=6.8,
                color=CRIMSON if v < 0 else BLUE, fontweight="bold")
    _clean(ax)

    ax2 = ax.twinx()
    ax2.plot([d + 0.17 for d in days], [spread[d] for d in days],
             color=AMBER, marker="o", markersize=3.2, linewidth=1.5, zorder=5)
    ax2.set_ylabel("Mean ensemble spread", color=AMBER)
    ax2.tick_params(axis="y", colors=AMBER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(RULE)
    ax2.set_ylim(0, 0.0125)
    ax.set_title("Skill grows with lead time; the uncertainty band widens with it")
    _save(fig, "f_seaice_skill.png")


def fig_seaice_ablation():
    """The three trained sea-ice versions, all reported."""
    with open(EXPORTS / "model_registry.csv", newline="", encoding="utf-8") as fh:
        reg = [r for r in csv.DictReader(fh) if r["kind"] == "seaice_convlstm"]
    by_version = {r["version"]: json.loads(r["metrics_json"]) for r in reg}
    order = [
        ("v20260901-180533", "v1  absolute sigmoid\nhead, 3 seeds"),
        ("v20260901-193107", "v2  delta head\n1 seed"),
        ("v20260901-195230", "v3  delta head\n3-seed ensemble"),
    ]
    labels = [lab for _, lab in order]
    rmse = [by_version[v]["test_rmse"] for v, _ in order]
    mae = [by_version[v]["test_mae"] for v, _ in order]
    skill = [by_version[v]["test_skill_vs"]["persistence"] * 100 for v, _ in order]

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35))
    for ax, vals, title, fmt in (
        (axes[0], rmse, "Test RMSE", "{:.4f}"),
        (axes[1], mae, "Test MAE", "{:.4f}"),
        (axes[2], skill, "Skill vs persistence (%)", "{:+.1f}"),
    ):
        cols = [SLATE, SLATE, BLUE]
        if title.startswith("Skill"):
            cols = [CRIMSON if v < 0 else (BLUE if i == 2 else SLATE)
                    for i, v in enumerate(vals)]
        b = ax.bar(range(3), vals, color=cols, width=0.62, zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=6.4)
        ax.set_title(title, fontsize=8.4)
        span = max(vals) - min(min(vals), 0)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2,
                    v + (span * 0.045 if v >= 0 else -span * 0.13),
                    fmt.format(v), ha="center", fontsize=6.9, fontweight="bold",
                    color=INK)
        if min(vals) < 0:
            ax.axhline(0, color=INK, linewidth=0.7)
        _clean(ax)
    fig.suptitle("Every trained version is reported, including the one that lost",
                 fontsize=9.2, fontweight="bold", color=INK, y=1.045)
    _save(fig, "f_seaice_ablation.png")


def fig_drift_errors():
    """Iceberg drift ADE/FDE, pooled and mobile-only."""
    rows = {r["model"]: r for r in _rows("iceberg_drift_summary.csv")}
    order = [
        ("hybrid_gbm", "Hybrid\nphysics + GBM", BLUE),
        ("hybrid_mlp_comparison", "Hybrid\nphysics + MLP", SLATE),
        ("persistence", "Persistence", AMBER),
        ("physics_only", "Physics only", CRIMSON),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
    x = np.arange(len(order))
    for axis, (kade, kfde, title) in (
        (ax, ("ade_km", "fde_km", "(a)  All 302 test windows")),
        (ax2, ("ade_km_mobile", "fde_km_mobile", "(b)  137 mobile windows only")),
    ):
        ade = [float(rows[k][kade]) for k, _, _ in order]
        fde = [float(rows[k][kfde]) for k, _, _ in order]
        cols = [c for _, _, c in order]
        axis.bar(x - 0.19, ade, width=0.36, color=cols, zorder=3)
        axis.bar(x + 0.19, fde, width=0.36, color=cols, alpha=0.45, zorder=3)
        for i, (a, f) in enumerate(zip(ade, fde)):
            axis.text(i - 0.19, a + 1.4, f"{a:.1f}", ha="center", fontsize=6.6, color=INK)
            axis.text(i + 0.19, f + 1.4, f"{f:.1f}", ha="center", fontsize=6.6, color=INK)
        axis.set_xticks(x)
        axis.set_xticklabels([lab for _, lab, _ in order], fontsize=6.8)
        axis.set_title(title)
        _clean(axis)
    ax.set_ylabel("Position error (km)")
    ax.set_ylim(0, 86)
    hb = [plt.Rectangle((0, 0), 1, 1, color=INK),
          plt.Rectangle((0, 0), 1, 1, color=INK, alpha=0.45)]
    ax2.legend(hb, ["ADE  mean over 7 days", "FDE  day-7 final position"],
               loc="upper left", fontsize=7.0)
    fig.text(0.5, -0.055,
             "Pooling grounded bergs into (a) flatters every method. "
             "Panel (b) is the honest comparison.",
             ha="center", fontsize=7.0, color=GREY, style="italic")
    _save(fig, "f_drift_errors.png")


def fig_drift_growth():
    """Error growth with lead day, from the registry metrics block."""
    with open(EXPORTS / "model_registry.csv", newline="", encoding="utf-8") as fh:
        reg = [r for r in csv.DictReader(fh) if r["kind"] == "drift_hybrid"][0]
    m = json.loads(reg["metrics_json"])
    per = m["per_lead_mean_km"]
    days = list(range(1, 8))

    fig, ax = plt.subplots(figsize=(6.9, 2.4))
    for key, label, colour, ls, mk in (
        ("hybrid", "Hybrid (physics + GBM)", BLUE, "-", "o"),
        ("persistence", "Persistence", AMBER, "--", "s"),
        ("physics", "Physics only", CRIMSON, ":", "^"),
    ):
        ax.plot(days, per[key], ls, color=colour, marker=mk, markersize=3.2,
                linewidth=1.7 if key == "hybrid" else 1.2, label=label)
    ax.plot(days, m["mlp_comparison"]["per_lead_mean_km"], "-", color=SLATE,
            linewidth=1.1, marker="v", markersize=3.0, label="Hybrid (physics + MLP)")
    ax.set_xlabel("Forecast lead (days)")
    ax.set_ylabel("Mean position error (km)")
    ax.set_xticks(days)
    ax.set_title("Trajectory error growth, 302 held-out windows")
    ax.legend(loc="upper left")
    _clean(ax)
    _save(fig, "f_drift_growth.png")


def fig_drift_importance():
    """Permutation importance: the physics term should dominate."""
    rows = _rows("iceberg_drift_feature_importance.csv")[:10]
    names = [r["feature"] for r in rows][::-1]
    vals = [float(r["importance_rmse_increase"]) for r in rows][::-1]
    errs = [float(r["importance_std"]) for r in rows][::-1]

    fig, ax = plt.subplots(figsize=(6.9, 2.4))
    cols = [BLUE if n in ("u_physics", "v_physics") else SLATE for n in names]
    ax.barh(names, vals, xerr=errs, color=cols, height=0.62, zorder=3,
            error_kw=dict(ecolor=GREY, lw=0.7, capsize=1.8))
    ax.set_xlabel("Increase in residual RMSE when the feature is permuted (m/s)")
    ax.set_title("The learned residual leans on the physics term, which is what a "
                 "well-behaved residual model should do")
    ax.tick_params(axis="y", labelsize=7.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="x", linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    _save(fig, "f_drift_importance.png")


def fig_extent_validation():
    """Three years of hemispheric extent, reproduced from the ingest."""
    snap = _snap()
    series = snap["extent_series"]
    dates = [dt.date.fromisoformat(r["date"]) for r in series]
    ext = np.array([r["extent_km2"] for r in series]) / 1e6
    idx = {d: i for i, d in enumerate(dates)}

    fig, ax = plt.subplots(figsize=(6.9, 2.55))
    ax.plot(dates, ext, color=TEAL, linewidth=1.15)
    ax.fill_between(dates, 0, ext, color=TEAL, alpha=0.09)

    for year in (2021, 2022, 2023):
        feb = [d for d in dates if d.year == year and d.month == 2]
        sep = [d for d in dates if d.year == year and d.month == 9]
        lo = min(feb, key=lambda d: ext[idx[d]])
        hi = max(sep, key=lambda d: ext[idx[d]])
        ax.plot([lo], [ext[idx[lo]]], "v", color=CRIMSON, markersize=4.4, zorder=5)
        ax.plot([hi], [ext[idx[hi]]], "^", color=BLUE, markersize=4.4, zorder=5)
        ax.annotate(f"{ext[idx[lo]]:.2f}", xy=(lo, ext[idx[lo]]), xytext=(0, -11),
                    textcoords="offset points", ha="center", fontsize=6.6, color=CRIMSON)
        ax.annotate(f"{ext[idx[hi]]:.2f}", xy=(hi, ext[idx[hi]]), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=6.6, color=BLUE)

    ax.axvspan(dt.date(2023, 1, 1), dt.date(2023, 6, 30), color=AMBER, alpha=0.08, lw=0)
    ax.axvspan(dt.date(2023, 7, 1), dt.date(2023, 12, 31), color=BLUE, alpha=0.08, lw=0)
    ax.text(dt.date(2021, 10, 1), 1.1, "TRAIN  2021-2022", fontsize=6.8,
            color=GREY, fontweight="bold")
    ax.text(dt.date(2023, 1, 20), 1.1, "VAL", fontsize=6.8, color=AMBER, fontweight="bold")
    ax.text(dt.date(2023, 8, 1), 1.1, "TEST", fontsize=6.8, color=BLUE, fontweight="bold")

    ax.set_ylabel("Sea-ice extent (million km$^2$)")
    ax.set_ylim(0, 22)
    ax.set_title("Hemispheric extent reproduced from the ingest, with the "
                 "chronological split")
    _clean(ax)
    _save(fig, "f_extent.png")


def fig_shokalskiy_timeline():
    """Observed concentration at the reconstructed vessel position."""
    snap = _snap()
    sk = snap["shokalskiy"]
    frames = sk["frames"]
    dates = [dt.date.fromisoformat(f["date"]) for f in frames]
    sic = [f["sic_at_vessel"] for f in frames]
    warned = {dt.date.fromisoformat(d) for d in sk["warned_dates"]}
    beset = dt.date.fromisoformat(sk["incident_date"])
    idx = {d: i for i, d in enumerate(dates)}

    fig, ax = plt.subplots(figsize=(6.9, 2.75))
    ax.plot(dates, sic, color=TEAL, linewidth=1.7, marker="o", markersize=3.0,
            label="Observed NSIDC concentration at vessel cell")

    wx = [d for d in dates if d in warned]
    wy = [sic[idx[d]] for d in wx]
    ax.plot(wx, wy, "o", markersize=7.2, markerfacecolor="none",
            markeredgecolor=AMBER, markeredgewidth=1.5,
            label="Day the besetment check fires (model-derived)")

    ax.axvline(beset, color=CRIMSON, linewidth=1.1, linestyle="--")
    ax.annotate("BESET\n24 Dec", xy=(beset, 0.856), xytext=(6, -30),
                textcoords="offset points", fontsize=7.0, color=CRIMSON,
                fontweight="bold")
    first = dt.date.fromisoformat(sk["first_warning_date"])
    ax.annotate("first warning\n20 Dec", xy=(first, 0.592), xytext=(-46, 14),
                textcoords="offset points", fontsize=7.0, color=AMBER,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    ax.annotate("evacuated 2 Jan", xy=(dt.date(2014, 1, 2), 1.0), xytext=(5, 8),
                textcoords="offset points", fontsize=7.0, color=GREY)
    ax.annotate("broke free 7 Jan", xy=(dt.date(2014, 1, 7), 0.48), xytext=(-5, -18),
                textcoords="offset points", fontsize=7.0, color=GREY, ha="right")

    ax.annotate("", xy=(beset, 0.115), xytext=(first, 0.115),
                arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.0))
    ax.text(dt.date(2013, 12, 22), 0.145,
            "4 days of warning before besetment", ha="center", fontsize=7.0,
            color=AMBER, fontweight="bold")

    ax.set_ylabel("Sea-ice concentration")
    ax.set_ylim(-0.03, 1.14)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Shokalskiy replay: observed ice, model-derived warnings, "
                 "December 2013 to January 2014")
    ax.legend(loc="upper left", fontsize=7.0)
    _clean(ax)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    _save(fig, "f_shokalskiy.png")


def fig_vessel_curves():
    """Speed and fuel against concentration for the four demo profiles."""
    snap = _snap()
    vessels = snap["vessels"]
    cols = {"PC3": BLUE, "PC5": TEAL, "1A": AMBER}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.5))
    for v in vessels:
        curve = [c for c in v["curve"] if c["can_transit"]]
        xs = [c["sic"] for c in curve]
        colour = cols.get(v["ice_class"], SLATE)
        dash = "-" if v["ship_id"] != "POLARIS-REPLAY-SHOKALSKIY" else "--"
        lab = f"{v['name']}  ({v['ice_class']})"
        ax.plot(xs, [c["speed_kn"] for c in curve], dash, color=colour,
                linewidth=1.5, marker="o", markersize=2.8, label=lab)
        ax2.plot(xs, [c["fuel_t_per_100km"] for c in curve], dash, color=colour,
                 linewidth=1.5, marker="o", markersize=2.8, label=lab)
        ax.plot([v["max_sic"]], [0], "x", color=colour, markersize=5, markeredgewidth=1.4)
    ax.set_xlabel("Sea-ice concentration")
    ax.set_ylabel("Achievable speed (knots)")
    ax.set_title("(a)  Speed collapses as ice thickens")
    ax2.set_xlabel("Sea-ice concentration")
    ax2.set_ylabel("Fuel (tonnes per 100 km)")
    ax2.set_title("(b)  Fuel per kilometre climbs faster")
    for a in (ax, ax2):
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        _clean(a)
    ax2.legend(loc="upper left", fontsize=6.6)
    fig.text(0.5, -0.06,
             "Curves end at each hull's rated concentration limit. Parametric "
             "estimates, not model-basin measurements.",
             ha="center", fontsize=7.0, color=GREY, style="italic")
    _save(fig, "f_vessel_curves.png")


def fig_vessel_divergence():
    """Same voyage, same day, four vessels: the decision differs."""
    rows = [r for r in _rows("route_scenarios.csv") if r["profile"] == "BALANCED"]
    key = ("Weddell Sea to Prydz Bay long haul", "2023-06-15")
    sel = [r for r in rows if (r["voyage"], r["date"]) == key and r["routable"] == "True"]
    sel.sort(key=lambda r: -float(r["max_sic_rating"]))

    allrows = _rows("route_scenarios.csv")
    tally = {}
    for r in allrows:
        k = r["ice_class"]
        t, ok = tally.get(k, (0, 0))
        tally[k] = (t + 1, ok + (1 if r["routable"] == "True" else 0))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6),
                                  gridspec_kw={"width_ratios": [1.25, 1]})

    names = [r["ship"].replace(" (replay)", "").replace("MV ", "") for r in sel]
    short = [n if len(n) < 17 else n[:15] + "." for n in names]
    dist = [float(r["distance_km"]) for r in sel]
    risk = [float(r["risk_score"]) for r in sel]
    fuel = [float(r["fuel_tonnes"]) for r in sel]
    x = np.arange(len(sel))

    ax.bar(x, risk, width=0.55, color=[BLUE, TEAL, AMBER, CRIMSON], zorder=3)
    for i, (r_, d_, f_) in enumerate(zip(risk, dist, fuel)):
        ax.text(i, r_ + 0.9, f"risk {r_:.1f}", ha="center", fontsize=6.8,
                fontweight="bold", color=INK)
        ax.text(i, 1.5, f"{d_:,.0f} km\n{f_:.0f} t", ha="center", fontsize=6.4,
                color="white")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{r['ice_class']}" for s, r in zip(short, sel)],
                       fontsize=6.6)
    ax.set_ylabel("Route risk score (0-100)")
    ax.set_ylim(0, 46)
    ax.set_title("(a)  Weddell Sea to Prydz Bay, 15 June 2023")
    _clean(ax)

    classes = ["PC3", "PC5", "1A"]
    pct = [100.0 * tally[c][1] / tally[c][0] for c in classes]
    b = ax2.bar(classes, pct, width=0.55, color=[BLUE, TEAL, AMBER], zorder=3)
    for r_, c in zip(b, classes):
        t, ok = tally[c]
        ax2.text(r_.get_x() + r_.get_width() / 2, r_.get_height() + 2.2,
                 f"{ok}/{t}", ha="center", fontsize=7.0, fontweight="bold", color=INK)
    ax2.set_ylabel("Voyages with a feasible route (%)")
    ax2.set_ylim(0, 116)
    ax2.set_title("(b)  Feasibility across 160 scenarios, by hull class")
    _clean(ax2)
    fig.text(0.5, -0.06,
             "Identical environment and identical endpoints. The hull decides both "
             "the route and whether one exists at all.",
             ha="center", fontsize=7.0, color=GREY, style="italic")
    _save(fig, "f_vessel_divergence.png")


def fig_wind_factor():
    """Why the Arctic 2 percent wind rule does not transfer."""
    snap = _snap()
    tbl = snap["config"]["wind_factor_table"]
    ratio = [t["freeboard_to_draft"] for t in tbl]
    pct = [t["wind_percent"] for t in tbl]
    labels = [t["regime"] for t in tbl]

    fig, ax = plt.subplots(figsize=(6.9, 2.3))
    cols = [CRIMSON if "wind" in l else (AMBER if "mixed" in l else BLUE)
            for l in labels]
    ax.plot(ratio, pct, "-", color=SLATE, linewidth=1.0, zorder=2)
    ax.scatter(ratio, pct, s=42, c=cols, zorder=3)
    # the two deep-keeled points sit close together, so alternate the labels
    offsets = [(12, -16, "left"), (0, 10, "center"), (0, 10, "center"),
               (0, 10, "center"), (-8, -20, "right")]
    for r_, p_, t, off in zip(ratio, pct, tbl, offsets):
        dx, dy, ha = off
        ax.annotate(f"draft {t['draft_m']:.0f} m\n{p_:.2f}% of wind",
                    xy=(r_, p_), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=6.5, color=INK)
    ax.axhline(2.0, color=CRIMSON, linestyle="--", linewidth=0.9)
    ax.text(0.40, 2.10, 'Arctic "2% of wind" rule of thumb', fontsize=6.9,
            color=CRIMSON)
    ax.set_xlabel("Freeboard to draft ratio")
    ax.set_ylabel("Wind contribution to drift (%)")
    ax.set_xlim(0.0, 0.88)
    ax.set_ylim(0.35, 4.7)
    ax.set_title("Large tabular bergs are current-followers, not wind-followers")
    _clean(ax)
    _save(fig, "f_wind_factor.png")


ALL = [
    fig_seaice_rmse_by_lead, fig_seaice_skill_and_spread, fig_seaice_ablation,
    fig_drift_errors, fig_drift_growth, fig_drift_importance,
    fig_extent_validation, fig_shokalskiy_timeline,
    fig_vessel_curves, fig_vessel_divergence, fig_wind_factor,
]

if __name__ == "__main__":
    for fn in ALL:
        fn()
    print(f"\n{len(ALL)} figures written to {OUT}")


def fig_cover_map():
    """Real September-maximum concentration field, styled for the dark cover.

    Built as RGBA so open ocean is fully transparent and the ice edge fades
    into the cover background instead of sitting on a visible plate.
    """
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image as PILImage

    snap = _snap()
    h = snap["hemisphere"]
    sic = np.array(h["fields"]["september_maximum"]["values"], dtype=float)
    land = np.array(h["land_mask"], dtype=bool)

    cmap = LinearSegmentedColormap.from_list(
        "coverice", ["#12395c", "#1d5f89", "#3d97b8", "#8ed3e2", "#f2fcff"])

    rgba = np.zeros(sic.shape + (4,), dtype=np.float64)
    ice = np.clip(np.nan_to_num(sic), 0.0, 1.0)
    rgba[..., :3] = cmap(ice)[..., :3]
    # fade out below 15% concentration so the pack edge dissolves into the page,
    # then hold the whole thing back so it reads as a watermark, not a plate
    rgba[..., 3] = np.clip(ice / 0.15, 0.0, 1.0) * 0.34

    land_rgb = np.array([0.10, 0.22, 0.35])
    rgba[land, :3] = land_rgb
    rgba[land, 3] = 0.55

    img = PILImage.fromarray((rgba * 255).astype(np.uint8), mode="RGBA")
    img = img.resize((img.width * 12, img.height * 12), PILImage.LANCZOS)
    img.save(OUT / "f_cover_map.png")
    print("wrote f_cover_map.png")


ALL.append(fig_cover_map)
