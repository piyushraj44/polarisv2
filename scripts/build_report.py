"""Build the 10-page POLARIS report from the project's own numbers.

    python -m scripts.build_report

The model scores, study results and charts are read here from
`frontend/data/presentation.json` (written by scripts.export_presentation from
the trained artifacts) and from the study outputs in `exports/`, so they cannot
drift from what the models actually scored. A few figures are quoted in the
text from their own sources instead: the design test and grounded-berg errors
from docs/ML_MODELS.md, the B09B worked example from the console, and the
timings measured on a laptop CPU.

Writes, under docs/report/:
  polaris-report.html      the full document, which prints to exactly 10 A4 pages
  polaris-report.page.html the same content as a page fragment, for publishing
docs/report/POLARIS_Report.pdf is polaris-report.html printed from Chrome to A4
with background graphics on and no margins.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "frontend" / "data" / "presentation.json").read_text(encoding="utf-8"))
OUT = ROOT / "docs" / "report"
SHOTS = OUT / "img"


# ------------------------------------------------------------------ numbers --
def pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def num(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


SE = D["seaice_evaluation"]
OV = SE["overall"]
SM = D["artifacts"]["seaice_convlstm"]["metrics"]
DM = D["artifacts"]["drift_hybrid"]["metrics"]
MOB = DM["mobile_only"]
PL = DM["per_lead_mean_km"]
SKILL = {r["lead_day"]: r for r in SE["skill_by_lead"]}
CAL = {(r["regime"], r["nominal"]): r for r in D["calibration"]["conformal_coverage"]}
SHARP = {int(r["lead_day"]): r for r in D["calibration"]["sharpness_by_lead"]}
FUEL = D["fuel_study"]
SEV = {r["severity"]: r for r in FUEL["by_severity"]}
IMP = D["drift_feature_importance"]
SK = D["shokalskiy"]
BES = D["besetment"]
STORE = D["store"]
BERGS = D["icebergs"]
POST = D["posterior_demo"]
# The calibrated chance of ice above the hull's limit, as fitted and scored
# (polaris.ml.seaice.exceedance): its worst reliability gap over the test half.
IR = D["ice_risk"]
IR_GAP = round(IR["worst_gap"] * 100)
# Every port-to-station passage on the demonstration dates (scripts.time_routes).
TM = json.loads((ROOT / "exports" / "route_timing.json").read_text(encoding="utf-8"))["summary"]
# The decision-layer backtest (scripts.backtest_decisions).
BT = D["decision_backtest"]["summary"]
BT_ICE, BT_BERG = BT["by_kind"]["ICE"], BT["by_kind"]["BERG"]


def _all_or(k: dict) -> str:
    return (f"all {k['hazards']}" if k["detected"] == k["hazards"]
            else f"{k['detected']} of {k['hazards']}")
PROFILES = D["config"]["routing_profiles"]
LIMITS = D["config"]["ice_class_limits"]

RT = list(csv.DictReader((ROOT / "exports" / "fuel_study_roundtrip.csv").open(encoding="utf-8")))
RT_WORST = max(float(r["worst_roundtrip_saved_pct"]) for r in RT)
RT_TYPICAL = max(float(r["typical_roundtrip_saved_pct"]) for r in RT)
N_SEV_LEGS = sum(int(r["n_legs"]) for r in FUEL["by_severity"])
BEST_LEG = max(r["saved_pct_max"] for r in FUEL["by_severity"])

N = {
    "ice_clim": 1 - OV["model"]["rmse"] / OV["climatology"]["rmse"],
    "ice_damped": SM["test_skill_vs"]["damped_persistence"],
    "ice_pers_all": SM["test_skill_vs"]["persistence"],
    "ice_d1": SKILL[1]["skill_vs_persistence"],
    "ice_d2": SKILL[2]["skill_vs_persistence"],
    "ice_d7": SKILL[7]["skill_vs_persistence"],
    "drift_gain_mob": MOB["fde_improvement_vs_persistence_pct"] / 100,
    "drift_gain_phys_mob": MOB["fde_improvement_vs_physics_pct"] / 100,
    "drift_d1": 1 - PL["hybrid"][0] / PL["persistence"][0],
    "drift_d7": 1 - PL["hybrid"][-1] / PL["persistence"][-1],
    "cov_mob_raw": CAL[("mobile", 0.9)]["empirical_raw"],
    "cov_mob": CAL[("mobile", 0.9)]["empirical_conformal"],
    "cov_gr_raw": CAL[("grounded", 0.9)]["empirical_raw"],
    "cov_gr": CAL[("grounded", 0.9)]["empirical_conformal"],
    "beset_ratio": BES["incident_site_mean"] / BES["control_site_mean"],
}


# ------------------------------------------------------------------- charts --
def _svg(w: int, h: int, body: str, label: str) -> str:
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" '
            f'class="chart">{body}</svg>')


def line_chart(series, *, w=520, h=230, ymax=None, ylab="", xlab="Forecast lead day",
               yfmt=lambda v: f"{v:g}", label=""):
    """series: [(name, [y per lead day 1..n], css colour var, dash)]."""
    pad_l, pad_r, pad_t, pad_b = 48, 14, 12, 40
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    n = len(series[0][1])
    top = ymax if ymax is not None else max(max(s[1]) for s in series) * 1.1
    sx = lambda i: pad_l + iw * (i / (n - 1))
    sy = lambda v: pad_t + ih - ih * (v / top)
    out = []
    for k in range(5):
        v = top * k / 4
        y = sy(v)
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{pad_l - 6}" y="{y + 3:.1f}" class="tick" text-anchor="end">{yfmt(v)}</text>')
    for i in range(n):
        out.append(f'<text x="{sx(i):.1f}" y="{pad_t + ih + 14}" class="tick" '
                   f'text-anchor="middle">+{i + 1}</text>')
    out.append(f'<text x="{pad_l + iw / 2:.1f}" y="{h - 6}" class="axis" '
               f'text-anchor="middle">{xlab}</text>')
    out.append(f'<text x="11" y="{pad_t + ih / 2:.1f}" class="axis" text-anchor="middle" '
               f'transform="rotate(-90 11 {pad_t + ih / 2:.1f})">{ylab}</text>')
    for name, ys, colour, dash in series:
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({colour})" '
                   f'stroke-width="2"{d}/>')
        for i, v in enumerate(ys):
            out.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="2.4" '
                       f'fill="var({colour})"/>')
    legend = "".join(
        f'<span><i style="background:var({c})"></i>{nm}</span>' for nm, _, c, _ in series)
    return _svg(w, h, "".join(out), label or ylab) + f'<div class="legend">{legend}</div>'


def skill_bars(rows, *, w=520, h=200, label=""):
    """rows: [(label, fraction)] diverging around zero."""
    pad_l, pad_r, pad_t, pad_b = 54, 60, 8, 8
    iw = w - pad_l - pad_r
    rh = (h - pad_t - pad_b) / len(rows)
    top = max(abs(v) for _, v in rows) * 1.15
    zero = pad_l + iw * (top / (2 * top))
    out = [f'<line x1="{zero:.1f}" x2="{zero:.1f}" y1="{pad_t}" y2="{h - pad_b}" class="axisline"/>']
    for i, (lab, v) in enumerate(rows):
        y = pad_t + i * rh + rh / 2
        bw = (iw / 2) * abs(v) / top
        x = zero if v >= 0 else zero - bw
        colour = "--ok" if v >= 0 else "--alert"
        out.append(f'<rect x="{x:.1f}" y="{y - rh * 0.3:.1f}" width="{bw:.1f}" '
                   f'height="{rh * 0.6:.1f}" fill="var({colour})" rx="1.5"/>')
        out.append(f'<text x="{pad_l - 8}" y="{y + 3.5:.1f}" class="tick" text-anchor="end">{lab}</text>')
        tx = zero + bw + 6 if v >= 0 else zero - bw - 6
        anchor = "start" if v >= 0 else "end"
        out.append(f'<text x="{tx:.1f}" y="{y + 3.5:.1f}" class="val" text-anchor="{anchor}" '
                   f'fill="var({colour})">{"+" if v >= 0 else "-"}{abs(v) * 100:.1f}%</text>')
    return _svg(w, h, "".join(out), label)


def hbars(rows, *, w=520, h=170, label=""):
    """rows: [(label, sublabel, value%, note)] growing from zero."""
    pad_l, pad_r, pad_t = 150, 92, 6
    iw = w - pad_l - pad_r
    rh = (h - pad_t * 2) / len(rows)
    top = max(r[2] for r in rows) * 1.05 or 1
    out = []
    for i, (lab, sub, v, note) in enumerate(rows):
        y = pad_t + i * rh + rh / 2
        bw = iw * v / top
        out.append(f'<rect x="{pad_l}" y="{y - rh * 0.22:.1f}" width="{iw}" height="{rh * 0.44:.1f}" '
                   f'fill="var(--soft)" rx="1.5"/>')
        out.append(f'<rect x="{pad_l}" y="{y - rh * 0.22:.1f}" width="{max(bw, 0.8):.1f}" '
                   f'height="{rh * 0.44:.1f}" fill="var(--ok)" rx="1.5"/>')
        out.append(f'<text x="{pad_l - 10}" y="{y - 1:.1f}" class="lab" text-anchor="end">{lab}</text>')
        out.append(f'<text x="{pad_l - 10}" y="{y + 11:.1f}" class="tick" text-anchor="end">{sub}</text>')
        out.append(f'<text x="{pad_l + iw + 8}" y="{y - 1:.1f}" class="val" fill="var(--ok)">{v:.1f}%</text>')
        out.append(f'<text x="{pad_l + iw + 8}" y="{y + 11:.1f}" class="tick">{note}</text>')
    return _svg(w, h, "".join(out), label)


SPLIT_NAME = {"train": "train", "val": "validate", "test": "test"}
SPLIT_FILL = {"train": ("--soft", "1"), "val": ("--gold", "0.14"), "test": ("--teal", "0.14")}


def extent_chart(*, w=680, h=150, label=""):
    """Daily sea-ice extent over the record, with the chronological split shaded."""
    from datetime import date as _date

    rows = D["extent_series"][::2]
    pad_l, pad_r, pad_t, pad_b = 40, 10, 10, 22
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    d0 = _date.fromisoformat(D["extent_series"][0]["date"])
    d1 = _date.fromisoformat(D["extent_series"][-1]["date"])
    span = (d1 - d0).days or 1

    def sx(iso):
        return pad_l + iw * ((_date.fromisoformat(iso) - d0).days / span)

    top = 20e6

    def sy(v):
        return pad_t + ih - ih * (v / top)

    out = []
    for name, (a, b) in STORE["splits"].items():
        colour, op = SPLIT_FILL[name]
        out.append(f'<rect x="{sx(a):.1f}" y="{pad_t}" width="{sx(b) - sx(a):.1f}" height="{ih}" '
                   f'fill="var({colour})" opacity="{op}"/>')
        out.append(f'<text x="{(sx(a) + sx(b)) / 2:.1f}" y="{pad_t + 10}" class="tick" '
                   f'text-anchor="middle">{SPLIT_NAME[name]}</text>')
    for k in (0, 5e6, 10e6, 15e6, 20e6):
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{sy(k):.1f}" y2="{sy(k):.1f}" class="grid"/>')
        out.append(f'<text x="{pad_l - 6}" y="{sy(k) + 3:.1f}" class="tick" text-anchor="end">{k / 1e6:.0f}M</text>')
    for yr in (2021, 2022, 2023):
        out.append(f'<text x="{sx(f"{yr}-07-01"):.1f}" y="{h - 6}" class="tick" text-anchor="middle">{yr}</text>')
    pts = " ".join(f"{sx(r['date']):.1f},{sy(r['extent_km2']):.1f}" for r in rows)
    out.append(f'<polyline points="{pts}" fill="none" stroke="var(--accent)" stroke-width="1.6"/>')
    return _svg(w, h, "".join(out), label)


# -------------------------------------------------------------- screenshots --
def image_uri(name: str, width: int = 1500, crop=None) -> str:
    """A product screenshot as a compressed data URI, or '' if it is missing.
    `crop` is a (left, top, right, bottom) box in the source image's pixels."""
    path = SHOTS / name
    if not path.exists():
        return ""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if crop:
        img = img.crop(crop)
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- the pages --
def pages() -> list[str]:
    ov = OV
    ice_rmse = line_chart([
        ("POLARIS ConvLSTM", [r["rmse"] for r in SE["per_lead"]["model"]], "--accent", ""),
        ("Persistence", [r["rmse"] for r in SE["per_lead"]["persistence"]], "--ink3", "4 3"),
        ("Damped persistence", [r["rmse"] for r in SE["per_lead"]["damped_persistence"]], "--gold", "2 3"),
    ], h=190, ymax=0.1, ylab="RMSE", yfmt=lambda v: f"{v:.3f}",
        label="Sea-ice forecast error by lead day for the model and two baselines")
    ice_skill = skill_bars([(f"Day +{d}", SKILL[d]["skill_vs_persistence"]) for d in range(1, 8)],
                           h=170, label="Skill against persistence by lead day")
    drift_chart = line_chart([
        ("POLARIS hybrid (physics + GBM)", PL["hybrid"], "--teal", ""),
        ("Physics only", PL["physics"], "--warn", "2 3"),
        ("Persistence", PL["persistence"], "--ink3", "4 3"),
    ], ymax=36, ylab="Mean error, km", yfmt=lambda v: f"{v:.0f}",
        label="Iceberg position error growth by lead day")
    fuel_chart = hbars([
        (s.capitalize(), f"{int(SEV[s]['n_legs'])} legs, mean ice {round(SEV[s]['mean_clim_sic'] * 100)}%",
         SEV[s]["saved_pct_median"], f"best leg {SEV[s]['saved_pct_max']:.1f}%")
        for s in ("open water", "marginal ice", "moderate pack", "heavy pack")
    ], label="Median fuel saved per leg against a conventionally planned passage, by ice severity")

    alert_img = image_uri("console-alert.png")
    # The corridor panel after the diversion: one safest option, not two.
    # The corridor pane (an element screenshot): the rerouted card and the
    # Balanced card below it.
    rerouted_img = image_uri("console-rerouted.png", 520, crop=(0, 0, 527, 850))
    pair_img = image_uri("forecast-pair.png", 1600)
    berg_img = image_uri("berg-forecast.png", 900)
    s0, s7 = POST["series"][0], POST["series"][-1]
    berg_km = 2 * 6371.0088 * math.asin(math.sqrt(
        math.sin(math.radians(s7["lat"] - s0["lat"]) / 2) ** 2
        + math.cos(math.radians(s0["lat"])) * math.cos(math.radians(s7["lat"]))
        * math.sin(math.radians(s7["lon"] - s0["lon"]) / 2) ** 2))
    fd = D["forecast_demo"]
    pair_fig = (f'<figure class="shot shot--c"><img src="{pair_img}" alt="Observed sea ice beside the '
                f'four-day forecast for the same day"><figcaption>One forecast from the test period: '
                f'issued {int(fd["init_date"][8:])} Dec 2023, shown at day 4 (right) beside what the '
                f'satellites observed that day (left). Real NSIDC-0051 data and real model output.'
                f'</figcaption></figure>') if pair_img else ""
    berg_fig = (f'<figure class="shot"><img src="{berg_img}" alt="Seven-day forecast of iceberg '
                f'{POST["iceberg_id"]} with its 50% and 90% circles"><figcaption>Iceberg '
                f'{POST["iceberg_id"]}, forecast from its fix on {int(s0["date"][8:])} Aug 2023, '
                f'at day 7.</figcaption></figure>') if berg_img else ""
    corridor_img = (f'<img class="pair__img" src="{rerouted_img}" alt="The console corridor list '
                    f'after the diversion, with Safest (Rerouted) selected">') if rerouted_img else ""

    routes_haul = D["routes"]["weddell_haul"]
    access = json.loads((ROOT / "exports" / "ice_class_access.json").read_text(encoding="utf-8"))

    class_label = {"PC3": "PC3", "PC5": "PC5", "1A_SUPER": "1A Super", "1A": "1A"}
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    a_dates = list(access["dates"])
    n_stations = len(access["stations"])
    first = access["dates"][a_dates[0]]
    vessels = sorted(first, key=lambda name: -LIMITS[first[name]["ice_class"]])

    def access_rows():
        rows = []
        for name in vessels:
            cls = class_label.get(first[name]["ice_class"], first[name]["ice_class"])
            cells = "".join(f"<td class='n'>{access['dates'][d][name]['count']} of {n_stations}</td>"
                            for d in a_dates)
            rows.append(f"<tr><td>{name}</td><td>{cls}</td>{cells}</tr>")
        return "".join(rows)

    def _d(iso):
        y, m, dd = iso.split("-")
        return f"{int(dd)} {months[int(m) - 1]} {y}"

    access_head = "".join(f"<th class='n'>{_d(d)}</th>" for d in a_dates)

    def fx(key, d=0):
        return pct(N[key], d)

    p = []
    # ===================================================================== 1
    p.append(f"""
<header class="cover">
  <div class="cover__eyebrow">SIH 2026 · Problem Statement 59 · MoES / NCPOR</div>
  <h1 class="cover__title">POLARIS</h1>
  <p class="cover__sub">AI-enabled decision support for safe, fuel-efficient Antarctic voyages</p>
</header>
<blockquote class="brief">
  <span class="k">The problem statement</span>
  Develop an AI/ML-enabled decision support platform capable of forecasting
  Antarctic sea-ice concentration, predicting iceberg trajectories, and
  identifying safe and fuel-efficient navigation routes for research vessels
  using satellite, oceanographic and meteorological datasets.
</blockquote>
<p class="lead">POLARIS is a working web platform that does all four. It
  forecasts the sea ice for the next seven days, predicts where every tracked
  iceberg will drift with a circle for how sure it is, plans routes that
  respect each ship's ice class and costs them in fuel, time and risk, and
  then watches the voyage. When the forecast shows a berg or closing pack
  ahead, it alerts the navigator and offers a costed diversion. The navigator
  decides. It runs on real satellite, ocean and weather records from 2021 to
  2023, and every model is scored on data it never saw.</p>
<div class="tiles">
  <div class="tile"><span class="tile__k">1 · Sea-ice forecast</span>
    <b>{fx('ice_clim')}</b><span>lower error than the seasonal average. Beats
    "tomorrow looks like today" from day 2, by {fx('ice_d7', 1)} at day 7.</span></div>
  <div class="tile"><span class="tile__k">2 · Iceberg trajectories</span>
    <b>{fx('drift_gain_mob')}</b><span>smaller 7-day position error than
    persistence on moving bergs ({MOB['hybrid_fde_km']:.0f} km against
    {MOB['persistence_fde_km']:.0f} km). {fx('cov_mob')} of outcomes fall inside the stated 90% circle.</span></div>
  <div class="tile"><span class="tile__k">3 · Safe, fuel-efficient routes</span>
    <b>{FUEL['polaris_over_class_limit']} of {FUEL['n_routable']}</b><span>routes entered ice above
    the ship's limit (conventional plans: {FUEL['conventional_over_class_limit']}). Median
    {SEV['moderate pack']['saved_pct_median']:.1f}% fuel saved in moderate pack.</span></div>
  <div class="tile"><span class="tile__k">4 · Decision support</span>
    <b>Human in the loop</b><span>No reroute without the navigator's approval.
    Every check, proposal and decision is logged with time, position and route version.</span></div>
</div>
<div class="dgrid">
  <div><span class="k">Satellite</span><b>NSIDC-0051 sea ice, BYU/NIC iceberg tracks</b></div>
  <div><span class="k">Oceanographic</span><b>ORAS5 ocean currents</b></div>
  <div><span class="k">Meteorological</span><b>ERA5 wind, temperature, pressure</b></div>
  <div><span class="k">Period</span><b>{STORE['start'][:4]}-{STORE['end'][:4]}, {STORE['n_days']:,} days</b></div>
</div>
<div class="try">
  <span class="k">See it yourself</span>
  <p>Run <span class="mono">python -m scripts.serve</span>, then open
    <span class="mono">http://127.0.0.1:8000</span> for the site and
    <span class="mono">/console.html</span> for the console. Plan Lyttelton to
    Dumont d'Urville on 15 Dec 2023 with the PC5 resupply vessel: the voyage
    monitor flags iceberg B09B, offers a costed Divert, and the approved
    diversion becomes the single "Safest (Rerouted)" route.</p>
</div>
<div class="toc">
  <div><b>1</b> The problem <b>2</b> What POLARIS does <b>3</b> What makes it different
    <b>4</b> How it works inside</div>
  <div><b>5-7</b> Results: sea ice, icebergs, routes and decisions
    <b>8</b> Impact <b>9</b> Feasibility and viability <b>10</b> Data and references
    <b>11</b> The route checks</div>
</div>
""")
    # ===================================================================== 2
    p.append(f"""
<h2><span class="n">1</span>Why Antarctic voyages need forecasts, not just charts</h2>
<p>Antarctica is supplied by ship. Research stations, including India's
  Maitri and Bharati, depend on a few resupply voyages each summer, and
  expedition cruises carried 122,072 visitors on 72 vessels in the 2023-24
  season. The sea those ships cross changes faster than any chart.</p>
<div class="cols">
  <div class="card"><h4>The ice keeps moving</h4><p>Between February and
    September 2023 the pack grew from {D['hemisphere']['fields']['february_minimum']['extent_km2'] / 1e6:.2f}
    to {D['hemisphere']['fields']['september_maximum']['extent_km2'] / 1e6:.2f} million km²
    on our grid, and 2023 set record lows. A route open when a ship leaves
    port can be closed when it arrives.</p></div>
  <div class="card"><h4>Icebergs drift, or block</h4><p>Some tracked bergs
    travel thousands of kilometres ({BERGS['summary'][0]['iceberg_id']}:
    {BERGS['summary'][0]['path_length_km']:,.0f} km observed). Others ground
    and block a bay for years, as B09B did at Commonwealth Bay.</p></div>
  <div class="card"><h4>Every ship has a limit</h4><p>A light 1A hull should
    stay out of ice above about {LIMITS['1A'] * 100:.0f}% concentration; a PC3
    icebreaker can work in {LIMITS['PC3'] * 100:.0f}%. The same route can be
    safe for one ship and closed to another.</p></div>
  <div class="card"><h4>Mistakes are costly</h4><p>In December 2013 the
    <i>Akademik Shokalskiy</i> was beset in Commonwealth Bay. 52 people were
    airlifted out, a rescue ship was beset too, and the rescue was estimated
    at A$1.8 to 2.4 million.</p></div>
</div>
<figure class="fig"><figcaption>The observed record: daily Antarctic sea-ice extent, 2021 to 2023, NSIDC-0051 on our grid</figcaption>{extent_chart(label="Daily Antarctic sea-ice extent 2021 to 2023 with the train, validation and test periods shaded")}</figure>
<p class="callout"><b>The core problem.</b> A navigator must decide today for
  conditions days ahead: where the ice will be when the ship gets there, where
  each berg will have drifted, and which route this particular ship can sail
  at the lowest fuel and risk. Most tools in use describe the present.</p>
<h3>What the problem statement asks, and where POLARIS answers it</h3>
<table class="t">
  <thead><tr><th>The ask</th><th>How POLARIS does it</th><th>Proof</th></tr></thead>
  <tbody>
    <tr><td>Forecast Antarctic sea-ice concentration</td><td>A ConvLSTM deep-learning ensemble forecasts the whole Southern Ocean seven days ahead on the 25 km satellite grid.</td><td>Section 5</td></tr>
    <tr><td>Predict iceberg trajectories</td><td>Wind and ocean drag physics, corrected by gradient boosting, moves every tracked berg forward, with 50% and 90% confidence circles.</td><td>Section 6</td></tr>
    <tr><td>Safe and fuel-efficient routes for research vessels</td><td>Ice-class-aware route search costs every option in fuel, time and risk, checks it against the ice at the hour the ship arrives, and refuses routes the hull cannot sail.</td><td>Section 7</td></tr>
    <tr><td>A decision support platform</td><td>A live console and voyage monitor: alerts before the hazard, a costed Divert or Continue, human approval, and a full log.</td><td>Sections 2, 7</td></tr>
    <tr><td>Satellite, oceanographic and meteorological data</td><td>NSIDC-0051 sea ice and BYU/NIC iceberg tracks; ORAS5 ocean currents; ERA5 wind, temperature and pressure.</td><td>Section 10</td></tr>
  </tbody>
</table>
""")
    # ===================================================================== 3
    p.append(f"""
<h2><span class="n">2</span>What POLARIS does</h2>
<p>POLARIS has two faces: a live operations console that plans and monitors
  a voyage, and a public site that explains the system and shows its evidence.
  Both run on the same forecasts.</p>
{f'<figure class="shot"><img src="{alert_img}" alt="The POLARIS console with a hazard alert for iceberg B09B, offering Divert or Continue"><figcaption>The console, Lyttelton to Dumont d’Urville on 15 Dec 2023 with a PC5 vessel. The voyage monitor has found iceberg B09B’s forecast position crossing the route’s safety zone 3 days 10 hours ahead, holds the passage clock, and offers a costed Divert or Continue.</figcaption></figure>' if alert_img else ''}
<h3>A voyage in five steps</h3>
<ol class="steps">
  <li><b>Choose.</b> A ship (four modelled ice classes, or add your own), one of 6 gateway ports, one of 14 stations, and a date.</li>
  <li><b>Assess.</b> Three routes (Safety first, Balanced, Speed first) are checked against the forecast ice at the hour the ship reaches each stretch, and against the hull's limit.</li>
  <li><b>Alert.</b> The voyage monitor re-checks the route ahead every 6 simulated hours with a daily re-issued forecast. A berg or closing pack that will cross the route raises an alert, with how close and how soon.</li>
  <li><b>Compare.</b> A diversion is planned from the ship's position and costed in distance, fuel, CO₂ and time before it is offered.</li>
  <li><b>Decide.</b> The navigator approves or declines. An approved diversion becomes the one "Safest (Rerouted)" option, and monitoring carries on.</li>
</ol>
<div class="cols cols--3">
  <div class="card"><h4>Seven-day sea-ice forecast</h4><p>Daily maps for the whole Southern Ocean and, on every leg of a route, the chance that the ice there is above the hull's limit.</p></div>
  <div class="card"><h4>Iceberg drift forecast</h4><p>Every tracked berg, day by day, with confidence circles, and grounded bergs told apart from drifting ones.</p></div>
  <div class="card"><h4>Entrapment check</h4><p>Warns when a ship sits in pack with little open water left to withdraw through, the pattern behind the 2013 besetment.</p></div>
</div>
""")
    # ===================================================================== 4
    marks = {"y": "<span class='mk y'>●</span>", "p": "<span class='mk p'>◐</span>",
             "n": "<span class='mk n'>○</span>"}
    matrix = [
        ("Current sea-ice state", "yyn p y y"),
        ("Multi-day sea-ice concentration forecast", "nnn p p y"),
        ("Iceberg positions", "pyn n p p"),
        ("Iceberg trajectory prediction", "nnn p n y"),
        ("Grounded vs drifting berg classification", "nnn n n y"),
        ("Ice-class-aware route optimisation", "nnn n p y"),
        ("Forward-projected route risk", "nnn n n y"),
        ("Calibrated uncertainty on the forecast", "nnn y n y"),
        ("Traceable, auditable recommendation", "pnn n n y"),
        ("Counterfactual replay of past voyages", "nnp n n y"),
    ]
    mrows = "".join(
        "<tr><td>" + cap + "</td>" + "".join(
            f"<td class='c{' us' if i == 5 else ''}'>{marks[c]}</td>"
            for i, c in enumerate(code.replace(" ", ""))) + "</tr>"
        for cap, code in matrix)
    p.append(f"""
<h2><span class="n">3</span>What makes POLARIS different</h2>
<p>Good technology already exists: ice charts, satellite imagery, AIS ship
  tracking, weather and ocean models, and polar route-planning platforms. Each
  solves a piece, and most describe the present. POLARIS joins them and looks
  forward, to the hour the ship will be there.</p>
<table class="t t--matrix">
  <thead><tr><th>Capability</th><th>Ice charts</th><th>Satellite</th><th>AIS</th><th>NWP / ocean models</th><th>Route platforms</th><th class="us">POLARIS</th></tr></thead>
  <tbody>{mrows}</tbody>
</table>
<p class="key">● core capability &nbsp; ◐ partial or indirect &nbsp; ○ not addressed. POLARIS
  marks itself partial on one row: it uses tracked berg positions rather than
  detecting bergs itself. Its uncertainty is scored where a navigator reads it:
  the berg circles, and the chance of ice above the hull's limit.</p>
<div class="cols">
  <div class="card"><h4>1. It answers for the arrival time</h4><p>Routes are judged against the forecast ice at the hour the ship reaches each stretch, not the day the plan is made.</p></div>
  <div class="card"><h4>2. It knows the ship</h4><p>Each ice class has a concentration limit and its own speed and fuel curve. In September pack a PC3 icebreaker can reach 14 of 14 stations, a light 1A hull only 1.</p></div>
  <div class="card"><h4>3. Uncertainty that means what it says</h4><p>Berg circles are calibrated on held-out tracks: {fx('cov_mob')} of moving-berg outcomes land inside the stated 90% circle. The chance of ice above a hull's limit held to within {IR_GAP} points over the test half-year.</p></div>
  <div class="card"><h4>4. Grounded bergs are treated as grounded</h4><p>A two-state model learned from the tracks switches the drift physics off for pinned bergs. Their error falls to 2.27 km, against 3.87 km for persistence.</p></div>
  <div class="card"><h4>5. It says no when the answer is no</h4><p>A route the hull cannot legally sail is refused, with the blocking concentration, instead of being drawn. {FUEL['n_refused']} of {FUEL['n_cases']} study cases had no legal route, and POLARIS said so.</p></div>
  <div class="card"><h4>6. The human decides, on the record</h4><p>Nothing changes course without approval. Every check, proposal and decision is logged, and past voyages can be replayed on the real ice.</p></div>
</div>
""")
    # ===================================================================== 5
    prof = PROFILES
    p.append(f"""
<h2><span class="n">4</span>How it works inside</h2>
<div class="arch">
  <div class="arch__row"><span class="arch__k">Data</span><span class="chip real">NSIDC-0051 sea ice</span><span class="chip real">ERA5 weather</span><span class="chip real">ORAS5 currents</span><span class="chip real">BYU/NIC berg tracks</span><span class="chip stand">MEOP profiles (stand-in)</span></div>
  <div class="arch__row"><span class="arch__k">One grid</span><span class="chip">EPSG:3412 polar stereographic</span><span class="chip">332 × 316 cells, 25 km, daily</span><span class="chip">land and navigability masks</span></div>
  <div class="arch__row"><span class="arch__k">Models</span><span class="chip model">Sea-ice ConvLSTM ensemble</span><span class="chip model">Hybrid iceberg drift</span><span class="chip model">Grounding model (HMM)</span><span class="chip model">Particle filter + conformal circles</span><span class="chip model">Calibrated ice-limit chance</span><span class="chip model">Entrapment check</span></div>
  <div class="arch__row"><span class="arch__k">Decisions</span><span class="chip">Ice-class-aware A* routing</span><span class="chip">Conflicts in space and time</span><span class="chip">Polar Code RIO</span><span class="chip">Way back to open sea</span><span class="chip">Berg stress test</span><span class="chip">Voyage engine, human approval</span></div>
  <div class="arch__row"><span class="arch__k">Interfaces</span><span class="chip">Operations console</span><span class="chip">REST API</span><span class="chip">Public site</span></div>
</div>
<div class="cols">
  <div class="card"><h4>Sea-ice forecast</h4><p>Seven days of past ice and ERA5 weather in, seven days of forecast out, on the full grid. Two ConvLSTM layers (72,359 parameters) predict the <i>change</i> from today's map; in a design test this cut RMSE from 0.0707 to 0.0651 against predicting the value directly. Three seeds form the ensemble. A full-grid seven-day forecast from all three takes under 4 seconds on a laptop CPU.</p></div>
  <div class="card"><h4>Iceberg drift</h4><p>A closed-form balance of air and water drag moves each berg: a large tabular berg takes about 1.6% of the wind and 98.4% of the water velocity, so the ORAS5 current, averaged over the keel depth, drives it. Gradient boosting learns what the physics misses. A two-state hidden Markov model gates the physics off for grounded bergs.</p></div>
  <div class="card"><h4>Uncertainty</h4><p>A {POST['n_particles']}-particle filter carries the drift model's own measured error forward, so the circles grow between sightings and shrink when a berg is seen again. Conformal calibration, fitted per regime and per lead day on held-out tracks, widens a moving berg's 90% circle to hold about 90% of real outcomes; a grounded berg's circle, which already holds more, is never shrunk.</p></div>
  <div class="card"><h4>Routing and the voyage engine</h4><p>A* searches a cost grid of ice risk, fuel and time. A long way back to the open sea is priced as risk. The weights set the priority: Safety first {prof['SAFETY_FIRST']['risk']:.0%} / {prof['SAFETY_FIRST']['fuel']:.0%} / {prof['SAFETY_FIRST']['time']:.0%}, Balanced {prof['BALANCED']['risk']:.0%} / {prof['BALANCED']['fuel']:.0%} / {prof['BALANCED']['time']:.0%}, Speed first {prof['SPEED_FIRST']['risk']:.0%} / {prof['SPEED_FIRST']['fuel']:.0%} / {prof['SPEED_FIRST']['time']:.0%} (risk / fuel / time). Cells above the hull's limit are blocked, and bergs enter as a probability of occupancy. The engine re-checks the remaining route at arrival times and plans any diversion as the safest route, clear of every berg's safety zone.</p></div>
</div>
<div class="nums">
  <div><b>332 × 316</b><span>grid cells, 25 km</span></div>
  <div><b>72,359</b><span>sea-ice model parameters</span></div>
  <div><b>under 4 s</b><span>full-grid 7-day forecast, laptop CPU</span></div>
  <div><b>{POST['n_particles']}</b><span>particles per iceberg</span></div>
  <div><b>6 h</b><span>between route checks</span></div>
</div>
<p class="callout"><b>Built to be checked.</b> Training uses 2021-2022, validation
  January to June 2023, testing July to December 2023: a chronological split,
  so no future day leaks into training. Python, PyTorch, scikit-learn and
  FastAPI on the back end; plain JavaScript and Canvas in the browser.
  <span class="mono">python -m scripts.train_all</span> retrains every model and
  more than 550 automated tests guard the behaviour described here.</p>
""")
    # ===================================================================== 6
    rows = []
    names = {"model": "POLARIS ConvLSTM ensemble", "persistence": "Persistence (tomorrow = today)",
             "damped_persistence": "Damped persistence", "climatology": "Seasonal average (climatology)"}
    for k in ("model", "persistence", "damped_persistence", "climatology"):
        r = ov[k]
        rows.append(f"<tr{' class=ours' if k == 'model' else ''}><td>{names[k]}</td>"
                    f"<td class='n'>{r['rmse']:.4f}</td><td class='n'>{r['mae']:.4f}</td>"
                    f"<td class='n'>{r['edge_f1'] * 100:.1f}%</td>"
                    f"<td class='n'>{r['iiee_km2'] / 1e6:.2f}M</td></tr>")
    p.append(f"""
<h2><span class="n">5</span>Results: forecasting sea-ice concentration</h2>
<p>Scored on {SE['n_test_windows']} seven-day forecasts from July to December 2023,
  over the full grid, against the three standard baselines. Lower error is better.</p>
<table class="t">
  <thead><tr><th>Forecast</th><th class="n">RMSE</th><th class="n">MAE</th><th class="n">Ice-edge F1</th><th class="n">Ice-edge error, km²</th></tr></thead>
  <tbody>{''.join(rows)}</tbody>
</table>
<div class="cols">
  <figure class="fig"><figcaption>Error by lead day</figcaption>{ice_rmse}</figure>
  <figure class="fig"><figcaption>Skill against persistence, by lead day</figcaption>{ice_skill}</figure>
</div>
<div class="cols">
  <div class="card"><h4>What it means</h4><p>The forecast has {fx('ice_clim')} lower error than the seasonal average and {fx('ice_damped', 1)} lower than damped persistence. Against plain persistence it is {abs(N['ice_d1']) * 100:.1f}% worse on day 1, better from day 2, and {fx('ice_d7', 1)} better by day 7. Voyage decisions are made days ahead, where its lead grows.</p></div>
  <div class="card"><h4>Where it does not win</h4><p>Sea ice barely changes overnight, so "tomorrow looks like today" is hard to beat at 24 hours. Over all lead days the model wins on RMSE ({fx('ice_pers_all', 1)}), which weighs large misses. Persistence wins on MAE ({ov['persistence']['mae']:.4f} against {ov['model']['mae']:.4f}), being exact wherever the ice has not changed, and is close on both ice-edge measures. We report this rather than hide it.</p></div>
</div>
{pair_fig}
<p class="note">The three-seed ensemble spread grows with lead day as it should
  ({SE['ensemble_spread_by_lead'][0]:.4f} to {SE['ensemble_spread_by_lead'][-1]:.4f}),
  but it is nine to ten times smaller than the real error, so the entrapment
  check widens it by that measured ratio before using it.</p>
""")
    # ===================================================================== 7
    drows = [
        ("POLARIS hybrid (physics + GBM)", DM["test_ade_km"], DM["test_fde_km"], MOB["hybrid_ade_km"], MOB["hybrid_fde_km"], True),
        ("Hybrid with a small neural net (comparison)", DM["mlp_comparison"]["ade_km"], DM["mlp_comparison"]["fde_km"], DM["mlp_comparison"]["ade_km_mobile"], DM["mlp_comparison"]["fde_km_mobile"], False),
        ("Physics only", DM["physics_ade_km"], DM["physics_fde_km"], MOB["physics_ade_km"], MOB["physics_fde_km"], False),
        ("Persistence (keep last velocity)", DM["persistence_ade_km"], DM["persistence_fde_km"], MOB["persistence_ade_km"], MOB["persistence_fde_km"], False),
    ]
    dtab = "".join(
        f"<tr{' class=ours' if o else ''}><td>{nm}</td><td class='n'>{a:.2f}</td><td class='n'>{f:.2f}</td>"
        f"<td class='n'>{am:.2f}</td><td class='n'>{fm:.2f}</td></tr>" for nm, a, f, am, fm, o in drows)
    top3 = ", ".join(f"{r['feature']} {r['importance_rmse_increase']:.3f}" for r in IMP[:3])
    p.append(f"""
<h2><span class="n">6</span>Results: predicting iceberg trajectories</h2>
<p>Scored on {DM['n_test_windows']} held-out seven-day windows from July to December 2023:
  {MOB['n_windows']} where the berg moved more than 5 km and {DM['n_grounded_windows']} where it was
  grounded. ADE is the average position error along the week; FDE is the error at day 7.</p>
<table class="t">
  <thead><tr><th>Method</th><th class="n">ADE km</th><th class="n">FDE km</th><th class="n">ADE, moving bergs</th><th class="n">FDE, moving bergs</th></tr></thead>
  <tbody>{dtab}</tbody>
</table>
<div class="cols">
  <figure class="fig"><figcaption>Position error by lead day, all windows</figcaption>{drift_chart}</figure>
  <div class="stack">
    <div class="card"><h4>What it means</h4><p>On moving bergs the day-7 error is {MOB['hybrid_fde_km']:.1f} km, {fx('drift_gain_mob')} smaller than persistence and {fx('drift_gain_phys_mob')} smaller than physics alone. It beats persistence at every lead day, by {fx('drift_d1')} at day 1 and {fx('drift_d7')} at day 7. The physics terms lead the feature importances ({top3}), so machine learning corrects the physics rather than replacing it.</p></div>
    <div class="card"><h4>How sure it is</h4><p>At the 90% level, the conformal correction widens moving-berg circles, taking coverage from {fx('cov_mob_raw', 1)} to {fx('cov_mob', 1)}. Grounded-berg circles already cover {fx('cov_gr_raw', 1)} and are kept as the filter draws them, never shrunk. The mean 90% circle grows from {SHARP[1]['mean_r90_km']:.0f} km at day 1 to {SHARP[7]['mean_r90_km']:.0f} km at day 7, in place of a fixed 60 km disc. Moving-berg coverage stays slightly under nominal because rare large misses exist; we state it.</p></div>
  </div>
</div>
<div class="cols">
  {berg_fig}
  <div class="card"><h4>Reading the figure</h4><p>The dotted line is the berg's observed track up to its last fix. From there the forecast moves it about {berg_km:.0f} km over the week. The inner circle is where it is 50% likely to be ({s0['r50_km']:.0f} km at the fix, {s7['r50_km']:.0f} km by day 7), the outer circle 90% ({s0['r90_km']:.0f} to {s7['r90_km']:.0f} km). The route planner and the voyage alerts work with these circles, not with a single dot, and a new sighting shrinks them again.</p></div>
</div>
""")
    # ===================================================================== 8
    p.append(f"""
<h2><span class="n">7</span>Results: safe, fuel-efficient routes and decisions</h2>
<p><b>The fuel study.</b> Four station approaches and one long open-sea haul, every
  month of 2023, for three ship classes (PC3, PC5, 1A): {FUEL['n_cases']} cases. Each is planned two ways, once on the seasonal average
  (how a voyage is planned without a forecast) and once by POLARIS on the day's
  ice, and both are sailed through the ice that actually occurred. Fuel comes
  from ship curves calibrated to published consumption of real reference ships
  (RSV Nuyina, S.A. Agulhas II, M/S Expedition).</p>
<div class="cols">
  <figure class="fig"><figcaption>Median fuel saved per approach leg, by how much ice the conventional route met</figcaption>{fuel_chart}<p class="note">The {N_SEV_LEGS} approach legs the conventional route sailed within the ship's limit. The {FUEL['conventional_over_class_limit']} where it broke the limit count as the safety result, not as savings.</p></figure>
  <div class="stack">
    <div class="card"><h4>Safe</h4><p><b class="big">{FUEL['polaris_over_class_limit']} of {FUEL['n_routable']}</b> POLARIS routes entered ice above the ship's limit. The conventionally planned route did so in {FUEL['conventional_over_class_limit']} cases. In {FUEL['n_refused']} cases no legal route existed for that hull, and POLARIS said so instead of drawing one.</p></div>
    <div class="card"><h4>Fuel-efficient where there is ice</h4><p>In open water there is nothing to route around and the median saving is zero. Where the conventional route met moderate pack the median saving was {SEV['moderate pack']['saved_pct_median']:.1f}%, and the best single leg saved {BEST_LEG:.0f}%. Ice legs are a small share of a whole round trip, so the round-trip saving is at most {RT_WORST:.1f}% in the worst ice month, and under {math.ceil(RT_TYPICAL)}% in a typical one.</p></div>
  </div>
</div>
<h3>Which ship can reach which station</h3>
<table class="t t--tight"><thead><tr><th>Vessel</th><th>Class</th>{access_head}</tr></thead><tbody>{access_rows()}</tbody></table>
<p class="note">Stations reachable from at least one gateway port with a corridor inside the hull's limit, on the one-day forecast.</p>
<div class="card pair">
  <div class="pair__txt">
    <h4>Decision support in action</h4>
    <p>Lyttelton to Dumont d'Urville, 15 Dec 2023, PC5 vessel. The voyage monitor finds iceberg B09B (102 km across) forecast to pass 98 km from the route, inside its 108 km safety zone (its size, its 90% uncertainty of 27 km, and a 30 km standoff). The passage clock holds and the navigator gets two costed choices.</p>
    <p><b>Divert</b> costs +20 km, +0.5 t of fuel (+1.6 t of CO₂) and +42 minutes. The new route passes B09B 123 km off and replaces the old one as the single "Safest (Rerouted)" option, shown on the right above the other corridors, which are unchanged. <b>Continue</b> keeps the route and records the decision.</p>
    <p>Every check, alert, proposal and decision is written to the voyage log with its time, position and route version, so the choice can be reviewed later.</p>
  </div>
  {corridor_img}
</div>
""")
    # ===================================================================== 9
    p.append(f"""
<h2><span class="n">8</span>Impact and benefits</h2>
<div class="cols cols--3">
  <div class="card"><h4>Safety</h4><p>Warnings come in time: replayed over {BT['sailed']} passages of July to December 2023, the monitor alerted {_all_or(BT_ICE)} occurrences of ice above the hull's limit before they came, a median {BT_ICE['median_lead_hours']:.0f} hours ahead, and {'every berg' if BT_BERG['detected'] == BT_BERG['hazards'] else f"{BT_BERG['detected']} of {BT_BERG['hazards']} bergs"} that came within its standoff.</p></div>
  <div class="card"><h4>Fuel and emissions</h4><p>Less fuel where ice has to be crossed. Each tonne of marine gas oil burned emits about 3.2 t of CO₂, so fuel saved in the ice is emissions avoided in the most sensitive waters on Earth.</p></div>
  <div class="card"><h4>Time and missions</h4><p>Fewer blocked approaches and wasted ship days. Planners can see which ship can reach which station in which month before committing a season's schedule.</p></div>
</div>
<p><b>Who uses it.</b> About 30 national Antarctic programmes, including India's
  through NCPOR; station resupply and research expeditions; ice-class shipping
  operators planning to the IMO Polar Code; expedition cruise operators (72
  vessels in 2023-24); and insurers who price voyage risk. POLARIS supports ice
  analysts and bridge systems rather than replacing them.</p>
<h2><span class="n">9</span>Feasibility and viability</h2>
<div class="cols">
  <div class="card"><h4>Technically feasible today</h4><p>It runs end to end on open datasets and an ordinary laptop, without a GPU: the sea-ice model has 72,359 parameters and forecasts the full grid for seven days in under 4 seconds, and on the demonstration dates every one of the {TM['requests']} port-to-station passages was planned and checked in under {math.ceil(TM['max_seconds'] * 10) / 10:.1f} seconds. The code is covered by more than 550 automated tests.</p></div>
  <div class="card"><h4>A clear path to live use</h4><p>A near-real-time path is built: NSIDC-0081 sea ice (a day behind) and ERA5T weather (five days behind) into a rolling store. Offline it gives exactly the archive's forecast for the same day; it has not yet run on the live feeds.</p></div>
  <div class="card"><h4>Commercially viable</h4><p>Four routes to market: planning software for national programmes; voyage risk for expedition operators, priced per vessel and season; an API and dashboards for logistics firms and insurers; and scenario and seasonal route analysis as a service.</p></div>
  <div class="card"><h4>Limits we state, and next steps</h4><p>The demonstration runs on archives (2021-2023). The seal-profile layer is a labelled stand-in. Vessels are modelled class profiles. Currents are a monthly climatology. Only one labelled besetment exists, so we report ice-state probabilities, not ship outcomes. Along planned routes, the chance of ice above the limit ran low. Next: live feeds, forecast winds, satellite berg detection, bathymetry, and trials with an operator.</p></div>
</div>
<div class="road">
  <div><span class="k">Now</span><b>Working demonstrator</b><span>Full pipeline on 2021-2023 archives, measured on held-out data.</span></div>
  <div><span class="k">Next</span><b>Live feeds</b><span>Near-real-time sea ice, forecast winds and current iceberg bulletins.</span></div>
  <div><span class="k">Then</span><b>Operator trial</b><span>A season beside a national programme's voyage planning, with sea-trial fuel data.</span></div>
</div>
<p class="callout"><b>The 2013 case, replayed.</b> Run over the real December 2013 ice
  with a model that never saw 2013, the entrapment check first warned on
  {SK['first_warning_date'][8:]} December as the ship moved into pack with little open water:
  {SK['days_of_warning']} days before it was beset. The besetment itself was triggered by
  a gale; our besetment probability marks the regime but cannot time that
  onset, while a wind-driven compaction index rose 56 times to peak on the day.
  POLARIS did not exist in 2013, and this is not a claim that the rescue would
  have been avoided.</p>
""")
    # ===================================================================== 10
    p.append(f"""
<h2><span class="n">10</span>Datasets and references</h2>
<table class="t t--tight">
  <thead><tr><th>Dataset</th><th>Kind</th><th>What POLARIS uses</th><th>Coverage</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td>NSIDC-0051 v2</td><td>Satellite, passive microwave</td><td>Daily sea-ice concentration: model target and routing ice</td><td>25 km, daily, {STORE['n_days']:,} days {STORE['start'][:4]}-{STORE['end'][:4]}; Nov 2013 to Jan 2014 replay</td><td>Real</td></tr>
    <tr><td>BYU/NIC Iceberg Database v8.0</td><td>Satellite-derived tracks</td><td>{BERGS['n_icebergs_total']} bergs, {BERGS['n_fixes_total']:,} observed positions</td><td>2021-2023</td><td>Real</td></tr>
    <tr><td>ERA5</td><td>Meteorological reanalysis</td><td>10 m wind, 2 m temperature, sea-level pressure</td><td>1.0°, daily 12 UTC, 2021-2023; 2013-14 replay</td><td>Real</td></tr>
    <tr><td>ORAS5</td><td>Oceanographic reanalysis</td><td>Currents averaged over keel depth; sea-ice drift for convergence</td><td>0.25° ORCA025, monthly, as a month-of-year climatology</td><td>Real</td></tr>
    <tr><td>MEOP-CTD</td><td>Seal-borne ocean profiles</td><td>Minor ocean-temperature correction layer</td><td>The real archive is 11.8 GB; a labelled stand-in is used by default</td><td>Stand-in</td></tr>
    <tr><td>Natural Earth</td><td>Cartography</td><td>Coastlines for maps only</td><td>1:110m</td><td>Real</td></tr>
  </tbody>
</table>
<ol class="refs">
  <li>DiGirolamo, N., Parkinson, C. L., Cavalieri, D. J., Gloersen, P., Zwally, H. J. (2022). Sea Ice Concentrations from Nimbus-7 SMMR and DMSP SSM/I-SSMIS Passive Microwave Data, Version 2 (NSIDC-0051). NASA NSIDC DAAC. doi:10.5067/MPYG15WAA4WX</li>
  <li>Budge, J. S., Long, D. G. (2018). A comprehensive database for Antarctic iceberg tracking using scatterometer data. IEEE JSTARS 11(2), 434-442. doi:10.1109/JSTARS.2017.2784186</li>
  <li>Hersbach, H. et al. (2020). The ERA5 global reanalysis. Q. J. R. Meteorol. Soc. 146, 1999-2049. doi:10.1002/qj.3803</li>
  <li>Zuo, H., Balmaseda, M. A., Tietsche, S., Mogensen, K., Mayer, M. (2019). The ECMWF operational ensemble reanalysis-analysis system for ocean and sea ice (ORAS5). Ocean Science 15, 779-808. doi:10.5194/os-15-779-2019</li>
  <li>Treasure, A. M. et al. (2017). Marine Mammals Exploring the Oceans Pole to Pole: a review of the MEOP consortium. Oceanography 30(2), 132-138. doi:10.5670/oceanog.2017.234</li>
  <li>Shi, X. et al. (2015). Convolutional LSTM network: a machine learning approach for precipitation nowcasting. Advances in Neural Information Processing Systems 28.</li>
  <li>Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics 29(5), 1189-1232.</li>
  <li>Gordon, N. J., Salmond, D. J., Smith, A. F. M. (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation. IEE Proceedings F 140(2), 107-113.</li>
  <li>Vovk, V., Gammerman, A., Shafer, G. (2005). Algorithmic Learning in a Random World. Springer. (Mondrian conformal prediction.)</li>
  <li>Hart, P. E., Nilsson, N. J., Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. IEEE Trans. Systems Science and Cybernetics 4(2), 100-107.</li>
  <li>Hibler, W. D. (1979). A dynamic thermodynamic sea ice model. J. Phys. Oceanogr. 9(4), 815-846.</li>
  <li>International Maritime Organization. International Code for Ships Operating in Polar Waters (Polar Code), in force 2017.</li>
  <li>International Maritime Organization (2016). MSC.1/Circ.1519, Guidance on methodologies for assessing operational capabilities and limitations in ice (POLARIS).</li>
  <li>IAATO (2024). Overview of Antarctic Tourism: 2023-24 season. ATCM 46, IP102.</li>
  <li>NSIDC (2023). Antarctic sea ice settles at record low. Arctic Sea Ice News and Analysis.</li>
  <li>Australian Antarctic Division, via ABC News (January 2014). Estimated cost of the Akademik Shokalskiy rescue.</li>
</ol>
<div class="gloss">
  <div><b>Sea-ice concentration</b> The share of a grid cell covered by ice, 0 to 100%.</div>
  <div><b>Persistence</b> The baseline that assumes tomorrow looks like today, or that a berg keeps its last velocity.</div>
  <div><b>RMSE, MAE</b> Average forecast error; RMSE weighs large misses more.</div>
  <div><b>Ice-edge F1, IIEE</b> How well the forecast places the 15% ice edge; IIEE is the area it gets wrong.</div>
  <div><b>Ice class</b> A ship's rated ability in ice: Polar Class PC3 and PC5, and the Finnish-Swedish 1A and 1A Super.</div>
  <div><b>Conformal calibration</b> An empirical correction that makes a stated confidence hold on data the model did not see.</div>
</div>
<p class="note">POLARIS is this project's name; the IMO's POLARIS risk-indexing
  method (MSC.1/Circ.1519) is a separate thing. The router's hard limits are
  simplified concentration limits per class. Beside them the console reports
  the IMO Risk Index Outcome of every route from the circular's Table 1.3,
  taking all ice as thick first-year ice: the forecast gives concentration,
  not ice type.</p>
""")
    # ===================================================================== 11
    esc = BT["by_kind"]["ESCAPE"]
    skill = IR["skill_vs_yes_no_range"]
    p.append(f"""
<h2><span class="n">11</span>The route checks: what each route is judged on</h2>
<p class="lead">Every route is read at the hour the ship reaches each leg, on the
  forecast issued for that hour. Four checks sit beside the hull's hard limit.
  None of them blocks a route; each is shown once, for the selected route, in the
  console's Assessment pane.</p>
<div class="cols">
  <div class="card"><h4>Way back to open sea</h4><p>For each forecast day, the
    steaming time from every cell back to water under 15% ice that is joined to the
    ocean, through ice this hull may enter, at its own speed in that ice. The router
    prices it: nothing within 6 hours, rising to 4 risk units at a day. The voyage
    monitor raises <b>ESCAPE CORRIDOR LOST</b> and proposes a replan when the way
    back closes before the final approach. In the backtest it alerted all
    {esc['hazards']} observed losses, a median {esc['median_lead_hours']:.0f} hours
    ahead, with {esc['false_alarms']} false alarms.</p></div>
  <div class="card"><h4>Ice above the hull's limit</h4><p>The chance that the ice is
    above this hull's rated limit where the ship will be, measured rather than
    assumed: how often the observed ice was above the limit, given the forecast
    concentration, lead day and month. Scored on the held-out second half of 2023,
    it beats a yes/no reading of the forecast by {pct(skill[0])} to {pct(skill[1])},
    and every stated chance held within {IR_GAP} points. The monitor alerted all
    {BT_ICE['hazards']} occurrences before they came, a median
    {BT_ICE['median_lead_hours']:.0f} hours ahead. Along planned routes it ran low:
    {BT['ice_risk']['expected_km_above']:,.0f} km expected above the limit,
    {BT['ice_risk']['observed_km_above']:,.0f} km observed.</p></div>
  <div class="card"><h4>Berg stress test</h4><p>The share of each drifting berg's
    particle cloud (500 particles from the drift model's own filter, widened by the
    verified correction) that comes within the berg's half-length plus a 30 km
    standoff of the ship, in space and time. Above 15% the monitor proposes a
    replan. Grounded bergs are held by their keep-out ring instead. It is a
    probability over the drift forecast, not a probability of collision.</p></div>
  <div class="card"><h4>Compare</h4><p>Three routes, Safest, Balanced and Fastest,
    weigh risk, fuel and time differently (70/20/10, 40/30/30, 20/20/60). Each card
    shows only what separates them: ETA, fuel saved and CO₂ saved against the
    conventional route planned on the seasonal average. The What-if panel plans the
    same corridor for another hull, or a departure up to three days either side,
    beside the one on screen, without changing it.</p></div>
</div>
<h3>One passage, checked: Rothera to Port Louis, PC5, 13 December 2023</h3>
<table class="t t--tight">
  <thead><tr><th>Route</th><th>ETA (UTC)</th><th class="n">Fuel saved</th><th class="n">CO₂ saved</th><th>Polar Code RIO</th><th>Way back</th><th>Ice above limit</th><th>Stress test</th></tr></thead>
  <tbody>
    <tr><td>Balanced (and Fastest), as planned</td><td>26 Dec 13:10</td><td class="n">9.8 t (3.7%)</td><td class="n">31.5 t</td><td>+21.6, normal</td><td>within 2 h 53</td><td>under 1% on every leg</td><td>under 1%</td></tr>
    <tr class="ours"><td>Safest (Rerouted), after the diversion</td><td>26 Dec 15:01</td><td class="n">8.6 t (3.3%)</td><td class="n">27.7 t</td><td>+22.4, normal (ahead)</td><td>within 2 h 25</td><td>under 1% on every leg</td><td>1% (A23A)</td></tr>
  </tbody>
</table>
<p class="callout"><b>What happened on the way.</b> The three routes left
  Rothera on the same corridor. At T+24 h, on the forecast re-issued that day, the
  monitor found berg D30B would pass 60 km from the route, inside its 74 km safety
  zone, 43 hours ahead. The proposed diversion cost +56 km, +1.2 t of fuel
  (+3.8 t of CO₂) and +1 h 51. Approved, it became the single Safest (Rerouted)
  route, and the ship reached Port Louis on it. This is the passage SIH Guide Tour
  Mode runs in the console.</p>
<p class="note">Fuel and CO₂ saved are against the conventional passage for the same
  hull and day: 8,098 km, 265.2 t of fuel, 850.3 t of CO₂. CO₂ is fuel × 3.206, the
  IMO factor for gas oil. Backtest: {BT['sailed']} passages sailed, July to December
  2023, each alert scored against the observed ice and berg tracks.</p>
""")
    return p


# ---------------------------------------------------------------------- css --
CSS = """
:root{
  --bg:#e9eef4;--paper:#ffffff;--ink:#0c1b2b;--ink2:#34485d;--ink3:#5f7386;
  --line:#d6dee8;--soft:#eef2f7;--accent:#0a5fb8;--teal:#0b7a6e;--warn:#a8480c;
  --ok:#0d7a4d;--alert:#b3312a;--gold:#946300;--chipbg:#f3f6fa;
  --f-disp:"Space Grotesk",ui-sans-serif,system-ui,sans-serif;
  --f-body:"Inter",ui-sans-serif,system-ui,sans-serif;
  --f-mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
  --fs:13.5px;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  color-scheme:dark;--bg:#05080e;--paper:#0b121d;--ink:#e8eef5;--ink2:#c1cfdd;--ink3:#8c9db0;
  --line:#1d2b3c;--soft:#101a28;--accent:#5aa9ff;--teal:#57d6c4;--warn:#ff9f5a;
  --ok:#4fd39a;--alert:#ff6b61;--gold:#f2c14e;--chipbg:#0f1826;}}
:root[data-theme="dark"]{
  color-scheme:dark;--bg:#05080e;--paper:#0b121d;--ink:#e8eef5;--ink2:#c1cfdd;--ink3:#8c9db0;
  --line:#1d2b3c;--soft:#101a28;--accent:#5aa9ff;--teal:#57d6c4;--warn:#ff9f5a;
  --ok:#4fd39a;--alert:#ff6b61;--gold:#f2c14e;--chipbg:#0f1826;}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:var(--fs)/1.55 var(--f-body);margin:0;
  padding-block:24px;padding-inline:16px}
.report{display:grid;grid-template-columns:minmax(0,1fr);gap:18px;justify-items:center}
.page{background:var(--paper);width:100%;min-width:0;max-width:210mm;padding:14mm 15mm 12mm;
  border:1px solid var(--line);position:relative;display:flex;flex-direction:column;gap:9px}
.page__foot{margin-top:auto;padding-top:8px;display:flex;justify-content:space-between;
  font:500 9.5px/1 var(--f-mono);letter-spacing:.08em;color:var(--ink3);text-transform:uppercase;
  border-top:1px solid var(--line)}
h1,h2,h3,h4{font-family:var(--f-disp);color:var(--ink);margin:0;text-wrap:balance}
h2{font-size:21px;font-weight:600;letter-spacing:-.01em;display:flex;gap:10px;align-items:baseline}
h2 .n{font:600 12px var(--f-mono);color:var(--accent);min-width:1.6em}
h3{font-size:14px;font-weight:600;margin-top:4px}
h4{font-size:12.5px;font-weight:600;margin-bottom:3px}
p{margin:0;color:var(--ink2);max-width:72ch}
p b,li b,td b{color:var(--ink)}
.mono{font-family:var(--f-mono);font-size:.9em}
.cover{display:grid;gap:6px;padding:14px 0 4px}
.cover__eyebrow{font:500 10.5px var(--f-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
.cover__title{font-size:64px;font-weight:700;letter-spacing:.04em;line-height:1}
.cover__sub{font-family:var(--f-disp);font-size:19px;color:var(--ink2);max-width:40ch}
.brief{margin:6px 0;padding:12px 16px;border-left:3px solid var(--accent);background:var(--soft);
  font-family:var(--f-disp);font-size:14.5px;line-height:1.45;color:var(--ink)}
.brief .k{display:block;font:500 9.5px var(--f-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--ink3);margin-bottom:4px}
.lead{font-size:14px;color:var(--ink)}
.tiles{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line)}
.tile{background:var(--paper);padding:11px 13px;display:grid;gap:3px;align-content:start}
.tile__k{font:500 9.5px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
.tile b{font-family:var(--f-disp);font-size:26px;line-height:1.1;color:var(--ink)}
.tile span:last-child{font-size:12px;color:var(--ink2)}
.toc{display:grid;gap:3px;font-size:11.5px;color:var(--ink3);border-top:1px solid var(--line);padding-top:8px}
.toc b{font:600 10.5px var(--f-mono);color:var(--accent);margin:0 3px 0 10px}
.toc b:first-child{margin-left:0}
.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
.cols--3{grid-template-columns:repeat(3,minmax(0,1fr))}
.stack{display:grid;gap:9px;align-content:start}
.card{border:1px solid var(--line);padding:9px 11px;background:var(--paper)}
.card p{font-size:12px}
.callout{padding:9px 12px;background:var(--soft);border-left:3px solid var(--teal);font-size:12.3px;max-width:none}
.note{font-size:11px;color:var(--ink3);max-width:none}
.key{font-size:11px;color:var(--ink3);max-width:none}
.big{font-family:var(--f-disp);font-size:17px}
.t{width:100%;border-collapse:collapse;font-size:11.8px}
.t th,.t td{padding:5px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.t thead th{font:500 9.5px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--ink3);border-bottom:1px solid var(--ink3)}
.t td.n,.t th.n{text-align:right;font-family:var(--f-mono);font-variant-numeric:tabular-nums}
.t tr.ours td{color:var(--teal);font-weight:600}
.t--tight td,.t--tight th{padding:4px 6px;font-size:11px}
.t--matrix td.c,.t--matrix th:not(:first-child){text-align:center}
.t--matrix td,.t--matrix th{padding:4px 6px}
.t--matrix .us{background:color-mix(in srgb,var(--teal) 9%,transparent)}
.mk{font-size:12px}.mk.y{color:var(--ok)}.mk.p{color:var(--gold)}.mk.n{color:var(--ink3)}
.steps{margin:0;padding-left:18px;display:grid;gap:3px;font-size:12.2px;color:var(--ink2)}
.shot{margin:2px 0;border:1px solid var(--line)}
.shot img{display:block;width:100%;height:auto}
.shot figcaption{font-size:11px;color:var(--ink3);padding:6px 9px;border-top:1px solid var(--line)}
.fig{margin:0;border:1px solid var(--line);padding:8px 10px}
.fig figcaption{font:500 9.5px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--ink3);margin-bottom:4px}
.chart{width:100%;height:auto;display:block}
.chart .grid{stroke:var(--line);stroke-width:1}
.chart .axisline{stroke:var(--ink3);stroke-width:1}
.chart .tick{fill:var(--ink3);font:10px var(--f-mono)}
.chart .axis{fill:var(--ink3);font:9.5px var(--f-mono);letter-spacing:.06em}
.chart .lab{fill:var(--ink);font:600 11.5px var(--f-body)}
.chart .val{font:600 11px var(--f-mono)}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font:10px var(--f-mono);color:var(--ink3);margin-top:3px}
.legend span{display:inline-flex;align-items:center;gap:5px}
.legend i{width:12px;height:2px;display:inline-block}
.arch{display:grid;gap:1px;background:var(--line);border:1px solid var(--line)}
.arch__row{display:flex;flex-wrap:wrap;gap:5px;align-items:center;background:var(--paper);padding:7px 9px}
.arch__k{font:600 9.5px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent);width:84px}
.chip{font:500 10.5px var(--f-mono);padding:3px 7px;border:1px solid var(--line);background:var(--chipbg);color:var(--ink)}
.chip.real{border-color:color-mix(in srgb,var(--accent) 45%,var(--line))}
.chip.model{border-color:color-mix(in srgb,var(--teal) 50%,var(--line))}
.chip.stand{border-color:color-mix(in srgb,var(--warn) 50%,var(--line));color:var(--warn)}
.shot--c{width:80%;margin-left:auto;margin-right:auto}
.try{border:1px dashed var(--line);padding:8px 12px;display:grid;gap:3px}
.try .k{font:500 9.5px var(--f-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--teal)}
.try p{font-size:12px;max-width:none}
.nums{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line)}
.nums div{background:var(--paper);padding:7px 9px;display:grid;gap:1px}
.nums b{font-family:var(--f-disp);font-size:17px;color:var(--ink)}
.nums span{font-size:10.5px;color:var(--ink3)}
.pair{display:grid;grid-template-columns:minmax(0,1fr) 180px;gap:14px;align-items:start}
.pair__txt{display:grid;gap:6px;align-content:start}
.pair__img{width:180px;height:auto;border:1px solid var(--line);display:block}
.dgrid{display:grid;grid-template-columns:1.5fr 1fr 1.3fr 1fr;gap:1px;background:var(--line);border:1px solid var(--line)}
.dgrid div{background:var(--paper);padding:7px 10px;display:grid;gap:2px;align-content:start}
.dgrid .k{font:500 9.5px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
.dgrid b{font-size:12px;font-weight:500;color:var(--ink)}
.road{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line)}
.road div{background:var(--paper);padding:8px 10px;display:grid;gap:2px;align-content:start}
.road .k{font:600 9.5px var(--f-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
.road b{font-family:var(--f-disp);font-size:13px;color:var(--ink)}
.road span:last-child{font-size:11px;color:var(--ink2)}
.refs{margin:0;padding-left:18px;display:grid;gap:2px;font-size:10.2px;color:var(--ink2)}
.gloss{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:3px 12px;font-size:10.5px;color:var(--ink2);border-top:1px solid var(--line);padding-top:6px}
.gloss b{color:var(--ink);margin-right:4px}
@media (max-width:760px){
  .page{padding:20px 16px}
  .cols,.cols--3,.tiles,.gloss,.road{grid-template-columns:minmax(0,1fr)}
  .nums,.dgrid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .pair__img{width:100%;max-width:320px}
  .pair{grid-template-columns:minmax(0,1fr)}
  .shot--c{width:100%}
  .cover__title{font-size:46px}
  .t-wrap{overflow-x:auto}
}
@page{size:A4;margin:0}
@media print{
  :root,:root[data-theme="dark"]{color-scheme:light;
    --bg:#ffffff;--paper:#ffffff;--ink:#0c1b2b;--ink2:#34485d;--ink3:#5f7386;
    --line:#d6dee8;--soft:#eef2f7;--accent:#0a5fb8;--teal:#0b7a6e;--warn:#a8480c;
    --ok:#0d7a4d;--alert:#b3312a;--gold:#946300;--chipbg:#f3f6fa;}
  body{background:#fff;padding:0;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .report{display:block}
  .page{width:210mm;max-width:none;height:297mm;border:0;overflow:hidden;break-after:page;margin:0}
  .page:last-child{break-after:auto}
}
"""


def fragment() -> str:
    body = []
    ps = pages()
    for i, content in enumerate(ps, 1):
        content = content.replace('<table class="t', '<div class="t-wrap"><table class="t')
        content = content.replace('</table>', '</table></div>')
        body.append(f'<article class="page" id="page-{i}">{content}'
                    f'<footer class="page__foot"><span>POLARIS · Antarctic navigation decision support</span>'
                    f'<span>Page {i} of {len(ps)}</span></footer></article>')
    fonts = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family='
             'Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family='
             'JetBrains+Mono:wght@400;500;600&display=swap">')
    return (f"<title>POLARIS Report</title>\n{fonts}\n<style>{CSS}</style>\n"
            f'<main class="report">{"".join(body)}</main>\n')


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frag = fragment()
    (OUT / "polaris-report.page.html").write_text(frag, encoding="utf-8")
    full = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'{frag.split("<main", 1)[0]}</head><body><main{frag.split("<main", 1)[1]}</body></html>')
    (OUT / "polaris-report.html").write_text(full, encoding="utf-8")
    print(f"wrote {OUT / 'polaris-report.html'} and polaris-report.page.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
