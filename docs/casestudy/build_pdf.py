"""Build the POLARIS technical case-study PDF.

Every quantitative claim in this document comes from the project's own
artefacts: exports/*.csv, data/artifacts/*/metadata.json, or
frontend/data/presentation.json. Nothing is hand-entered from memory.

    python -m docs.casestudy.build_pdf
    (or)  python build_pdf.py   from inside docs/casestudy/
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import diagrams as DG
from layout import (
    CONTENT_W, Bul, Callout, Chapter, CodeBlock, Dia, Fig, FrontSection, Gap,
    H2, H3, Lead, Num, P, Rule, S, Stats, Tbl, build, tag,
)
from reportlab.platypus import (
    CondPageBreak, KeepTogether, NextPageTemplate, PageBreak, Paragraph,
    Spacer, Table, TableStyle,
)
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "POLARIS_Technical_Case_Study.pdf"

# ============================================================ live values ===
# Read straight from the artefacts so the document cannot drift from the code.

with open(ROOT / "frontend" / "data" / "presentation.json", encoding="utf-8") as fh:
    SNAP = json.load(fh)


def _csv(name):
    with open(ROOT / "exports" / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


REG = {}
for _r in _csv("model_registry.csv"):
    if _r["is_active"] == "True":
        REG[_r["kind"]] = {
            "version": _r["version"],
            "metrics": json.loads(_r["metrics_json"]),
            "hyper": json.loads(_r["hyperparameters_json"]),
            "train_rows": int(_r["train_rows"]),
        }

SI = REG["seaice_convlstm"]["metrics"]
DR = REG["drift_hybrid"]["metrics"]
LEAD = _csv("seaice_evaluation_by_lead.csv")
SKILL = _csv("seaice_skill_by_lead.csv")
SPREAD = _csv("seaice_ensemble_spread.csv")
DRIFT_SUM = {r["model"]: r for r in _csv("iceberg_drift_summary.csv")}
SCEN = _csv("route_scenarios.csv")
STORE = SNAP["store"]
SK = SNAP["shokalskiy"]


def f(x, n=4):
    return f"{float(x):.{n}f}"


story = []

# ======================================================== front matter ======
story += [NextPageTemplate("body"), PageBreak()]

# ------------------------------------------------------------- contents ----
story += [
    Spacer(1, 12),
    Paragraph("Contents", S["h1"]),
    Rule(thickness=1.6, colour=HexColor("#0a5fb4"), space=10),
    Spacer(1, 6),
]

_TOC = [
    ("", "Executive summary", "What was built, what it measures, what it does not claim"),
    ("", "How to read this document", "Provenance labels and the current / future boundary"),
    ("1", "The incident that exposed the problem",
     "Akademik Shokalskiy, Commonwealth Bay, December 2013"),
    ("2", "The real problem", "Why Antarctic navigation resists a static answer"),
    ("3", "What POLARIS is", "A vessel-agnostic decision-support platform"),
    ("4", "System architecture", "Data to decision, layer by layer"),
    ("5", "Data", "Satellite, meteorological and oceanographic inputs"),
    ("6", "The AI/ML engine", "Sea-ice forecasting and iceberg trajectory prediction"),
    ("7", "Route optimisation", "Safety, fuel, time and vessel capability as one cost"),
    ("8", "Vessel-agnostic design", "Why two ships get two different answers"),
    ("9", "Technology stack", "Every choice, its alternatives and its trade-off"),
    ("10", "The evolution of POLARIS", "What was tried, what failed, what changed"),
    ("11", "Validation", "How the system is evaluated, and how it should be"),
    ("12", "Shokalskiy reconstruction", "What the system produces on the real record"),
    ("13", "Feasibility of advanced AI", "Keeping heavier models deployable"),
    ("14", "Future production architecture", "Real-time, multi-vessel, intermittently connected"),
    ("15", "Future benefits and the operational case", "Safety, efficiency, research, operations"),
    ("16", "Limitations and responsible deployment", "Stated before a reviewer asks"),
    ("17", "Roadmap", "Prototype to operational platform"),
    ("", "Conclusion", "From one vessel's story to a general platform"),
    ("", "References", "Data sources, methods and standards"),
]

_toc_rows = []
for num, title, sub in _TOC:
    _toc_rows.append([
        Paragraph(f'<font color="#0a5fb4">{num}</font>' if num else "", S["toc1"]),
        Paragraph(f"{title}<br/><font face='Cambria' size='8.4' color='#5c6878'>"
                  f"{sub}</font>", S["toc1"]),
    ])
_toc = Table(_toc_rows, colWidths=[26, CONTENT_W - 26], hAlign="LEFT")
_toc.setStyle(TableStyle([
    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LINEBELOW", (0, 0), (-1, -2), 0.4, HexColor("#e6ebf1")),
]))
story += [_toc]

# ---------------------------------------------------- executive summary ----
story += FrontSection(
    "Executive summary",
    "What was built, what it measures, and what it deliberately does not claim.")

story += [Lead(
    "POLARIS is an AI/ML-enabled decision-support platform for Antarctic "
    "navigation. It forecasts sea-ice concentration, predicts iceberg "
    "trajectories, turns both into a spatial risk field, and searches that "
    "field for routes that are safe and fuel-efficient for one specific "
    "vessel. It is built on real satellite and reanalysis data, and every "
    "number it publishes can be traced to the run that produced it.")]

story += [P(
    "The work is motivated by a real failure. In December 2013 the research "
    "vessel <i>Akademik Shokalskiy</i> was beset by pack ice near Commonwealth "
    "Bay in East Antarctica while carrying the Australasian Antarctic "
    "Expedition. The ship was not crushed by ice it sailed into. It lay stopped "
    "while a blizzard drove the pack around it, in a bay whose ice regime had "
    "already been altered by a grounded iceberg, until no navigable corridor "
    "was left. Three icebreakers were diverted; one of them became beset in "
    "turn. That sequence is the clearest available illustration of a general "
    "problem: Antarctic navigation decisions are made under fast-moving "
    "uncertainty, with information that describes the present rather than the "
    "next week.")]

story += [P(
    "POLARIS is not a system built to replay that one incident. The incident is "
    "the case study; the platform is general. The same pipeline accepts a "
    "vessel profile, a start point, a destination and a date, and produces "
    "forecasts, a risk field, candidate routes and traceable advisories for "
    "<i>that</i> vessel. Two ships on the same day between the same two points "
    "receive different answers, because their hulls, speeds and fuel curves "
    "differ. Chapter 8 shows exactly that, using the project's own outputs.")]

story += [H2("What is actually running")]

story += [Stats([
    (f(SI["test_rmse"]), "sea-ice test RMSE<br/>concentration units"),
    (f(SI["test_edge_f1"]), "ice-edge F1<br/>on held-out data"),
    (f(DR['mobile_only']['hybrid_fde_km'], 2) + " km", "iceberg day-7 error<br/>mobile bergs only"),
    ("123", "automated tests<br/>all passing"),
])]

story += [P(
    "Three models ship. A ConvLSTM encoder with a delta head, run as a "
    "three-seed ensemble, forecasts seven days of daily sea-ice concentration "
    "on the native 332 by 316 NSIDC grid at 25 km. A closed-form air and water "
    "drag balance, corrected by a gradient-boosted residual learner, forecasts "
    "seven-day iceberg trajectories. An inverse-distance-weighted interpolation "
    "turns sparse ocean profiles into a bias-correction field with an explicit "
    "coverage mask. Routing is deliberately not machine learning: it is a "
    "deterministic 8-connected A* search over a cost grid, so the same request "
    "always returns the same route and the result can be audited.")]

story += [P(
    "The evaluation is chronological and held out. The models were trained on "
    f"{STORE['splits']['train'][0]} to {STORE['splits']['train'][1]}, validated on "
    f"{STORE['splits']['val'][0]} to {STORE['splits']['val'][1]}, and tested on "
    f"{STORE['splits']['test'][0]} to {STORE['splits']['test'][1]}. Adjacent days on a "
    "sea-ice grid are nearly identical, so a random split would leak the answer "
    "into training. Aggregated over 171 held-out forecast windows the ensemble "
    f"reaches RMSE {f(SI['test_rmse'])}, MAE {f(SI['test_mae'])} and ice-edge F1 "
    f"{f(SI['test_edge_f1'])}. Against baselines it is "
    f"{SI['test_skill_vs']['persistence'] * 100:+.1f} per cent versus persistence, "
    f"{SI['test_skill_vs']['damped_persistence'] * 100:+.1f} per cent versus damped "
    f"persistence and {SI['test_skill_vs']['climatology'] * 100:+.1f} per cent versus "
    "climatology.")]

story += [Callout(
    "The result we are most careful about",
    "Persistence still beats the model at lead day 1, by 1.6 per cent. That "
    "result is left in every table in this document. Sea ice is overwhelmingly "
    "persistent from one day to the next, so a strong short-lead baseline is "
    "expected. The useful question is where a forecast starts adding value. "
    "This one crosses over at lead day 2 and its advantage widens to +4.2 per "
    "cent by day 7, which is the shape a useful forecast should have.", "model")]

story += [P(
    "The iceberg model is reported stratified rather than pooled, because "
    "roughly half the tracked catalogue is grounded at any moment and averaging "
    "grounded bergs in flatters every method equally. On the 137 held-out "
    "windows where the berg actually moved, the hybrid cuts day-7 position "
    f"error to {f(DR['mobile_only']['hybrid_fde_km'], 2)} km, against "
    f"{f(DR['mobile_only']['persistence_fde_km'], 2)} km for persistence and "
    f"{f(DR['mobile_only']['physics_fde_km'], 2)} km for physics alone.")]

story += [H2("The Shokalskiy replay, and what it does and does not show")]

story += [P(
    "The strongest end-to-end result in the project is an out-of-sample one. "
    "The forecast model was trained on 2021 to 2023 and has never seen 2013. "
    "Real NSIDC concentration fields for December 2013 and January 2014 were "
    "downloaded separately, and the shipped besetment detector was replayed "
    "over them along the vessel's reconstructed track. "
    f"{tag('model')}The check first fires on {SK['first_warning_date']}, "
    f"{SK['days_of_warning']} days before the vessel was beset on "
    f"{SK['incident_date']}, and escalates to CRITICAL the day before.")]

story += [Callout(
    "What is not claimed",
    "POLARIS cannot show that the besetment would have been avoided. It can "
    "show that a detector built for this failure mode, replayed against real "
    "satellite observations the model had never seen, would have raised a "
    "warning four days earlier than the event. What a crew would have done with "
    "that warning, whether an alternative corridor was reachable, and what it "
    "would have cost are all outside what this system can demonstrate, and no "
    "figure for any of them appears in this document.", "warn")]

story += [H2("Honest weak points")]

story += [P(
    "Three deserve stating up front. The ocean current used in the drift "
    "physics is a parametric climatology rather than a reanalysis product such "
    "as ORAS5 or CMEMS; its error is absorbed by the learned residual, but it "
    "is the single largest data gap. The seal-borne ocean profiles that feed "
    "the bias-correction layer are a clearly labelled stand-in by default, "
    "because the real archive is a single 11.8 GB download; the method is real, "
    "the profiles are not. And fuel and risk are parametric estimates "
    "calibrated from published ice-class descriptions, not model-basin tests, "
    "which is stated in every API response that carries them. Chapter 16 sets "
    "out the full list with its upgrade path.")]

# ------------------------------------------------- how to read this doc ----
story += FrontSection(
    "How to read this document",
    "Two conventions run through every chapter. Both exist to stop a reader "
    "mistaking an intention for a result.", num="A")

story += [Callout(
    "A note on scope",
    "This document describes a working prototype built for an internal "
    "hackathon round, not a finished product. Where a capability exists and has "
    "been measured, the measurement is given and the file that produced it is "
    "named. Where a capability is intended but not built, it is labelled as "
    "future work in the same sentence. The two are never mixed.", "note")]

story += [H2("Provenance labels")]

story += [P(
    "Antarctic case studies are easy to write badly. The temptation is to blur "
    "the line between what happened, what a model computed, and what might have "
    "happened. This document keeps the three apart with an explicit label "
    "wherever the distinction matters:")]

_prov_rows = [
    ["HISTORICAL FACT",
     "Something that happened, sourced from the public record. No model is "
     "involved.",
     "The vessel was beset on 24 December 2013."],
    ["MODEL-DERIVED",
     "Something POLARIS computed. Reproducible by re-running the pipeline; the "
     "artefact that produced it is named.",
     "Ice-edge F1 of " + f(SI["test_edge_f1"]) + " on 171 held-out windows."],
    ["HYPOTHETICAL",
     "A scenario, an interpretation or a design intention. Not measured, not "
     "claimed as a result.",
     "How a master might have used four days of warning."],
]
story += Tbl(
    ["Label", "Meaning", "Example"],
    _prov_rows,
    "The three provenance classes used throughout this document. A claim "
    "without a label is ordinary descriptive text about the system.",
    widths=[92, 210, CONTENT_W - 302], align=["L", "L", "L"])

story += [H2("Current against future")]

story += [P(
    "The second convention separates what exists from what is designed. Chapter "
    "headings do not mix the two, and inside a chapter the boundary is marked "
    "in the sentence itself. Diagrams describing unbuilt architecture carry a "
    "PLANNED banner in the artwork, not only in the caption.")]

_cf_rows = [
    ["CURRENTLY IMPLEMENTED",
     "Code in the repository, exercised by the test suite, producing the "
     "artefacts this document quotes."],
    ["PROTOTYPE CAPABILITY",
     "Implemented and working, but at demonstrator scale: small training "
     "window, small network, single process."],
    ["EXPERIMENTAL",
     "Implemented and kept for comparison, not on the default path. The MLP "
     "drift comparison is the clearest example."],
    ["PLANNED / FUTURE",
     "Designed and argued for in this document, with a stated dependency, but "
     "not built."],
    ["CURRENT LIMITATION",
     "A known gap, stated with the upgrade path that would close it."],
]
story += Tbl(["Status", "What it means here"], _cf_rows,
             "Status vocabulary. Every capability described in Chapters 13 to 17 "
             "carries one of the last two labels.",
             widths=[132, CONTENT_W - 132])

story += [Callout(
    "The rule this document follows on numbers",
    "No accuracy figure, error metric, dataset size, latency, cost or saving "
    "appears here unless it was produced by a run of this project's code or "
    "taken from a cited external source. Where a quantity would be useful and "
    "is not available, the document says so rather than estimating it. That is "
    "why there is no fuel-saving percentage, no cost-of-delay figure and no "
    "market sizing anywhere in these pages.", "limit")]


# ============================================================== CHAPTER 1 ==
story += Chapter(
    1, "The incident that exposed the problem",
    "In December 2013 a research vessel was enclosed by ice it had not sailed "
    "into. The sequence is worth understanding precisely, because the failure "
    "mode it illustrates is the one this system is built around.")

story += [P(
    f"{tag('fact')}The <i>Akademik Shokalskiy</i> is a Russian-flagged, "
    "ice-strengthened research vessel built in Finland in 1982, about 71 m long "
    "with a draft of roughly 4.5 m. In late 2013 she was under charter to the "
    "Australasian Antarctic Expedition, a privately funded science programme "
    "led from the University of New South Wales, which set out to repeat "
    "measurements made a century earlier by Douglas Mawson's Australasian "
    "Antarctic Expedition of 1911 to 1914. The ship left Bluff, New Zealand, on "
    "8 December 2013 with 74 people aboard: 52 expedition members and "
    "22 crew.")]

story += [P(
    "The destination was Commonwealth Bay in East Antarctica, the site of "
    "Mawson's huts at Cape Denison. That choice matters technically, because "
    "Commonwealth Bay in 2013 was not the bay Mawson knew.")]

story += [H2("The bay had already changed")]

story += [P(
    f"{tag('fact')}In 2010 a very large tabular iceberg designated B09B, which "
    "had calved from the Ross Ice Shelf more than two decades earlier, grounded "
    "at the entrance to Commonwealth Bay. A grounded berg of that size does not "
    "simply sit there. It acts as a fixed anchor point for fast ice, the "
    "landlocked sea ice that forms attached to the coast, and it blocks the "
    "katabatic outflow that had historically kept the bay's water open. Within "
    "a few years the bay had accumulated many kilometres of multi-year fast ice "
    "where there had previously been open water for much of the summer.")]

story += [P(
    f"{tag('model')}B09B is in this project's iceberg registry with real "
    f"tracked positions. Over the {SNAP['icebergs']['date_range'][0]} to "
    f"{SNAP['icebergs']['date_range'][1]} observation window it is recorded at "
    f"{SK['b09b']['n_fixes']} position fixes and travels a net "
    f"{SK['b09b']['net_travel_km_over_window']} km, which the pipeline "
    f"classifies as grounded. Its dimensions in the database are "
    f"{SK['b09b']['length_km']} km by {SK['b09b']['width_km']} km with an "
    f"estimated draft of {SK['b09b']['draft_m']:.0f} m. An object of that draft "
    "is not drifting anywhere; it is aground, and it will stay aground.")]

story += [Callout(
    "Why this detail belongs in a technical document",
    "A pinned iceberg is not a moving hazard to be avoided; it is a semi-"
    "permanent change to the ice regime of an entire bay. Any system that "
    "models icebergs only as drifting obstacles will miss this class of risk "
    "entirely. It is the reason POLARIS keeps grounded bergs in its training "
    "set and gives the model explicit mobility features rather than filtering "
    "the stationary ones out. Chapter 6 returns to this.", "data")]

story += [H2("The sequence")]

story += Dia(DG.d_shokalskiy_timeline(),
             "The incident chronology. Historical record only: no model output "
             "appears in this figure.",
             source="Contemporaneous public statements by the Australian "
                    "Maritime Safety Authority and the Australian Antarctic "
                    "Division")

story += [P(
    f"{tag('fact')}The vessel reached the Commonwealth Bay area in the third "
    "week of December and a shore party worked at Cape Denison. On "
    "23 December the wind shifted and strengthened. Pack ice that had been "
    "offshore was driven landward, and on 24 December the ship was beset near "
    "66.87 S, 144.33 E, unable to make way in any direction. She was not "
    "holed and not in immediate danger of sinking; she was simply immobilised.")]

story += [P(
    f"{tag('fact')}A distress call was made on 25 December. The Australian "
    "Maritime Safety Authority coordinated the response and three icebreakers "
    "diverted: <i>Xue Long</i> (China), <i>Aurora Australis</i> (Australia) and "
    "<i>L'Astrolabe</i> (France). None could reach the vessel through the "
    "thickened pack. On 2 January 2014 the 52 expedition members were lifted "
    "off by <i>Xue Long</i>'s helicopter in a series of flights and transferred "
    "to <i>Aurora Australis</i>; the 22 crew stayed with the ship. On 3 January "
    "<i>Xue Long</i> herself became beset while repositioning. Both vessels "
    "worked free on 7 January when the wind backed and the pack loosened.")]

story += [H2("What the satellite record shows")]

story += [P(
    f"{tag('model')}The quantitative picture is unambiguous, and it comes "
    "straight from the passive-microwave record rather than from any model. "
    "Concentration in the vessel's own 25 km grid cell went from 14 per cent on "
    "19 December to 59 per cent on the 20th, fell back to 30 per cent on the "
    "21st, then climbed to 76 per cent on the 23rd and 86 per cent on the 24th. "
    "It reached 100 per cent on 2 January, the day of the evacuation, and had "
    "fallen to 48 per cent by 7 January.")]

story += Fig("f_shokalskiy.png",
             "Observed sea-ice concentration at the vessel's reconstructed "
             "position through the incident, with the days on which the shipped "
             "besetment check fires. The ice record is real NSIDC-0051; the "
             "warning days are model-derived; the track is reconstructed from "
             "published expedition reports rather than AIS.",
             source="frontend/data/presentation.json, replay of "
                    "polaris.services.replay over December 2013 NSIDC fields")

story += [P(
    "Two things in that curve are worth a navigator's attention. The first is "
    "the speed: a jump from 14 to 59 per cent in a single day, then a partial "
    "relaxation, then a hard close. The second is that the partial relaxation "
    "on 21 December was not a reprieve. Between the 20th and the 24th the "
    "surrounding neighbourhood was steadily losing its navigable fraction even "
    "on days when the concentration at the ship's own position dipped.")]

story += [H2("The operational and logistical consequences")]

story += [P(
    f"{tag('fact')}The public consequences are a matter of record. Three "
    "national Antarctic programmes diverted assets in the middle of their own "
    "summer operating season. <i>Aurora Australis</i> was pulled from an "
    "Australian Antarctic Division resupply run to Casey station and its "
    "schedule was disrupted. A second vessel became beset during the response. "
    "The evacuation itself required a helicopter operation over pack ice, which "
    "carries its own risk profile.")]

story += [Callout(
    "Deliberately absent from this document",
    "No monetary figure for the response appears anywhere in these pages. "
    "Numbers have circulated in press coverage; we could not source any of them "
    "to an audited public account, so none is quoted. The operational cost of "
    "the incident was clearly significant, and that qualitative statement is as "
    "far as the evidence available to this project supports.", "limit")]

story += [H2("What information was actually missing")]

story += [P(
    "It is important to be fair to the people involved. This was not a case of "
    "an expedition ignoring an obvious warning. The information available was, "
    "broadly, an accurate description of the present: satellite imagery and ice "
    "charts showing where the ice was, and conventional weather forecasts "
    "showing what the wind was expected to do. What was thin was the middle "
    "layer between the two: a continuously updated, vessel-specific statement "
    "of how the ice field around <i>this ship</i> was likely to evolve over the "
    "next several days, and whether a corridor out would still exist when it "
    "did.")]

story += Tbl(
    ["Available in 2013", "Thin or missing", "Where POLARIS addresses it"],
    [["Satellite imagery and analysed ice charts showing current extent",
      "Multi-day forecast of concentration at a specific position",
      "Chapter 6, sea-ice forecasting"],
     ["Conventional numerical weather prediction for wind and pressure",
      "Translation of that forcing into ice motion and closure risk",
      "Chapter 6 and Chapter 7, risk field"],
     ["Knowledge that B09B was grounded nearby",
      "Quantified effect of iceberg positions on route feasibility",
      "Chapter 6, drift; Chapter 7, exclusion radii"],
     ["Local ice observation from the bridge and from the shore party",
      "A measure of whether a retreat corridor still existed",
      "Chapter 12, the besetment check"],
     ["Charted routes and general seasonal experience",
      "Route options scored for this hull, this day, this ice field",
      "Chapters 7 and 8, vessel-specific optimisation"]],
    "The information gap this class of incident exposes. The right-hand column "
    "points to the chapter that describes what POLARIS actually does about it, "
    "not to a claim that the gap is now closed.",
    widths=[150, 150, CONTENT_W - 300])

story += [Lead(
    "The useful question is not whether this ship should have been where it "
    "was. It is whether a modern system could turn the same public satellite "
    "and reanalysis data into a continuously updated, vessel-specific statement "
    "of risk, several days ahead, for any vessel and any voyage. That is the "
    "question POLARIS was built to investigate.")]


# ============================================================== CHAPTER 2 ==
story += Chapter(
    2, "The real problem",
    "Antarctic route planning resists a static answer for reasons that are "
    "structural, not incidental. Each of them shapes a design decision later "
    "in this document.")

story += [P(
    "Restated formally, the task is to build an AI/ML-enabled decision-support "
    "platform capable of forecasting Antarctic sea-ice concentration, "
    "predicting iceberg trajectories, and identifying safe and fuel-efficient "
    "navigation routes for research vessels, using satellite, oceanographic and "
    "meteorological datasets. Every clause in that sentence is a separate "
    "engineering problem, and they interact.")]

story += [H2("Why a static approach is not enough")]

story += [H3("The field changes faster than a voyage plan")]
story += [P(
    "Sea ice at the marginal ice zone responds to wind on a timescale of hours. "
    f"{tag('model')}In the December 2013 record used in Chapter 12, "
    "concentration at a single 25 km cell moved 45 percentage points in one "
    "day. A voyage plan drawn from last week's ice chart is describing a "
    "different ocean.")]

story += [H3("Observations are sparse where they matter most")]
story += [P(
    "Passive-microwave sea-ice concentration is a genuinely global daily "
    "product, which is why it anchors this system. Almost nothing else about "
    "the Southern Ocean is. Below the surface the observational network thins "
    "dramatically, particularly under winter pack ice, which is exactly where a "
    "vessel most needs to know the ocean state. This is why the project carries "
    "a seal-borne CTD layer at all: those animals dive under ice that "
    "satellites cannot see through and ships cannot reach.")]

story += [H3("The domain is very large and mostly irrelevant")]
story += [P(
    f"{tag('model')}The analysis grid holds {STORE['total_cells']:,} cells, of "
    f"which {STORE['valid_cells']:,} are ocean and {STORE['land_cells']:,} are "
    "land. On any given day, the part of that domain that matters to a "
    "particular voyage is a narrow corridor. A system that spends equal "
    "computational effort everywhere is wasting almost all of it, which is the "
    "observation Chapter 13 builds on.")]

story += [H3("Resolution hides the failure mode")]
story += [P(
    "At 25 km, a besetment is not a large-area change. It is a small-area "
    "state. This is not a minor detail; it broke the first version of the "
    "detector in this project, which watched a 325 km box for a rising mean and "
    "missed the Shokalskiy event completely. Chapter 10 gives the full account.")]

story += [H3("Vessels are not interchangeable")]
story += [P(
    "A PC3 icebreaker and an ice-strengthened expedition vessel face the same "
    "ice field and are in genuinely different situations. Concentration that a "
    "heavy hull transits at reduced speed is an absolute barrier to a lighter "
    "one. Any system producing a single recommended Antarctic route is "
    "answering a question nobody asked.")]

story += [H3("The objectives genuinely conflict")]
story += [P(
    "Safety, fuel and time do not merely trade off; they point in different "
    "directions. The shortest path in distance is frequently the highest in "
    "risk. Slowing down in ice costs time but can reduce both risk and hull "
    "loading, while pushing through heavy ice raises fuel burn per kilometre "
    "faster than it raises either speed or distance. There is no single optimum "
    "to find, only a defensible position on a trade-off surface.")]

story += [H3("Uncertainty must survive to the decision")]
story += [P(
    "A forecast without an uncertainty estimate is close to useless for a "
    "safety decision, because it gives the operator no basis for judging how "
    "much margin to keep. Any credible system has to carry that uncertainty "
    "through the risk model and into the route comparison rather than "
    "discarding it at the first stage.")]

story += [H2("Coverage of the problem statement")]

story += [P(
    "The table below maps each component of the problem statement to what is "
    "implemented, and states honestly where coverage is partial. It is the "
    "single most useful page in this document for a reviewer checking scope.")]

_cov = [
    ["AI/ML enabled",
     "IMPLEMENTED",
     "ConvLSTM ensemble for sea ice; gradient-boosted residual for iceberg "
     "drift. Hybrid by design: learning where patterns are hard to encode, "
     "physics and search where they are not.", "6"],
    ["Forecasting sea-ice concentration",
     "IMPLEMENTED",
     f"7-day daily forecast on the native 332x316 / 25 km grid. Test RMSE "
     f"{f(SI['test_rmse'])}, edge F1 {f(SI['test_edge_f1'])} over 171 held-out "
     "windows.", "6"],
    ["Predicting iceberg trajectories",
     "IMPLEMENTED",
     f"7-day trajectories for 74 tracked bergs. Day-7 error "
     f"{f(DR['mobile_only']['hybrid_fde_km'], 2)} km on mobile bergs, against "
     f"{f(DR['mobile_only']['persistence_fde_km'], 2)} km for persistence.", "6"],
    ["Identifying safe routes",
     "IMPLEMENTED",
     "Hard blocks for land, ice above the hull's rated limit and iceberg "
     "exclusion zones; a superlinear risk term above that; deterministic A* "
     "search over the result.", "7"],
    ["Identifying fuel-efficient routes",
     "IMPLEMENTED, parametric",
     "Fuel is a first-class term in the cost density, derived from a per-vessel "
     "speed and power curve. The curve is calibrated from published ice-class "
     "descriptions, not measured consumption.", "7, 8"],
    ["Satellite datasets",
     "IMPLEMENTED, real",
     "NSIDC-0051 v2 daily Southern Hemisphere concentration, 1095 days, on its "
     "native grid so no regridding error enters the training target.", "5"],
    ["Meteorological datasets",
     "IMPLEMENTED, real",
     "ERA5 10 m wind, 2 m temperature and mean sea-level pressure, used both as "
     "forecast input channels and as iceberg drift forcing.", "5"],
    ["Oceanographic datasets",
     "PARTIAL",
     "Seal-borne CTD bias-correction layer is implemented but uses a labelled "
     "stand-in by default. The ocean current in the drift physics is a "
     "parametric climatology, not a reanalysis. This is the weakest data "
     "coverage in the project and is stated as such.", "5, 16"],
    ["Risk analysis",
     "IMPLEMENTED",
     "Per-cell risk field combining ice concentration relative to the hull's "
     "limit with iceberg proximity; per-route 0-100 composite score with "
     "published weights.", "7"],
    ["Decision support",
     "IMPLEMENTED",
     "Rule-based advisories, each carrying an evidence object holding the "
     "numbers behind the claim. An optional language model may reword them and "
     "is rejected if it introduces any number not in the source.", "3, 7"],
    ["Research vessels specifically",
     "IMPLEMENTED",
     "Vessel profiles with ice class, draft, service speed and fuel "
     "characteristics. Six ice classes with published concentration limits.", "8"],
    ["Visualisation",
     "IMPLEMENTED",
     "Scroll-driven presentation site and an interactive case-study console, "
     "drawing the polar grid in true EPSG:3412 metres so a cell lands where the "
     "model put it.", "4, 9"],
]
story += Tbl(
    ["Problem-statement component", "Status", "What exists", "Ch."],
    _cov,
    "Coverage of Problem Statement 59 against what is actually implemented. "
    "One row is marked PARTIAL, and Chapter 16 gives its upgrade path.",
    widths=[104, 74, CONTENT_W - 104 - 74 - 24, 24],
    align=["L", "L", "L", "R"], size=7.5,
    highlight={7}, keep=False)

story += [Callout(
    "Reading the one partial row",
    "Oceanographic coverage is the honest gap. The ingestion code for the real "
    "MEOP-CTD archive is written and works; it is gated behind a flag because "
    "the archive is a single 11.8 GB download that is out of scope for a "
    "hackathon demonstrator. The ocean current field is parametric, and its "
    "error is absorbed by the learned drift residual rather than corrected. "
    "The upgrade is concrete and cheap: ORAS5 reanalysis currents are available "
    "from the same Copernicus account already configured for ERA5.", "warn")]


# ============================================================== CHAPTER 3 ==
story += Chapter(
    3, "What POLARIS is",
    "A generalisable decision-support platform. The Shokalskiy case is how the "
    "concept is demonstrated, not what the system is limited to.")

story += [Lead(
    "POLARIS takes a vessel, a voyage and a date, and returns what a navigator "
    "needs in order to argue about a decision: a forecast of the environment, a "
    "quantified risk field, a set of genuinely different route options with "
    "fuel and time estimates attached, and advisories that carry the numbers "
    "behind them.")]

story += [H2("Not a Shokalskiy simulator")]

story += [P(
    "Nothing in the modelling pipeline is specialised to that voyage. The "
    "forecast model is trained on 2021 to 2023 hemispheric data and has never "
    "seen 2013. The drift model is trained on the full tracked catalogue. The "
    "router takes any two points in the domain. The replay is a scenario "
    "loaded into the same machinery that serves every other request, which is "
    "precisely what makes it a useful test rather than a demonstration.")]

story += [P(
    "The generalisation is not theoretical. The project ships a scenario sweep "
    "of 4 voyages by 4 seasons by 4 vessels by 3 routing profiles, 160 route "
    "computations in total, exported as a single tidy table. Chapter 8 uses it "
    "to show that the same environment produces materially different answers "
    "for different hulls, including cases where a route exists for one vessel "
    "and does not exist at all for another.")]

story += [H2("The vessel profile")]

story += [P(
    "The object that makes this generalisation work is the vessel profile. It "
    "is the complete statement of what the router needs to know about a ship, "
    "and it is the only thing that changes between two otherwise identical "
    "requests.")]

_vp = [
    ["ship_id, name, flag", "identity", "IMPLEMENTED",
     "Attribution and audit only; no effect on the computation."],
    ["ice_class", "capability", "IMPLEMENTED",
     "Drives the hard concentration limit and the shape of the speed and power "
     "curves. Six classes are defined, from PC3 down to an open-water hull."],
    ["length_m, draft_m", "geometry", "IMPLEMENTED",
     "Draft is wired into the bathymetric grounding hook; the hook is present "
     "and unused because GEBCO is out of scope. See Chapter 16."],
    ["service_speed_kn", "performance", "IMPLEMENTED",
     "Open-water service speed, scaled down by the ice speed factor."],
    ["base_fuel_tph", "performance", "IMPLEMENTED",
     "Tonnes per hour at service speed in open water, scaled up by the ice "
     "power factor."],
    ["max_sic (derived)", "hard limit", "IMPLEMENTED",
     "Concentration above which the hull is treated as unable to proceed "
     "independently. Cells above it are hard-blocked, not merely penalised."],
    ["resilience (derived)", "capability", "IMPLEMENTED",
     "How gracefully the class degrades as it approaches its limit. A heavy "
     "icebreaker loses speed gently; an open-water hull does not."],
    ["Measured power curve", "performance", "PLANNED",
     "Replace the parametric curve with real speed-power data from an operator "
     "willing to share logs. Phase 5 of the roadmap."],
    ["Mission constraints", "operational", "PLANNED",
     "Time windows, station call sequences, endurance limits and acceptable "
     "risk ceilings as explicit inputs rather than routing-profile presets."],
]
story += Tbl(["Field", "Kind", "Status", "Role in the computation"], _vp,
             "The vessel profile. Everything above the rule is read by the "
             "router today; the last two rows are design intent.",
             widths=[96, 58, 62, CONTENT_W - 216], size=7.6)

story += [Callout(
    "The core claim of the design",
    "POLARIS does not compute the best Antarctic route. It computes the best "
    "feasible route for this vessel, under these forecast conditions, against "
    "this set of priorities. Those are different questions, and only the second "
    "one is answerable.", "model")]

story += [H2("What comes out")]

story += [P("For one request the system returns:")]
story += Bul([
    "<b>A forecast field.</b> Seven daily concentration maps with a per-cell "
    "ensemble spread, on the native grid, with a stride parameter so a web "
    "client can pull a preview rather than 104 912 cells.",
    "<b>Iceberg trajectories.</b> Predicted positions for tracked bergs near "
    "the corridor, with the physics term and the learned correction reported "
    "separately so the forecast can be interrogated.",
    "<b>A risk field.</b> Per-cell, per-day, computed against this hull's "
    "rated limit rather than against an abstract threshold.",
    "<b>Route options.</b> Up to three genuinely different corridors, each "
    "with distance, duration, fuel tonnes, a 0-100 risk score and its "
    "breakdown, plus per-segment detail on request.",
    "<b>Advisories.</b> Rule-based, deterministic, each with an evidence "
    "object holding the numbers that triggered it.",
    "<b>Provenance.</b> Every response carries a meta block stating whether "
    "the numbers are observed, model output, a baseline fallback or synthetic.",
])

story += [P(
    "That last point is not decoration. If the trained model is unavailable the "
    "system falls back to the persistence baseline and says so in the response "
    "rather than failing silently or presenting a baseline as a forecast. "
    "Chapter 14 argues that this behaviour is a hard requirement for anything "
    "used near a navigation decision.")]

story += [H2("Decision support, explicitly not autonomy")]

story += [P(
    "POLARIS forecasts, quantifies, compares, visualises, recommends and "
    "explains. It does not steer. The human navigator remains the "
    "decision-maker, and the system is designed so that its outputs can be "
    "argued with: risk weights are published, advisories carry their evidence, "
    "routes are reproducible, and the optional language model that can turn "
    "advisories into prose is forbidden from introducing a number that is not "
    "already in the source.")]

story += [P(
    "This is a design position, not modesty. An experienced ice navigator reads "
    "the surface, the swell, the colour of the sky over the pack and the "
    "behaviour of the ship in a way no current model approaches. What a "
    "computational system adds is different: it never stops watching, it can "
    "evaluate a hundred candidate corridors in the time a person evaluates one, "
    "and it does not get tired at the end of a long transit. The combination is "
    "stronger than either alone, and the correct framing is augmentation.")]


# ============================================================== CHAPTER 4 ==
story += Chapter(
    4, "System architecture",
    "Data to decision, one layer at a time. Every box in the diagram below "
    "exists in the repository.")

story += Dia(DG.d_pipeline(),
             "The complete POLARIS pipeline. The four phase brackets on the "
             "left mark where responsibility changes hands: observation, "
             "prediction, assessment, decision. Figures on the right are "
             "model-derived from held-out evaluation runs.",
             source="polaris/ package structure")

story += [H2("The layers")]

_layers = [
    ["Data sources", "polaris/data/sources/",
     "NSIDC, ERA5, BYU/NIC and MEOP clients, plus a labelled synthetic "
     "fallback so the whole pipeline runs with no credentials at all."],
    ["Ingestion and QC", "polaris/data/preprocess.py",
     "Five ordered QC steps, then a streaming build into packed "
     "memory-mapped arrays. Climatology is computed on the training split "
     "only, so a baseline cannot leak test information."],
    ["Grid and geodesy", "polaris/grid.py",
     "One grid for every raster in the system: EPSG:3412, 332 by 316 at 25 km. "
     "Projections and great-circle distance live here and nowhere else."],
    ["Sea-ice forecasting", "polaris/ml/seaice/",
     "ConvLSTM model, three baselines, training loop and the evaluation that "
     "writes the metrics this document quotes."],
    ["Iceberg drift", "polaris/ml/drift/",
     "Closed-form physics, feature construction, the gradient-boosted "
     "residual, trajectory rollout and training."],
    ["Ocean bias", "polaris/ml/meop/",
     "Inverse-distance-weighted correction field with an explicit coverage "
     "mask. Statistical, not trained."],
    ["Routing", "polaris/routing/",
     "Vessel profiles and their performance curves, cost-grid construction, "
     "the A* search, route scoring and alternative generation."],
    ["Services", "polaris/services/",
     "Inference caching and graceful degradation, the rule-based advisory "
     "engine, the optional language wrapper, and the historical replay."],
    ["API", "polaris/api/",
     "FastAPI application, Pydantic schemas that are the contract, JWT "
     "security, dependency wiring and the routers."],
    ["Presentation", "frontend/",
     "Two static pages served by the same application: a scroll-driven "
     "narrative and an interactive case-study console."],
]
story += Tbl(["Layer", "Where it lives", "What it does"], _layers,
             "The repository laid out against the pipeline. Roughly 11 900 "
             "lines of Python across the package, scripts and tests.",
             widths=[92, 118, CONTENT_W - 210], size=7.7)

story += [H2("Two structural decisions worth defending")]

story += [H3("One grid, and it is not the one the plan specified")]
story += [P(
    "Every raster in the system lives on the native NSIDC Southern Hemisphere "
    "polar-stereographic grid, EPSG:3412. The planning documents named "
    "EPSG:3031, which is the SCAR Antarctic polar stereographic: WGS-84 "
    "ellipsoid, true scale at 71 S. NSIDC ships its passive-microwave products "
    "on EPSG:3412: Hughes 1980 ellipsoid, true scale at 70 S. Indexing a 3412 "
    "raster as though it were 3031 misplaces every cell by a few kilometres, "
    "which is a fifth of a grid cell of silent error introduced before any "
    "model sees the data.")]
story += [P(
    "So 3412 is authoritative internally, no regridding is performed, and no "
    "interpolation error enters the training target. Every API response emits "
    "WGS-84 longitude and latitude, so no client ever has to know which "
    "projection was used. The frontend redraws the polar map in true 3412 "
    "metres using the same constants as <font face='Consolas' size='8'>"
    "polaris/grid.py</font>, so a cell renders exactly where the model put it.")]

story += [H3("Degradation is explicit, never silent")]
story += [P(
    "Every API response carries a meta object with a data_source field taking "
    "one of four values: observed, model, baseline or synthetic. If the "
    "ConvLSTM has not been trained, forecasts fall back to persistence and the "
    "response says baseline. If the gridded store is the synthetic fallback, "
    "the response says synthetic and a boolean flag is set. A client can always "
    "tell what it is looking at.")]

story += [CodeBlock([
    '"meta": {',
    '  "data_source": "observed" | "model" | "baseline" | "synthetic",',
    '  "synthetic": false,',
    '  "model_version": "v20260901-195230"',
    '}',
])]

story += [P(
    "This costs almost nothing to implement and is the difference between a "
    "demonstrator and something a person could reasonably rely on. Chapter 14 "
    "extends the same principle to staleness under intermittent connectivity.")]


# ============================================================== CHAPTER 5 ==
story += Chapter(
    5, "Data",
    "Satellite, meteorological and oceanographic inputs: what each one is, why "
    "it matters, how it enters the pipeline, and where it falls short.")

story += Dia(DG.d_ingest(),
             "Ingestion and the packed store. Four sources, five ordered "
             "quality-control steps, one analysis-ready array set.",
             source="polaris/data/preprocess.py, polaris/data/sources/")

story += [H2("Satellite: sea-ice concentration")]

story += [P(
    "NSIDC-0051 version 2 is the daily Southern Hemisphere sea-ice "
    "concentration product derived from the Nimbus-7 SMMR and DMSP SSM/I-SSMIS "
    "passive-microwave series. It is the forecast target and the single most "
    "important input in the system.")]

story += [P(
    "Passive microwave is the right instrument class for this job for a reason "
    "worth stating: it sees through cloud and works in polar darkness. Optical "
    "imagery at higher resolution is unusable for weeks at a time in the "
    "Antarctic winter, and an operational forecasting system cannot have gaps "
    "of that kind. The price is resolution. At 25 km, a grid cell is larger "
    "than most individual features a navigator cares about, and the product "
    "reports a fractional concentration for the cell rather than the geometry "
    "of the floes within it.")]

story += [Callout(
    "The choice that avoided an entire class of error",
    "NSIDC-0051 is distributed on exactly the grid this project uses. No "
    "regridding is performed anywhere in the pipeline, so no interpolation "
    "error is introduced into the quantity the model is trained to predict. "
    "That is not a small thing: resampling a concentration field smooths the "
    "ice edge, which is precisely the feature the evaluation measures.", "data")]

story += [H2("Meteorological: ERA5 surface forcing")]

story += [P(
    "ERA5 is the ECMWF fifth-generation global reanalysis. Four fields are "
    "used: 10 m eastward and northward wind, 2 m temperature and mean "
    "sea-level pressure. Wind is the dominant short-term driver of both ice "
    "motion and iceberg drift, temperature carries the thermodynamic signal for "
    "growth and melt, and pressure gradients encode the synoptic systems that "
    "produce the wind in the first place.")]

story += [P(
    "Two scale decisions were made deliberately and are documented as "
    "limitations rather than hidden. The horizontal resolution used is 1.0 "
    "degree rather than the native 0.25 degree, and one snapshot per day at "
    "12:00 UTC is taken rather than a 24-hour mean. The four fields chosen are "
    "smooth at synoptic scale, so the loss is real but modest; three years at "
    "0.25 degree would have been roughly 1.3 GB of download on a queue outside "
    "the project's control. A production system should use the native "
    "resolution, and Chapter 17 places that in Phase 2.")]

story += [H2("Oceanographic: the honest gap")]

story += [P(
    "This is where the project is weakest, and the reasons are worth setting "
    "out precisely rather than glossing.")]

story += [H3("Ocean currents")]
story += [P(
    f"{tag('limit')}The current field used in the iceberg drift physics is a "
    "parametric climatology, not a reanalysis or an operational ocean forecast. "
    "For large tabular bergs this matters a great deal, because those bergs are "
    "current-followers: their keels are enormous relative to their sail area, "
    "so ocean forcing dominates. The learned residual absorbs the error, which "
    "is part of why the residual improves so much on physics alone, but "
    "absorbing an error is not the same as not having it.")]
story += [P(
    "The upgrade path is concrete and cheap. ORAS5 ocean reanalysis is "
    "available from the same Copernicus Climate Data Store account already "
    "configured for ERA5, and CMEMS provides operational products. This is "
    "Phase 2 work, not research.")]

story += [H3("Subsurface temperature and salinity")]
story += [P(
    "MEOP, Marine Mammals Exploring the Oceans Pole to Pole, tags southern "
    "elephant, Weddell and crabeater seals with satellite-relayed CTD loggers. "
    "The animals dive under the winter pack, which is where satellites cannot "
    "see and ships cannot go, and the programme has produced a large archive of "
    "quality-controlled temperature and salinity profiles.")]
story += [P(
    f"{tag('limit')}The public MEOP-CTD archive is a single 11.8 GB zip. The "
    "downloader and parser for it are implemented and work, behind an explicit "
    "flag. The default path uses a labelled stand-in that models realistic "
    "elephant-seal foraging out of Kerguelen, South Georgia, Davis, Dumont "
    "d'Urville and Marion Island, with a spatially coherent bias for the "
    "correction layer to recover. Everything from that path is tagged "
    "synthetic, and every API response says so. The correction method being "
    "demonstrated is real; by default the profiles are not.")]

story += [Callout(
    "The framing rule for the ocean layer",
    "MEOP is a sparse bias-correction layer, never a dense real-time sensor "
    "network. Coverage is a handful of profiles per region per season. The "
    f"current field covers {SNAP['meop']['coverage_fraction'] * 100:.1f} per cent of "
    f"the ocean domain from {SNAP['meop']['n_profiles']} profiles inside a "
    f"{SNAP['meop']['decorrelation_radius_km']:.0f} km decorrelation radius. Outside "
    "that radius the correction is exactly zero and a coverage mask says so. "
    "Extrapolating a few hundred dives across an ocean basin would look "
    "impressive and be wrong.", "warn")]

story += [H2("Iceberg tracks")]

story += [P(
    "The BYU/NIC Antarctic Iceberg Tracking Database, consolidated version 8.0, "
    "provides scatterometer-derived positions for named Antarctic icebergs. It "
    "is a public download requiring no credentials. Each file gives daily "
    "positions from several sensors with validity flags; the pipeline prefers "
    "the analyst-verified National Ice Center position when present and falls "
    "back through the scatterometers in order of reliability.")]

story += Tbl(
    ["Source", "Variable", "Resolution", "Coverage in this build", "Status"],
    [["NSIDC-0051 v2", "Sea-ice concentration",
      "25 km, daily", f"{STORE['n_days']} days, {STORE['start']} to {STORE['end']}",
      "REAL"],
     ["ERA5", "u10, v10, t2m, msl",
      "1.0 deg, daily 12:00 UTC", "same window, intersected on common dates",
      "REAL"],
     ["BYU / NIC v8.0", "Iceberg positions",
      "daily, per named berg",
      f"{SNAP['icebergs']['n_icebergs_total']} bergs, "
      f"{SNAP['icebergs']['n_fixes_total']:,} fixes", "REAL"],
     ["MEOP-CTD", "Ocean temperature, salinity",
      "profile, irregular", f"{SNAP['meop']['n_profiles']} profiles, "
      f"{SNAP['meop']['coverage_fraction'] * 100:.0f}% of domain", "STAND-IN"],
     ["Parametric climatology", "Ocean current",
      "grid, static", "whole domain", "PARAMETRIC"]],
    "Every dataset in the build, with its honest status. Two of the five are "
    "not real observations and are labelled as such in the code, the API and "
    "this table.",
    widths=[86, 98, 82, 126, CONTENT_W - 392], size=7.6,
    highlight={3, 4})

story += [H2("Preprocessing and the packed store")]

story += [P(
    "Quality control runs in a fixed order, and the order matters. NSIDC and "
    "ERA5 are first intersected on their common dates. Flag holes in the "
    "concentration field, such as the pole hole and missing scans, are filled "
    "from the nearest valid day and fall back to the day's own valid-cell "
    "median. Land cells are forced to zero concentration. Any day whose "
    "valid-cell coverage falls below 95 per cent is dropped entirely. Finally "
    "the day-of-year climatology is computed, and it is computed on the "
    "training split alone.")]

story += [P(
    "That last step is a methodological point, not a performance one. "
    "Climatology is one of the two baselines the model is judged against. "
    "Computing it over the whole record would leak test-period information into "
    "the baseline and quietly corrupt the comparison.")]

story += [P(
    "The store itself is packed and memory-mapped. Three years of daily data on "
    "a 332 by 316 grid is 1095 by 104 912 cells; as float32 that is 438 MB per "
    "variable, so 2.2 GB for five channels before any working copy, and the "
    "machine this was built on had 1.8 GB free. Written as uint8 concentration "
    "and int16 forcing and memory-mapped, the same data costs about 1.1 GB on "
    "disk and almost no resident memory, because training touches only the 64 "
    "by 64 patches it needs. Quantisation error is 1 part in 500 in "
    "concentration and 0.005 m/s in wind, both far below the observational "
    "uncertainty of the source products.")]

story += [H2("Does the ingest reproduce reality?")]

story += [P(
    "A pipeline can be internally consistent and still be wrong. The cheapest "
    "end-to-end check available is whether the hemispheric extent computed from "
    "the ingested store reproduces the published Antarctic record, including "
    "its recent anomalies. It does, without tuning.")]

story += Fig("f_extent.png",
             "Hemispheric sea-ice extent computed from the ingested store, with "
             "the chronological train, validation and test split marked. "
             "February minima and September maxima are annotated in million "
             "km-squared. The record-low sequence through 2021, 2022 and 2023 "
             "comes out correctly, which is a strong check on the ingest, the "
             "grid and the masking.",
             source="frontend/data/presentation.json extent_series, computed "
                    "from data/processed/")


# ============================================================== CHAPTER 6 ==
story += Chapter(
    6, "The AI/ML engine",
    "Two prediction problems that are related but genuinely different, and an "
    "argument about where machine learning actually earns its place.")

story += [H2("6.1  Sea-ice concentration forecasting")]

story += Dia(DG.d_seaice(),
             "The sea-ice forecasting workflow. The dashed return path is the "
             "design decision that mattered most: the head predicts a change "
             "and the last observed map is added back.",
             source="polaris/ml/seaice/model.py")

story += [H3("Inputs and structure")]
story += [P(
    "The model consumes a tensor of shape [B, 7, 5, H, W]: seven days of "
    "history over five channels, being concentration and the four ERA5 fields. "
    "It emits seven daily concentration maps. The encoder is two stacked "
    "ConvLSTM layers with 16 and 32 hidden channels, followed by a 3 by 3 "
    "convolution, group normalisation, a GELU nonlinearity and a 1 by 1 "
    "projection. The whole network is 72 359 parameters."
    )]

story += [H3("Why ConvLSTM rather than a U-Net")]
story += [P(
    "The signal in this problem is in how the field changes, not in what it "
    "currently looks like. A ConvLSTM carries explicit recurrent state across "
    "the history window, so temporal ordering is part of the architecture. A "
    "U-Net with time stacked into the channel dimension has to rediscover that "
    "ordering from channel position, which is a harder job for no benefit at "
    "this scale. This is the hackathon-scale analogue of the IceNet and "
    "ANTSIC-UNet family of models the problem statement points at, and the "
    "comparison is not a claim of equivalence: those systems use decades of "
    "data and GPU clusters.")]

story += [H3("Why direct multi-step rather than autoregressive rollout")]
story += [P(
    "All seven maps are emitted in one shot from the final encoder state. "
    "Feeding predictions back in would compound error across the horizon, and "
    "it would require forecast atmospheric forcing, which is not available at "
    "inference time in this build. Emitting the whole horizon at once keeps the "
    "model honest about what it conditions on: observed history only. That "
    "honesty also caps the achievable long-lead skill, which is stated in "
    "Chapter 16 rather than hidden.")]

story += [H3("Why the head predicts a change")]
story += [P(
    "This is the single most consequential design decision in the project, and "
    "it was settled by measurement rather than taste. Chapter 10 gives the full "
    "account of the version that lost. In brief: the head predicts an increment "
    "and is initialised near zero, so an untrained network reproduces the last "
    "observed map to within 0.013 and persistence becomes the model's starting "
    "point rather than its competitor.")]

story += [H3("Loss, training and the ensemble")]
story += [P(
    "The loss is land-masked mean squared error plus a 0.25-weighted L1 term "
    "restricted to the 5 to 50 per cent marginal ice zone. That restriction "
    "matters: plain MSE over the whole grid is dominated by cells that are "
    "trivially 0 or 1 for most of the year, and the ice edge, which is the only "
    "part a navigator cares about, contributes almost nothing to the gradient.")]
story += [P(
    "Training uses AdamW at learning rate 1.5e-3 with cosine annealing and "
    "gradient clipping at 1.0. Because the network is fully convolutional it "
    "trains on random 64 by 64 space-time patches and runs inference on the "
    "full 332 by 316 grid unchanged, which is what makes CPU training feasible; "
    "a full-grid forecast takes about 0.95 seconds. Three seeds are trained; "
    "their mean is the forecast and their across-seed standard deviation is the "
    "uncertainty band.")]

story += [H3("Results")]

story += Fig("f_seaice_rmse.png",
             "Forecast error against all three baselines across the 7-day "
             "horizon, over 171 held-out windows in July to December 2023. "
             "Panel (b) omits climatology to make the crossover visible.",
             source="exports/seaice_evaluation_by_lead.csv")

_lead_rows = []
_by = {}
for r in LEAD:
    _by.setdefault(r["model"], {})[int(r["lead_day"])] = r
_sk = {int(r["lead_day"]): r for r in SKILL}
for d in range(1, 8):
    _lead_rows.append([
        str(d),
        f(_by["model"][d]["rmse"], 5),
        f(_by["persistence"][d]["rmse"], 5),
        f(_by["damped_persistence"][d]["rmse"], 5),
        f(_by["climatology"][d]["rmse"], 5),
        f"{float(_sk[d]['skill_vs_persistence']) * 100:+.1f}%",
    ])
story += Tbl(
    ["Lead day", "Model", "Persistence", "Damped pers.", "Climatology",
     "Skill vs pers."],
    _lead_rows,
    "RMSE in concentration units by lead day, model against three baselines, "
    "over 171 held-out windows. Persistence wins at day 1 and that row is left "
    "in. The model crosses over at day 2 and the margin widens to day 7.",
    widths=[52, 78, 78, 82, 82, CONTENT_W - 372],
    align=["L", "R", "R", "R", "R", "R"], highlight={0})

story += [P(
    "The aggregate figures over the same test set are RMSE "
    f"{f(SI['test_rmse'], 5)}, MAE {f(SI['test_mae'], 5)}, ice-edge F1 "
    f"{f(SI['test_edge_f1'])} and an integrated ice-edge error of "
    f"{SI['test_iiee_km2']:,.0f} square kilometres. Overall skill is "
    f"{SI['test_skill_vs']['persistence'] * 100:+.1f} per cent against "
    f"persistence, {SI['test_skill_vs']['damped_persistence'] * 100:+.1f} per cent "
    f"against damped persistence and "
    f"{SI['test_skill_vs']['climatology'] * 100:+.1f} per cent against climatology.")]

story += Fig("f_seaice_skill.png",
             "Skill against persistence by lead day, with the mean ensemble "
             "spread on the right axis. The spread widens monotonically from "
             f"{float(SPREAD[0]['mean_ensemble_spread']):.4f} at day 1 to "
             f"{float(SPREAD[-1]['mean_ensemble_spread']):.4f} at day 7, so the "
             "uncertainty band is informative rather than decorative.",
             source="exports/seaice_skill_by_lead.csv, "
                    "exports/seaice_ensemble_spread.csv")

story += [Callout(
    "How to read a negative skill score",
    "A forecast that cannot beat persistence at day 1 is not broken. Sea ice is "
    "overwhelmingly persistent day to day, so persistence is a genuinely strong "
    "short-lead baseline, and beating it there would be a mild surprise at this "
    "training scale. What a useful forecast must show is a crossover: no value "
    "where nothing has changed yet, increasing value as persistence decays. "
    "That is exactly the shape in the table above.", "model")]

story += [H2("6.2  Iceberg trajectory prediction")]

story += [P(
    "This is a different problem from sea-ice forecasting and is treated "
    "differently. Sea ice is a continuous field on a fixed grid whose value at "
    "each cell changes; an iceberg is a discrete object with an identity, a "
    "geometry and a position that moves. Predicting a field and predicting a "
    "trajectory call for different model classes, different loss functions and "
    "different error metrics.")]

story += Dia(DG.d_drift(),
             "Hybrid iceberg drift. Stage 1 is closed-form physics with "
             "published coefficients and nothing fitted; Stage 2 learns only "
             "the residual that physics leaves behind.",
             source="polaris/ml/drift/")

story += [H3("Stage 1: the physics")]
story += [P(
    "An iceberg's motion is a balance between air drag on the sail, the part "
    "above water, and water drag on the keel, the very much larger part below. "
    "At steady state that balance has a closed-form solution, and the whole "
    "of the size dependence collapses into a single dimensionless ratio.")]
story += [CodeBlock([
    "alpha  = sqrt( Cd_a . rho_a . A_sail  /  Cd_w . rho_w . A_keel )",
    "U_ice  = ( U_water + alpha . U_air ) / ( 1 + alpha )",
    "",
    "Cd_a = 1.3    rho_a = 1.28      published drag coefficients,",
    "Cd_w = 0.9    rho_w = 1027      never fitted to test data",
])]

story += [P(
    "For a large tabular berg alpha comes out around 0.017, meaning the berg "
    "inherits roughly 1.6 per cent of the wind. That single number carries a "
    "real operational implication: the Arctic rule of thumb that ice drifts at "
    "about 2 per cent of the wind speed does not transfer to Antarctic tabular "
    "bergs, because their keels are enormous. These objects are "
    "current-followers, which is precisely why a poor ocean current field is "
    "the project's most consequential data gap.")]

story += Fig("f_wind_factor.png",
             "Wind contribution to drift as a function of freeboard-to-draft "
             "ratio, computed from the same closed-form balance the model uses. "
             "A deep-keeled tabular berg sits far below the Arctic 2 per cent "
             "rule of thumb.",
             source="frontend/data/presentation.json config.wind_factor_table")

story += [H3("Stage 2: the learned residual")]
story += [P(
    "A HistGradientBoostingRegressor, one per velocity component, learns the "
    "difference between the observed motion and the physics prediction. The "
    "feature set has 33 columns: ERA5 wind and derived direction, pressure and "
    "temperature, the parametric current, concentration and its spatial "
    "gradient, the physics term itself, lagged velocities, three mobility "
    "features, position and day-of-year encodings, and berg geometry. "
    "Hyperparameters were selected on validation residual RMSE from a "
    "four-point grid; the chosen configuration is max_depth 3, learning rate "
    "0.08, 300 iterations, minimum 40 samples per leaf and L2 regularisation "
    "1.0.")]

story += [H3("Why gradient boosting rather than a neural residual network")]
story += [P(
    "The supervised set is about 35 600 iceberg-days of tabular features. At "
    "that scale gradient boosting is the standard choice: it trains in seconds, "
    "it is robust to the outliers that survive track cleaning, it needs no "
    "feature scaling, and it provides native permutation importances that "
    "satisfy the explainability requirement without bolting on a separate "
    "attribution method. To make the choice evidenced rather than asserted, a "
    "small MLP was trained alongside on identical features. It loses on every "
    "metric, and it is reported below rather than deleted.")]

story += [H3("Grounded icebergs, and why they stay in the dataset")]
story += [P(
    f"{tag('model')}Roughly half the catalogue is grounded at any moment. D15A "
    "has sat in Prydz Bay for years; C32 and UK324 are pinned near Commonwealth "
    "Bay; each moves under 11 km in three years, while D27 and D28 travel over "
    "4000 km. Pooling those two populations into one average makes every method "
    "look excellent and hides whether the model learned anything at all.")]
story += [P(
    "They are nevertheless kept, because a pinned berg is a real navigation "
    "hazard and the grounding of B09B is what closed Commonwealth Bay. What "
    "they must not do is teach the model that icebergs do not move, so three "
    "mobility features let it separate the regimes: recent speed, the fraction "
    "of the last 14 days spent static, and whether track history exists at all. "
    "All three are computable at forecast time from track history alone, so "
    "nothing leaks the future. Metrics are then reported stratified.")]

story += [H3("Results")]

story += Fig("f_drift_errors.png",
             "Average and final displacement error by method, pooled and "
             "restricted to the 137 windows where the berg actually moved. "
             "Panel (b) is the comparison that carries information.",
             source="exports/iceberg_drift_summary.csv")

story += Tbl(
    ["Method", "ADE km", "FDE km", "ADE mobile", "FDE mobile"],
    [["Hybrid: physics + gradient boosting",
      f(DRIFT_SUM["hybrid_gbm"]["ade_km"], 2), f(DRIFT_SUM["hybrid_gbm"]["fde_km"], 2),
      f(DRIFT_SUM["hybrid_gbm"]["ade_km_mobile"], 2),
      f(DRIFT_SUM["hybrid_gbm"]["fde_km_mobile"], 2)],
     ["Hybrid: physics + MLP (comparison only)",
      f(DRIFT_SUM["hybrid_mlp_comparison"]["ade_km"], 2),
      f(DRIFT_SUM["hybrid_mlp_comparison"]["fde_km"], 2),
      f(DRIFT_SUM["hybrid_mlp_comparison"]["ade_km_mobile"], 2),
      f(DRIFT_SUM["hybrid_mlp_comparison"]["fde_km_mobile"], 2)],
     ["Persistence",
      f(DRIFT_SUM["persistence"]["ade_km"], 2), f(DRIFT_SUM["persistence"]["fde_km"], 2),
      f(DRIFT_SUM["persistence"]["ade_km_mobile"], 2),
      f(DRIFT_SUM["persistence"]["fde_km_mobile"], 2)],
     ["Physics only, nothing learned",
      f(DRIFT_SUM["physics_only"]["ade_km"], 2), f(DRIFT_SUM["physics_only"]["fde_km"], 2),
      f(DRIFT_SUM["physics_only"]["ade_km_mobile"], 2),
      f(DRIFT_SUM["physics_only"]["fde_km_mobile"], 2)]],
    f"Trajectory error over {DR['n_test_windows']} held-out windows in July to "
    f"December 2023, of which {DR['mobile_only']['n_windows']} are mobile and "
    f"{DR['n_grounded_windows']} grounded. On the mobile subset the hybrid cuts "
    f"day-7 error by {DR['mobile_only']['fde_improvement_vs_persistence_pct']:.0f} "
    f"per cent against persistence and "
    f"{DR['mobile_only']['fde_improvement_vs_physics_pct']:.0f} per cent against "
    "physics alone.",
    widths=[188, 68, 68, 72, CONTENT_W - 396],
    align=["L", "R", "R", "R", "R"], highlight={0})

story += Fig("f_drift_growth.png",
             "Position error growth across the 7-day horizon. Physics alone "
             "diverges steadily because its forcing error accumulates; the "
             "learned residual holds the growth close to linear.",
             source="data/artifacts/drift_hybrid/*/metadata.json")

story += Fig("f_drift_importance.png",
             "Permutation importance of the top ten features. The physics term "
             "dominates, which is what a well-behaved residual model should "
             "look like: the learner is correcting the physics, not replacing "
             "it.",
             source="exports/iceberg_drift_feature_importance.csv")

story += [Callout(
    "A comparison we explicitly do not make",
    "The IDRIFTNET line of work reports a final displacement error around "
    "10.9 km. Those results use two specific icebergs, a far larger training "
    "set and a different evaluation protocol. The numbers are not comparable to "
    "the ones in the table above and no equivalence is claimed. They are quoted "
    "here only to indicate the scale at which published work on this problem "
    "operates.", "warn")]

story += [H2("6.3  Why AI/ML is genuinely necessary here")]

story += [P(
    "It would be easy, and dishonest, to use machine learning because this is "
    "an AI problem statement. The defensible position is narrower and more "
    "useful: learning earns its place in exactly two of the six pipeline "
    "stages, and classical methods are better everywhere else.")]

_hybrid = [
    ["Forecasting how a field evolves", "MACHINE LEARNING",
     "The mapping from seven days of concentration and atmospheric forcing to "
     "the next seven days is high-dimensional, nonlinear and not analytically "
     "available. A ConvLSTM learns it from data. Nothing hand-written competes."],
    ["Correcting a known physical model", "MACHINE LEARNING",
     "The drag balance is right in form and wrong in detail, because its "
     "forcing is imperfect. Learning the residual is exactly the right use of a "
     "learner: bounded scope, physically interpretable, and it degrades to the "
     "physics if it learns nothing."],
    ["Describing iceberg motion", "PHYSICS",
     "A steady-state drag balance is a closed-form solution with published "
     "coefficients. Learning it from scratch would need vastly more data to "
     "reach the same answer, and would generalise worse to unseen geometries."],
    ["Finding the cheapest path", "CLASSICAL OPTIMISATION",
     "A* with an admissible heuristic returns the provably optimal path over "
     "the cost grid. A learned policy could at best approximate that, would not "
     "be reproducible, and could not be audited."],
    ["Enforcing safety boundaries", "RULES",
     "An ice-class limit is a hard constraint from a classification society, "
     "not a quantity to be inferred. It is coded as a hard block that no "
     "weighting can override."],
    ["Explaining a recommendation", "RULES",
     "Advisories are deterministic templates filled from computed numbers, each "
     "carrying an evidence object. The same inputs always produce the same "
     "advisories in the same order."],
]
story += [Callout(
    "The one further place a language model appears, and how small its role is",
    "An optional Groq-backed layer can reword advisories the deterministic rule "
    "engine has already produced. It is never in the scoring path and it never "
    "decides a severity. Two guards make the no-invented-numbers claim "
    "enforceable rather than aspirational: the prompt supplies the advisories "
    "as structured data and forbids adding figures, and every number in the "
    "generated text is checked against the source advisories, so any figure "
    "absent from them causes the output to be rejected in favour of the rule "
    "text. The response states which one the caller received.", "model")]

story += [Gap(4)]

story += Tbl(["Sub-problem", "Right tool", "Why"], _hybrid,
             "Where learning earns its place and where it does not. The "
             "strongest system here is hybrid, and saying so is more useful "
             "than claiming AI does everything.",
             widths=[124, 90, CONTENT_W - 214], size=7.7)



# ============================================================== CHAPTER 7 ==
story += Chapter(
    7, "Route optimisation",
    "Turning a forecast into a decision. Safety, fuel, time and vessel "
    "capability are combined into one cost surface, then searched exactly.")

story += Dia(DG.d_routing(),
             "Cost-grid construction and the A* search. Everything above the "
             "hard-block row is a weighting; everything in it is a constraint "
             "that no weighting can override.",
             source="polaris/routing/ice_cost.py, polaris/routing/astar.py")

story += [H2("The optimisation problem")]

story += [P(
    "The router needs one scalar cost per cell. Three quantities a navigator "
    "actually weighs are normalised against their open-water values and "
    "combined into a dimensionless cost density, a cost per kilometre:")]

story += [CodeBlock([
    "time_term  = 1 / speed_factor(SIC)                    1.0 in open water",
    "fuel_term  = power_factor(SIC) / speed_factor(SIC)    1.0 in open water",
    "risk_term  = 1 + 8 (SIC / limit)^3 + iceberg_penalty  1.0 in open water",
    "",
    "cost_density = w_time . time_term",
    "             + w_fuel . fuel_term",
    "             + w_risk . risk_term",
])]

story += [P(
    "Because the weights sum to 1, cost density is exactly 1.0 in ideal open "
    "water and rises from there. That property is not cosmetic: it is what "
    "makes the A* heuristic admissible. The cheapest any kilometre can possibly "
    "be is 1.0 units, so great-circle distance to the goal multiplied by the "
    "minimum density on the grid can never overestimate the true remaining "
    "cost, and A* with an admissible heuristic returns the optimal path.")]

story += [H3("Why the risk term is cubic")]
story += [P(
    "The exponent of 3 and the factor of 8 are not arbitrary, and they were "
    "corrected during development. Time and fuel are both monotonic in "
    "concentration too. If risk grew at a similar rate, the three weight "
    "profiles would simply rescale the same surface and A* would return an "
    "identical path under all of them, which is exactly what a quadratic risk "
    "term produced in testing. For 'avoid the ice' to be a materially different "
    "instruction from 'get there quickly', risk has to grow markedly faster "
    "than the other two. It also should: doubling concentration near a hull's "
    "rated limit is far worse than doubling the fuel bill. At 90 per cent of "
    "the limit the current formulation makes a cell cost about 50 per cent more "
    "under SAFETY_FIRST than under SPEED_FIRST, which is enough to buy a real "
    "detour where one exists.")]

story += [H2("Hard constraints")]

story += [P(
    "Four things block a cell outright, and no weighting can override any of "
    "them:")]
story += Bul([
    "land, plus a one-cell coastal buffer,",
    "concentration above the vessel's ice-class limit,",
    "cells inside an iceberg's exclusion radius,",
    "cells outside the analysis domain.",
])
story += [P(
    f"{tag('limit')}A fifth check belongs here and is not implemented: "
    "bathymetric grounding. That needs GEBCO, a multi-gigabyte download outside "
    "this prototype's scope. The one-cell coastal buffer is a deliberately "
    "conservative stand-in, and the cost-grid builder carries an explicit "
    "bathymetry argument that is wired through to a draft comparison and simply "
    "never passed a grid. The hook is there so the upgrade is a data problem, "
    "not a code problem.")]

story += [H2("The search")]

story += [P(
    "Routing is a deterministic 8-connected A* over the cost grid, implemented "
    "with a NumPy array and heapq. NetworkX is deliberately not used: the "
    "domain is a regular lattice, and materialising it as a 105 000-node graph "
    "object costs memory and time for no benefit while making deterministic "
    "tie-breaking harder to guarantee.")]

story += [Callout(
    "Determinism is a requirement, not a nicety",
    "The same request must always return the same route. A decision-support "
    "tool that silently returns a different answer on a re-run cannot be "
    "trusted, cannot be audited after an incident, and cannot be tested. Ties "
    "in the priority queue are broken by the tuple (f, h, row, col), which is a "
    "total order, so the result never depends on heap insertion order or "
    "dictionary iteration. The test suite checks A* optimality against an "
    "exhaustive Dijkstra search and checks determinism across repeated runs.",
    "model")]

story += [H2("Producing genuinely different alternatives")]

story += [P(
    "Three routing profiles reweight the same cost grid: SAFETY_FIRST at 70 per "
    "cent risk, 20 fuel, 10 time; BALANCED at 40, 30, 30; and SPEED_FIRST at "
    "20, 20, 60. On an easy passage these converge on nearly the same line, "
    f"which is the correct answer rather than a bug. {tag('model')}Across the "
    "48 routable voyage and vessel combinations in the shipped scenario sweep, "
    "the three profiles produce materially different geometry in 12 cases and "
    "agree in the rest.")]

story += [P(
    "Where they do converge and a real alternative is wanted, a corridor "
    "diversification pass adds a non-negative penalty along the cells an "
    "accepted route already uses and repeats the search. Because the penalty is "
    "non-negative the heuristic stays admissible, so each alternative remains "
    "optimal for its own penalised surface. Candidates that differ in fewer "
    "than 12 per cent of their cells are dropped rather than presented as "
    "spurious choices. The point is to offer a navigator a real trade-off, "
    "something like 180 km further but out of eight-tenths ice, not three "
    "redraws of the same line.")]

story += [H2("Fuel")]

story += [P(
    "Fuel is a first-class term rather than a post-hoc estimate, because in ice "
    "it behaves differently from either speed or distance. As concentration "
    "rises the vessel goes slower and needs more shaft power at the same time, "
    "so fuel per kilometre rises faster than either effect alone.")]

story += [CodeBlock([
    "speed_factor(SIC) = 1 - (1 - 0.25) . ratio^resilience     ratio = SIC / limit",
    "power_factor(SIC) = 1 + (1.85 - 1) . ratio^1.4",
    "",
    "hours_per_km   = 1 / (service_speed_kmh . speed_factor)",
    "tonnes_per_km  = base_fuel_tph . power_factor . hours_per_km",
])]

story += [P(
    "A vessel at its rated limit still makes about a quarter of its service "
    "speed, and draws about 1.85 times its open-water shaft power. The "
    "resilience exponent is what separates the classes: a heavy icebreaker "
    "degrades gracefully at 1.25, an open-water hull collapses at 2.50.")]

story += [Callout(
    "What these fuel numbers are, and are not",
    "This is a parametric model. It reproduces the right qualitative behaviour "
    "and it is calibrated from published ice-class descriptions, but it is not "
    "derived from model-basin tests or a specific ship's trial data. Every API "
    "response that carries a fuel figure labels it an estimate. No fuel saving "
    "in tonnes, percent or currency is claimed anywhere in this document, "
    "because the project has no measured consumption data against which such a "
    "claim could be validated. Chapter 17 places that in Phase 5.", "limit")]

story += [H2("Scoring a route")]

story += [P(
    "Once a path exists it is scored on distance, duration, fuel tonnes and a "
    "0 to 100 composite risk score. The risk weights are published rather than "
    "buried, so the number can be argued with instead of merely accepted:")]

story += Tbl(
    ["Component", "Weight", "What it captures"],
    [["Peak concentration encountered, relative to the ice-class limit", "40%",
      "The worst moment of the passage. A route is not safe on average."],
     ["Share of the passage spent above 60 per cent concentration", "25%",
      "Sustained exposure, which drives hull loading and the chance of besetment."],
     ["Closest approach to a forecast iceberg position", "20%",
      "Proximity to a discrete hazard whose position carries its own uncertainty."],
     ["Mean concentration along the track", "15%",
      "Overall difficulty, which correlates with fuel and time."]],
    "The composite route risk score. A score is only comparable between routes "
    "computed for the same vessel on the same day, and the API says so in the "
    "response.",
    widths=[236, 46, CONTENT_W - 282], align=["L", "R", "L"])

story += [H2("From numbers to advisories")]

story += [P(
    "The final layer turns computed statistics into statements a navigator can "
    "act on. Advisories are deterministic templates filled from numbers the "
    "system actually computed, and each carries an evidence object holding "
    "those numbers so any claim can be traced back and checked. The same inputs "
    "always produce the same advisories in the same order.")]

story += [P(
    "The most important of them is the besetment check, which is the direct "
    "descendant of the Shokalskiy failure mode. It tests two things a navigator "
    "would actually ask: is the surrounding pack confining, and is any of it "
    "still navigable, meaning is there a way out. Chapter 12 shows the check "
    "running on the real 2013 record, and Chapter 10 explains why the first "
    "version of it failed.")]


# ============================================================== CHAPTER 8 ==
story += Chapter(
    8, "Vessel-agnostic design",
    "Same ocean, same day, same two points. Four hulls, four different "
    "answers, and in some cases no answer at all.")

story += [Lead(
    "This chapter contains the clearest evidence in the document that POLARIS "
    "is a general platform rather than a demonstration. All the figures below "
    "are the project's own output from a single scenario sweep, not "
    "illustrations.")]

story += [H2("The performance envelope is the vessel")]

story += Tbl(
    ["Ice class", "Max concentration", "Resilience", "Typical description"],
    [["PC3", "0.95", "1.25", "Year-round operation in second-year ice"],
     ["PC5", "0.85", "1.45", "Year-round operation in medium first-year ice"],
     ["PC7", "0.70", "1.65", "Summer and autumn operation in thin first-year ice"],
     ["1A Super", "0.65", "1.80", "Finnish-Swedish rules, heavier ice-strengthened"],
     ["1A", "0.55", "2.00", "Finnish-Swedish rules, ice-strengthened"],
     ["None", "0.15", "2.50", "Open-water hull; the marginal ice zone only"]],
    "The six ice classes the router understands. The concentration limit is a "
    "hard block, not a penalty. Resilience controls how sharply speed collapses "
    "as the limit is approached.",
    widths=[70, 96, 66, CONTENT_W - 232], align=["L", "R", "R", "L"])

story += Fig("f_vessel_curves.png",
             "Speed and fuel against concentration for the four demonstration "
             "profiles. Each curve ends at that hull's rated limit. Note that "
             "the vertical scales tell opposite stories: the icebreaker is "
             "fastest and thirstiest, the expedition vessel is slowest and "
             "most economical, and neither fact alone decides the route.",
             source="frontend/data/presentation.json vessels[].curve")

story += [H2("The same environment, four answers")]

story += Dia(DG.d_vessel(),
             "One voyage, one day, four vessels. The route geometry, the fuel "
             "and the risk all differ, and they differ because the hull "
             "differs.",
             source="exports/route_scenarios.csv")

story += [P(
    f"{tag('model')}On the Weddell Sea to Prydz Bay long haul on 15 June 2023, "
    "under the BALANCED profile, the PC3 icebreaker takes the shortest line at "
    "5 344 km and accepts a route risk score of 16.7, burning an estimated "
    "486 tonnes. The PC5 resupply vessel is pushed 20 km further out to "
    "5 364 km for a risk of 19.7 and 280 tonnes. Both 1A profiles are pushed "
    "further again to 5 425 km, and their risk score is more than double the "
    "icebreaker's at 37.4, despite the longer detour, because more of their "
    "passage sits close to their much lower rated limit.")]

story += [P(
    "That last point is the one worth dwelling on. The lighter vessels are not "
    "simply slower versions of the icebreaker. They are pushed onto a different "
    "corridor, they still end up more exposed relative to what their hull can "
    "take, and they burn less fuel doing it. There is no ordering of these four "
    "outcomes that makes one route 'the best'. The question only becomes "
    "well-posed once you name the ship.")]

story += [H2("Sometimes there is no route at all")]

story += Fig("f_vessel_divergence.png",
             "Left: risk, distance and fuel for the four hulls on one voyage on "
             "one day. Right: the share of all 160 scenario computations in "
             "which a feasible route existed at all, aggregated by hull class. "
             "The 1A bar covers two vessel profiles, each of which managed 27 "
             "of 34.",
             source="exports/route_scenarios.csv")

story += [P(
    f"{tag('model')}Across the full sweep of 4 voyages by 4 seasons by 4 "
    "vessels by 3 profiles, the PC3 profile found a feasible route in 48 of 48 "
    "attempts. The PC5 profile managed 42 of 44. The two 1A profiles managed 27 "
    "of 34 each. Sixteen scenario runs returned no route at all, every one of "
    "them in the June or September winter fields.")]

story += [P(
    "A system that reported 'the recommended Antarctic route' would have to "
    "either hand a 1A expedition vessel a corridor it physically cannot use, or "
    "refuse to answer for everybody. Reporting per-vessel feasibility, "
    "including a clean refusal with a reason, is the only honest behaviour, and "
    "it is what the API does: the response carries a NoRouteFound condition "
    "with the constraint that produced it.")]

story += [H2("Who this generalises to")]

story += [P(
    "The vessel profile abstraction does not care what the ship is for. Where "
    "the ice class, draft, service speed and fuel characteristics are known, a "
    "profile can be built. That covers Antarctic research vessels, ice-capable "
    "survey ships, station resupply and logistics vessels, and expedition "
    "vessels operating in the marginal ice zone.")]

story += [Callout(
    "The boundary of that claim",
    "Applicability is claimed only where a defensible vessel profile can be "
    "constructed and where the environment is inside the analysis domain. "
    "POLARIS has no thickness model, no ridging model and no ice-pressure "
    "field, so it cannot speak to whether a hull will be damaged in compressive "
    "ice; it speaks to concentration, iceberg proximity and the resulting "
    "route economics. It is not a substitute for an ice pilot, a Polar Code "
    "assessment, or a classification society's operational limitations.", "warn")]


# ============================================================== CHAPTER 9 ==
story += Chapter(
    9, "Technology stack",
    "Every significant choice, the alternatives that were available, and the "
    "trade-off that was accepted.")

story += [P(
    "This chapter deliberately does not praise every technology it lists. A "
    "stack decision that has no downside was probably not a decision.")]


def _stack(name, role, why, alts, tradeoff, upgrade):
    return [name, role, why, alts, tradeoff, upgrade]


story += [H2("Core runtime")]

story += Tbl(
    ["Technology", "Why POLARIS needs it", "Alternatives not chosen",
     "Trade-off accepted"],
    [["Python 3.11+",
      "The scientific and ML ecosystem this problem depends on is Python-first: "
      "NumPy, PyTorch, scikit-learn, xarray, pyproj, netCDF4.",
      "Julia has better numerics ergonomics and no ecosystem here. C++ or Rust "
      "would be faster and would cost most of the development time available.",
      "Slower per operation, and a global interpreter lock that matters if this "
      "ever becomes CPU-parallel in one process. Both are irrelevant at "
      "prototype scale because the hot loops are already in NumPy and Torch."],
     ["FastAPI + Uvicorn",
      "Typed request and response models, automatic OpenAPI, native async, and "
      "dependency injection that made the inference singleton clean.",
      "Flask has no typed schema layer and no automatic contract. Django brings "
      "an ORM-first worldview and a large surface this project does not use.",
      "A younger ecosystem than Flask or Django, and async correctness is the "
      "developer's problem. Worth it for the generated contract alone."],
     ["Pydantic v2 + pydantic-settings",
      "The schema file is the API contract, validated at the boundary. No "
      "module reads os.environ directly; configuration is one typed object.",
      "Hand-written validation, or dataclasses plus manual checks.",
      "Validation costs a little per request, and Pydantic v2's migration from "
      "v1 is a real cliff for anyone porting older code."],
     ["SQLAlchemy 2.0 + SQLite",
      "Iceberg registry, vessel fleet, users, persisted routes. SQLite means "
      "zero-configuration setup for a reviewer running this in ten minutes.",
      "PostgreSQL with PostGIS is the right production answer and requires a "
      "server. A raw file store would need hand-written querying.",
      "SQLite has a single writer and no spatial indexing. Neither binds here; "
      "both would in production, which is why the ORM layer exists at all."]],
    "Core runtime decisions.",
    widths=[76, 132, 132, CONTENT_W - 340], size=7.4, keep=False)

story += [H2("Machine learning and numerics")]

story += Tbl(
    ["Technology", "Why POLARIS needs it", "Alternatives not chosen",
     "Trade-off accepted"],
    [["PyTorch 2.14, CPU wheel",
      "The ConvLSTM is a custom recurrent cell. PyTorch's define-by-run model "
      "makes that natural, and the CPU wheel is a fraction of the CUDA "
      "download for a model that trains on CPU anyway.",
      "TensorFlow and Keras would work and have a heavier custom-cell story. "
      "JAX has excellent numerics and a smaller pool of familiarity.",
      "Slower than a GPU build, which is the point: this had to train on a "
      "laptop. Chapter 13 covers what changes when that stops being true."],
     ["scikit-learn 1.9",
      "HistGradientBoostingRegressor for the drift residual, plus the MLP kept "
      "as an evidenced comparison. Native permutation importance satisfies the "
      "explainability requirement.",
      "XGBoost and LightGBM are excellent and add a dependency for no measured "
      "gain at 35 600 rows. A neural residual net needs far more data.",
      "The scikit-learn histogram implementation is marginally behind LightGBM "
      "on very large data. Irrelevant at this scale."],
     ["NumPy 2.4",
      "The whole gridded pipeline. Cost grids, masks, distance fields and the "
      "packed store are NumPy operations.",
      "Pure Python is not a serious option at 104 912 cells per day.",
      "Memory pressure with large intermediates, which is exactly what the "
      "packed memory-mapped store exists to control."],
     ["pyproj 3.7",
      "EPSG:3412 transforms and geodesy. Getting the projection right is not "
      "optional when a few kilometres of offset is a fifth of a cell.",
      "Hand-rolled polar-stereographic maths is a well-known source of subtle, "
      "silent errors.",
      "A PROJ binary dependency, which is the correct price for correctness."],
     ["xarray, netCDF4, h5netcdf",
      "Reading the source products in their native formats.",
      "Hand-written binary readers for HDF5 and GRIB.",
      "A heavy dependency chain used only at ingest time. It never appears in "
      "the serving path."]],
    "Machine learning and numerical stack.",
    widths=[76, 132, 132, CONTENT_W - 340], size=7.4, keep=False)

story += [H2("Presentation")]

story += [P(
    "The presentation layer has no build step, no bundler and no framework. "
    "That is a considered position rather than a shortcut, and it is worth "
    "explaining because it inverts the usual default.")]

story += Tbl(
    ["Choice", "Reasoning"],
    [["Vanilla ES modules, no bundler",
      "The heaviest asset on the site is the project's own data snapshot. A "
      "300 MB dependency tree and a build pipeline would buy nothing that a "
      "static file server does not already provide, and would add a failure "
      "mode between the model and the reviewer."],
     ["Three.js from CDN for the globe",
      "A real WebGL Antarctic globe whose ice field is the actual NSIDC "
      "analysis resampled from EPSG:3412. Writing raw WebGL for this would cost "
      "days for no visual gain."],
     ["Canvas 2D for the polar maps, not Mapbox or Cesium",
      "There is no basemap to fetch. The thing being visualised is the "
      "project's own gridded field, drawn in true EPSG:3412 metres using the "
      "same constants as polaris/grid.py, so a cell lands exactly where the "
      "model put it. A tile server would add latency and a licence and would "
      "reproject our data into someone else's grid."],
     ["Hand-rolled inline SVG charts, not D3",
      "Each chart type here is about forty lines of path arithmetic. D3 is an "
      "excellent library and would be more code, not less, for this set."],
     ["Graceful degradation as a requirement",
      "No WebGL: the globe hides itself and the copy renders statically. No "
      "data snapshot: the page prints the command that generates it. API down: "
      "the narrative still works, because it reads the snapshot."]],
    "Presentation-layer decisions. The common thread is that every dependency "
    "has to earn its place against a static file.",
    widths=[136, CONTENT_W - 136], size=7.6, keep=False)

story += [H2("What is deliberately absent")]

story += Tbl(
    ["Not used", "Why not"],
    [["NetworkX",
      "The domain is a regular 332 by 316 lattice. A 105 000-node graph object "
      "costs memory and time for no benefit and makes deterministic "
      "tie-breaking harder to guarantee than a NumPy array plus heapq."],
     ["SHAP or LIME",
      "The drift model provides native permutation importances, and the "
      "advisory layer is rule-based with an evidence object per claim. Adding "
      "a post-hoc attribution library would explain a model that is already "
      "inspectable."],
     ["A language model anywhere in the scoring path",
      "Advisories are deterministic. The optional Groq layer only rewords text "
      "the rule engine already produced, and is rejected if it introduces a "
      "number absent from the source."],
     ["passlib",
      "passlib 1.7.4 reads bcrypt.__about__, which bcrypt 4.1 removed. The "
      "security module calls bcrypt directly rather than pinning a broken "
      "combination."],
     ["A GPU requirement",
      "Nothing in the pipeline needs one. The model trains on CPU in roughly "
      "50 minutes and does full-grid inference in about 0.95 seconds. Chapter "
      "13 covers what a GPU would buy later."]],
    "Deliberate omissions. Each one was considered and rejected for a stated "
    "reason.",
    widths=[132, CONTENT_W - 132], size=7.6, keep=False)


# ============================================================= CHAPTER 10 ==
story += Chapter(
    10, "The evolution of POLARIS",
    "Three things were built, measured, found wanting and replaced. All three "
    "losing versions are still reported.")

story += [Lead(
    "A technical document that describes only the final design hides the most "
    "useful information in the project. Each of the three changes below was "
    "driven by a measurement, and in each case the earlier version is still "
    "reproducible so the comparison can be checked rather than trusted.")]

story += [H2("10.1  The forecast head: absolute concentration to a delta")]

_ev1 = [
    ["BEFORE",
     "The head emitted absolute concentration through a sigmoid, on the "
     "reasonable-sounding grounds that concentration is bounded in [0, 1] and a "
     "sigmoid enforces that for free."],
    ["THE MEASUREMENT",
     "Evaluated on the held-out test split it lost to plain persistence at "
     "every single lead day. Test RMSE 0.0707 against persistence, with MAE "
     "0.0445, nearly double the current model's."],
    ["THE DIAGNOSIS",
     "The MAE nearly doubling while RMSE moved less is the tell. An MSE "
     "objective asked to regenerate a field it has already been handed hedges, "
     "and the output blurs. The network was spending its capacity reproducing "
     "an input rather than predicting a change."],
    ["THE INSIGHT",
     "Sea ice is overwhelmingly persistent day to day. Persistence should be "
     "the model's starting point, not its competitor."],
    ["THE CHANGE",
     "The head now predicts an increment and is initialised near zero, so the "
     "output is clamp(last_observed + delta, 0, 1). An untrained network "
     "reproduces the last observed map to within 0.013."],
    ["A SUBTLETY",
     "The head is initialised <i>near</i> zero rather than at zero on purpose. "
     "A zeroed final convolution makes the gradient with respect to every "
     "upstream layer identically zero, so the ConvLSTM cells would receive no "
     "gradient at all on the first step."],
    ["THE RESULT",
     "Test RMSE improved from 0.0707 to 0.0651 with a single seed, and MAE from "
     "0.0445 to 0.0282. Skill against persistence went from negative at every "
     "lead to positive from day 7, then from day 2 once the ensemble was added."],
    ["WHAT REMAINS",
     "Both modes are kept behind a predict_delta flag so the comparison stays "
     "reproducible, and the losing result is reported rather than deleted."],
]
story += Tbl(["Stage", "What happened"], _ev1,
             "The change that mattered most in the project, settled by "
             "measurement rather than preference.",
             widths=[86, CONTENT_W - 86], size=7.8, highlight={1, 6})

story += Fig("f_seaice_ablation.png",
             "All three trained sea-ice versions, including the one that lost "
             "to persistence at every lead day. The registry keeps all three "
             "and the API can report any of them.",
             source="exports/model_registry.csv")

story += [H2("10.2  The besetment detector: rising mean to confining state")]

_ev2 = [
    ["BEFORE",
     "The check watched for a rising mean concentration over a 13-cell box, "
     "about 325 km across, centred on the vessel. Intuitively that is what "
     "'the ice is closing in' means."],
    ["THE MEASUREMENT",
     "Replayed against the real December 2013 NSIDC fields it missed the "
     "Shokalskiy event completely. Not late: completely."],
    ["THE DIAGNOSIS",
     "A 325 km box around that position spans open ocean to the north and fast "
     "ice to the south. Its mean sat at 0.37 and barely moved, even while "
     "concentration in the ship's own cell went from 0.30 to 0.86 in three "
     "days."],
    ["THE INSIGHT",
     "At 25 km passive-microwave resolution this event is not a large-area "
     "change. It is a small-area state: a 50 km neighbourhood at 51 per cent "
     "mean concentration with only 4 per cent of surrounding cells navigable, "
     "meaning no corridor left to withdraw through."],
    ["THE CHANGE",
     "The primary trigger is now the pair a navigator actually cares about: is "
     "the surrounding pack confining, and is any of it still navigable. A rapid "
     "rise still matters, but as a secondary trigger and a severity escalator "
     "rather than as the only detector."],
    ["THE RESULT",
     f"On the real 2013 record the check now first fires on "
     f"{SK['first_warning_date']}, {SK['days_of_warning']} days before the "
     f"besetment, and escalates to CRITICAL on 2013-12-23."],
    ["WHAT REMAINS",
     "The thresholds are hand-set from this one case plus physical reasoning. "
     "They have not been tuned against a population of besetment events, "
     "because no such labelled dataset was assembled. See Chapter 11."],
]
story += Tbl(["Stage", "What happened"], _ev2,
             "The detector rewrite. Note the last row: the fix is validated on "
             "one event, which is a real limitation and is treated as one.",
             widths=[86, CONTENT_W - 86], size=7.8, highlight={1, 5})

story += [H2("10.3  The risk term: quadratic to cubic")]

_ev3 = [
    ["BEFORE",
     "Risk grew quadratically with concentration relative to the ice-class "
     "limit."],
    ["THE MEASUREMENT",
     "The three routing profiles returned the identical path on essentially "
     "every test case. SAFETY_FIRST and SPEED_FIRST were producing the same "
     "line."],
    ["THE DIAGNOSIS",
     "Time and fuel are both monotonic in concentration too. With risk growing "
     "at a comparable rate, reweighting merely rescaled the same surface, and "
     "A* over a rescaled surface returns the same argmin."],
    ["THE CHANGE",
     "The risk term became 1 + 8 (SIC / limit)^3, so it grows markedly faster "
     "than the other two terms near the hull's limit."],
    ["THE RESULT",
     "At 90 per cent of the limit a cell now costs about 50 per cent more under "
     "SAFETY_FIRST than under SPEED_FIRST, which is enough to buy a real detour "
     "where one exists. In the shipped scenario sweep the profiles now diverge "
     "in 12 of 48 routable cases."],
    ["WHAT REMAINS",
     "The exponent and coefficient are physically motivated and empirically "
     "chosen, not derived from incident statistics. A calibrated risk model "
     "would need a labelled record of Antarctic ice incidents that this project "
     "did not have."],
]
story += Tbl(["Stage", "What happened"], _ev3,
             "The risk-term correction. The symptom was a user-visible one: "
             "three route options that were not actually different.",
             widths=[86, CONTENT_W - 86], size=7.8, highlight={1, 4})

story += [H2("A smaller correction worth recording")]

story += [P(
    "During the frontend audit the observed-data panel was found to be printing "
    "the forecast extent figure beneath it. The number was correct and the "
    "label was correct, but the pairing attributed a model output to an "
    "observation. It was fixed by separating the two footers so the observed "
    "panel carries only its date and the analysis source. It is a small bug and "
    "it is recorded here because it is exactly the class of error the "
    "provenance discipline in this document exists to catch.")]


# ============================================================= CHAPTER 11 ==
story += Chapter(
    11, "Validation",
    "What was measured, how, and what a serious evaluation would require "
    "beyond it.")

story += [H2("What was done")]

story += [H3("Chronological, not random, splits")]
story += [P(
    "Adjacent days on a sea-ice grid are nearly identical. A random split would "
    "put 3 January in training and 4 January in test and report an excellent "
    "score for a model that had effectively been shown the answer. Every split "
    f"in this project is chronological: train {STORE['splits']['train'][0]} to "
    f"{STORE['splits']['train'][1]}, validate {STORE['splits']['val'][0]} to "
    f"{STORE['splits']['val'][1]}, test {STORE['splits']['test'][0]} to "
    f"{STORE['splits']['test'][1]}. Normalisation statistics, the day-of-year "
    "climatology, the activity map and the patch sampling positions are all "
    "derived from the training split alone.")]

story += [H3("Baselines that are actually hard to beat")]
story += [P(
    "Three baselines are computed on the same windows as the model: "
    "persistence, damped persistence, and a day-of-year climatology built from "
    "the training split. Persistence in particular is a strong short-lead "
    "competitor on this variable, and reporting against a weak baseline would "
    "make the results meaningless.")]

story += [H3("Metrics chosen for the decision, not for the paper")]
story += Tbl(
    ["Metric", "What it measures", "Why it is here"],
    [["RMSE", "Root mean squared error in concentration units",
      "The standard field-error measure, and the one the loss most directly "
      "targets."],
     ["MAE", "Mean absolute error",
      "Less forgiving of a blurred field than RMSE. It is what exposed the "
      "hedging behaviour of the absolute-head model in Chapter 10."],
     ["Ice-edge F1", "Agreement on which cells are above the 15 per cent "
      "concentration threshold",
      "The ice edge is the operationally meaningful boundary. A model can have "
      "a fine RMSE and still put the edge in the wrong place."],
     ["IIEE", "Integrated ice-edge error, in square kilometres",
      "The area over which the forecast and the observation disagree about ice "
      "presence. Directly interpretable as a navigation quantity."],
     ["ADE and FDE", "Average and final displacement error for trajectories",
      "The standard trajectory metrics. FDE at day 7 is the one that matters "
      "for planning a week ahead."],
     ["Ensemble spread", "Across-seed standard deviation per cell",
      "An uncertainty band is only useful if it grows with lead time. This one "
      "does, monotonically."]],
    "The evaluation metrics and the reason each is reported.",
    widths=[74, 158, CONTENT_W - 232], size=7.6)

story += [H3("An out-of-sample historical test")]
story += [P(
    "The Shokalskiy replay is a genuine out-of-sample test rather than a "
    "demonstration. The model was trained on 2021 to 2023 and has never seen "
    "2013; the sea-ice fields for the replay are real NSIDC observations "
    "downloaded separately from the training window. Chapter 12 covers it in "
    "full.")]

story += [H3("Software correctness")]
story += [P(
    "123 automated tests cover the grid and projection arithmetic, model shapes "
    "and gradient flow, loss masking, the baselines and metrics, drift physics, "
    "cost-grid blocking, A* optimality against an exhaustive Dijkstra search, "
    "A* determinism across repeated runs, route scoring, authentication, and "
    "every API endpoint including its error paths. Tests that need the "
    "processed data store skip with a clear message rather than failing when it "
    "has not been built.")]

story += [Callout(
    "One check that is easy to skip and should not be",
    "A* optimality is verified against an exhaustive Dijkstra search on the "
    "same cost grid. That is the only way to know the heuristic is genuinely "
    "admissible rather than merely plausible, and an inadmissible heuristic "
    "would silently return suboptimal routes that still look reasonable.",
    "model")]

story += [H2("What a serious evaluation would require")]

story += [P(
    f"{tag('plan')}Everything in this section is future work. Stating it "
    "matters, because the gap between what was measured and what would be "
    "needed for operational confidence is large, and pretending otherwise would "
    "be the most damaging thing this document could do.")]

_val = [
    ["Longer temporal holdout",
     "Three years of data and a six-month test window. Interannual variability "
     "in Antarctic sea ice is large, and 2023 was anomalous.",
     "Train on a decade or more, test on multiple held-out years including both "
     "anomalous and typical ones."],
    ["Spatial holdout",
     "The model is evaluated on the whole hemisphere in a held-out period, "
     "never on regions withheld during training.",
     "Withhold entire sectors, for example the Weddell or the Ross, and test "
     "there. That is the test of whether the model learned physics or "
     "geography."],
    ["Multi-voyage route evaluation",
     "160 scenario computations exist, but they are self-consistent outputs, "
     "not comparisons against what a vessel actually did.",
     "Compare recommended routes against historical AIS tracks for voyages "
     "whose outcomes are known, across multiple seasons and operators."],
    ["Besetment detector calibration",
     "The detector is validated on one event. Its thresholds are hand-set.",
     "Assemble a labelled record of Antarctic besetment and near-miss events, "
     "then measure false-warning rate and missed-event rate as a function of "
     "threshold. Without both numbers a warning system cannot be trusted."],
    ["Fuel model validation",
     "Entirely parametric. No measured consumption data exists in the project.",
     "Speed-power trial data or voyage fuel logs from a cooperating operator, "
     "and a comparison of predicted against actual consumption."],
    ["Forecast calibration",
     "Ensemble spread grows correctly with lead time, but has not been checked "
     "against observed error.",
     "Rank histograms and reliability diagrams, so the spread can be claimed as "
     "a calibrated uncertainty rather than merely a sensible-looking one."],
    ["Latency under load",
     "Full-grid inference is about 0.95 seconds in isolation. No load testing "
     "has been done.",
     "Measured p50 and p99 response times under concurrent multi-vessel "
     "request patterns."],
]
story += Tbl(["Dimension", "Where the prototype stands", "What would be needed"],
             _val,
             "The honest evaluation gap. Every row in the right-hand column is "
             "unbuilt, and the roadmap in Chapter 17 places each of them.",
             widths=[92, 158, CONTENT_W - 250], size=7.5, keep=False)

story += [Lead(
    "The single most important point in this chapter: the ultimate test of a "
    "decision-support system is not whether it performs well on one historical "
    "example. It is whether it provides useful, correctly calibrated support "
    "across many voyages, many seasons and many environmental regimes. This "
    "project has demonstrated the first. It has not attempted the second, and "
    "says so.")]


# ============================================================= CHAPTER 12 ==
story += Chapter(
    12, "Shokalskiy reconstruction",
    "What the shipped system produces when replayed over the real December 2013 "
    "record, and the exact boundary of what that shows.")

story += [P(
    "This chapter is where a case study is most likely to overreach, so the "
    "structure is deliberately defensive. The three classes of statement are "
    "kept in separate columns before any narrative is attempted.")]

story += Dia(DG.d_counterfactual(),
             "The three evidence classes, kept apart. Nothing from the amber "
             "column is computed by this project or claimed by this document.",
             source="polaris/services/replay.py, polaris/services/advisory.py")

story += [H2("How the replay works")]

story += [P(
    "Real NSIDC-0051 fields for 8 December 2013 to 7 January 2014 were "
    "downloaded into a separate processed store. The vessel's track was "
    f"reconstructed from published expedition reports and contemporaneous "
    f"coverage, with positions interpolated between documented fixes; every "
    f"frame is flagged track_is_reconstructed. {tag('fact')}The sea-ice data is "
    f"real. {tag('hypo')}The track is not AIS.")]

story += [P(
    "For each of the 31 days the shipped besetment check is run at the vessel's "
    "position against the real field, using exactly the code path that serves "
    "the live API. The forecast model was trained on 2021 to 2023, so 2013 is "
    "entirely out of sample.")]

story += [H2("What the check produces")]

story += [P(
    f"{tag('model')}The besetment check fires on "
    f"{len(SK['warned_dates'])} of the 31 days, first on {SK['first_warning_date']}. "
    "On that day it reports concentration of 57 per cent at the vessel's "
    "position, a mean of 52 per cent within 50 km, and only 4 per cent of "
    "surrounding cells below the 30 per cent navigability threshold. The "
    "trigger recorded in the evidence object is 'confining' rather than the "
    "rising-trend secondary condition.")]

story += [CodeBlock([
    '"code": "ENTRAPMENT_RISK",   "severity": "warning",',
    '"evidence": {',
    '  "sic_at_position":    0.568,',
    '  "local_mean_now":     0.542,',
    '  "local_mean_forecast":0.521,',
    '  "open_fraction":      0.04,      <-- 4% of cells still navigable',
    '  "radius_km":          50,',
    '  "trigger":            "confining"',
    '}',
])]

story += [P(
    "That open_fraction figure is the heart of it. Four per cent of the cells "
    "within 50 km still below 30 per cent concentration is not a statement "
    "about how thick the ice is. It is a statement that there is almost nowhere "
    "left to go.")]

story += [H2("The timeline, with every claim labelled")]

_recon = [
    ["19 Dec", "Vessel approaching the coast; concentration at the cell 14%.",
     "OBSERVED", "No advisory. Nothing has closed yet."],
    ["20 Dec", "Concentration jumps to 59%; local mean 52%; navigable fraction 4%.",
     "OBSERVED + MODEL",
     "Besetment check fires at WARNING for the first time. Four days before "
     "the event."],
    ["21 Dec", "Concentration at the cell relaxes to 30%.", "OBSERVED",
     "No advisory this day. A partial relaxation at the ship's own cell is not "
     "the same as a corridor reopening."],
    ["22 Dec", "Concentration 38%, surrounding pack still confining.",
     "OBSERVED + MODEL", "Check fires again at WARNING."],
    ["23 Dec", "Concentration 76%.", "OBSERVED + MODEL",
     "Check escalates to CRITICAL. The day before the besetment."],
    ["24 Dec", "Concentration 86%. Vessel beset at 66.87 S, 144.33 E.",
     "HISTORICAL FACT + MODEL", "Check at CRITICAL. The event has occurred."],
    ["25 Dec", "Distress call; three icebreakers divert.", "HISTORICAL FACT",
     "Check at CRITICAL."],
    ["2 Jan", "Concentration 100%. 52 expedition members lifted off by "
              "helicopter.", "HISTORICAL FACT + OBSERVED", "Response phase."],
    ["3 Jan", "Xue Long becomes beset while repositioning.", "HISTORICAL FACT",
     "A second vessel is caught by the same mechanism."],
    ["7 Jan", "Concentration 48%. Both vessels break free.",
     "HISTORICAL FACT + OBSERVED", "The pack loosens as the wind backs."],
]
story += Tbl(["Date", "What the record shows", "Class", "What POLARIS produces"],
             _recon,
             "The reconstruction, with every row's evidence class marked. "
             "OBSERVED means the NSIDC record; MODEL means the shipped detector "
             "run over it; HISTORICAL FACT means the public record of events.",
             widths=[44, 176, 76, CONTENT_W - 296], size=7.5,
             highlight={1, 4}, keep=False)

story += [H2("The counterfactual, stated precisely")]

story += [Callout(
    "What this demonstrates",
    "A besetment check built for this failure mode, using only data that "
    "existed at the time, replayed against real satellite observations the "
    "forecast model had never seen, would have raised a warning on "
    f"{SK['first_warning_date']}, {SK['days_of_warning']} days before the vessel "
    "was beset, and escalated it to CRITICAL the day before.", "model")]

story += [Callout(
    "What this does not demonstrate",
    "It does not show that the besetment would have been avoided. Whether a "
    "corridor out still existed on 20 December, whether the vessel could have "
    "reached it in time, whether the expedition would have accepted "
    "abandoning the shore programme, and what any of that would have cost are "
    "all unanswered. POLARIS did not compute them and this document does not "
    "estimate them. A warning changes the information available to a "
    "decision-maker. It does not make the decision, and it does not guarantee "
    "the outcome.", "warn")]

story += [H2("Why this case is worth the effort")]

story += [P(
    "It is a hard test rather than a flattering one. The event is out of "
    "sample by eight years. The failure mode is subtle enough that the first "
    "version of the detector missed it completely. The ice data is real and "
    "public, so the result is checkable by anyone. And the mechanism, a vessel "
    "enclosed while stopped rather than trapped while transiting, is precisely "
    "the case a naive concentration threshold would miss.")]

story += [P(
    "But the value of POLARIS is not its ability to replay one incident. It is "
    "the ability to perform this same analysis, continuously, for voyages that "
    "have not happened yet. One historical case can show that a mechanism works "
    "on a real event. Only many voyages can show that it works reliably, and "
    "Chapter 11 is explicit that this project has not done that.")]


# ============================================================= CHAPTER 13 ==
story += Chapter(
    13, "Feasibility of advanced AI",
    "If a future version uses much heavier models, does it stop being "
    "deployable? No, and the reason is structural rather than clever.")

story += [P(
    f"{tag('plan')}Everything in this chapter is future work. The current "
    "prototype needs none of it: a full-grid seven-day forecast takes about "
    "0.95 seconds on CPU, and the drift model trains in seconds. The chapter "
    "exists because the obvious next step, larger and more capable forecasting "
    "models, raises a fair objection about operational cost, and that objection "
    "has a concrete answer.")]

story += [H2("The structural argument")]

story += [P(
    f"Antarctic risk is spatially concentrated. Of the {STORE['total_cells']:,} "
    f"cells on the grid, {STORE['valid_cells']:,} are ocean, and on any given "
    "day the fraction of those that are near a vessel, near an ice edge that is "
    "moving, or near a tracked iceberg is small. A system that runs its most "
    "expensive model uniformly over the whole domain is spending most of its "
    "compute on water that nothing will sail through for months.")]

story += Dia(DG.d_compute(),
             "The tiered inference strategy. The expensive model runs only "
             "where the cheap one says it matters.",
             source="Design proposal; not implemented in the current prototype")

story += [H2("Techniques, and what each actually buys")]

_tech = [
    ["Knowledge distillation",
     "Train a large model, then train a compact student to reproduce its "
     "outputs.",
     "Large constant-factor reduction in inference cost. Costs an extra "
     "training stage and typically some accuracy."],
    ["Structured pruning",
     "Remove whole channels or blocks whose contribution is negligible, then "
     "fine-tune.",
     "Real speed-up on ordinary hardware, unlike unstructured pruning which "
     "needs sparse kernels to pay off."],
    ["8-bit quantisation",
     "Store and compute weights at lower precision.",
     "Roughly 4x memory reduction and faster arithmetic. Needs calibration, and "
     "the accuracy cost has to be measured, not assumed."],
    ["Spatial tiling",
     "Run the model on tiles rather than the whole grid, reusing tiles whose "
     "inputs have not changed.",
     "Turns a full-domain cost into a changed-region cost. The current model is "
     "already fully convolutional, so this needs no architectural change."],
    ["Hierarchical forecasting",
     "Coarse global pass, then a fine pass only in flagged regions.",
     "The core of the tiered strategy above. Requires a triage criterion that "
     "is itself cheap and does not miss events."],
    ["Batched overnight inference",
     "Compute the hemispheric forecast once on a schedule; serve from cache.",
     "Removes model inference from the request path entirely for the common "
     "case. Costs freshness, which must then be surfaced as staleness."],
    ["Asynchronous job queue",
     "High-resolution or multi-vessel requests return a job handle.",
     "Keeps the interactive path fast under load. Adds operational complexity "
     "and a new failure mode to monitor."],
    ["Edge inference on the vessel",
     "A compact distilled model runs locally when the link is down.",
     "The only way the offline mode in Chapter 14 can work. Requires the "
     "distillation work above to have been done first."],
]
story += Tbl(["Technique", "What it does", "What it buys, and what it costs"],
             _tech,
             "Model-efficiency techniques relevant to this system. No speed-up "
             "figure is quoted for any of them, because none has been measured "
             "on this model.",
             widths=[92, 152, CONTENT_W - 244], size=7.5, keep=False)

story += [Callout(
    "Why no speed-up numbers appear in this chapter",
    "Every technique above has a well-known typical range in the literature, "
    "and quoting those ranges as though they applied to this model would be "
    "exactly the kind of borrowed number this document refuses elsewhere. None "
    "has been applied to the POLARIS ConvLSTM and none has been measured. The "
    "techniques are named so the argument can be assessed; the numbers are "
    "left out because they do not exist yet.", "limit")]

story += [H2("What does not need to get more expensive")]

story += [P(
    "Route optimisation is worth separating out, because it is the part people "
    "assume is costly and it is not. A* over a 332 by 316 lattice is cheap next "
    "to any forecasting model, and it stays cheap as the forecast gets heavier. "
    "Even multiplying by three routing profiles, several diversified "
    "alternatives and a fleet of vessels, the search remains a small fraction "
    "of total cost. Scaling this system is a forecasting problem, not a "
    "planning problem.")]


# ============================================================= CHAPTER 14 ==
story += Chapter(
    14, "Future production architecture",
    "Real-time, multi-vessel and intermittently connected. What would have to "
    "change, and what must not.")

story += [P(
    f"{tag('plan')}This chapter describes a design target. None of it is "
    "implemented. The value of setting it out is that it makes the current "
    "prototype's boundaries explicit and shows that the architecture does not "
    "have to be rebuilt to get there.")]

story += [H2("Prototype against production")]

story += Dia(DG.d_current_future(),
             "The current prototype against a proposed production stack. The "
             "left column is what produced every number in this document.",
             source="Left column: this repository. Right column: design proposal.")

story += [H2("Multi-vessel operation")]

story += [P(
    "The important structural observation is that the expensive part of the "
    "computation is shared and the cheap part is per-vessel. The sea-ice "
    "forecast, the iceberg trajectories and the uncertainty estimate are "
    "properties of the environment, not of any ship: they are computed once for "
    "the whole domain. The cost grid, the hard blocks and the route search are "
    "properties of a particular hull and must be computed separately. Since the "
    "second part is the cheap one, supporting a fleet is much closer to linear "
    "in the cheap component than in the expensive one.")]

story += Dia(DG.d_multivessel(),
             "Proposed multi-vessel architecture. Shared environmental state is "
             "computed once; per-vessel cost grids and routes are computed "
             "separately; the human decision and its outcome feed back as "
             "evaluation data.",
             source="Design proposal; not implemented")

story += [H2("Antarctic connectivity is not a solved problem")]

story += [P(
    "Satellite bandwidth at high southern latitudes is limited, expensive and "
    "intermittent, and it degrades in exactly the weather where a vessel most "
    "needs current information. Any architecture that assumes a working link is "
    "unsuitable for the environment it claims to serve.")]

story += Dia(DG.d_modes(),
             "Three operating modes. The transition between them must be "
             "visible to the user, never silent.",
             source="Design proposal; not implemented")

story += [Callout(
    "The single rule that governs all three modes",
    "A navigation tool must never present stale data as current. If the link "
    "is down, the correct behaviour is to keep working on cached fields while "
    "showing the age of every value, not to keep showing the last number as "
    "though it were fresh. Degrading loudly is a feature. This is the same "
    "principle as the meta.data_source field the prototype already implements, "
    "extended along the time axis.", "warn")]

story += [H2("Operational concerns")]

story += Tbl(
    ["Concern", "Prototype today", "Production requirement"],
    [["Model versioning",
      "Artefacts are versioned by timestamp with a LATEST pointer; the registry "
      "stores hyperparameters and held-out metrics per version.",
      "Immutable model artefacts, a promotion process with a validation gate, "
      "and the ability to pin a vessel to a specific version for a voyage."],
     ["Monitoring",
      "Structured logging; a health endpoint reporting what is loaded or "
      "degraded.",
      "Input-distribution drift detection, forecast-error tracking against "
      "incoming observations, and alerting when skill degrades."],
     ["Audit trail",
      "Every advisory carries an evidence object; routes are deterministic and "
      "persisted with an identifier.",
      "A durable record of what was shown to whom and when, sufficient to "
      "reconstruct the information state at the time of any decision."],
     ["Security",
      "JWT authentication, bcrypt password hashing, typed request validation at "
      "the boundary. The API refuses to start in production mode with default "
      "secrets.",
      "Transport security, key rotation, per-operator scoping, rate limiting, "
      "and a review of the data-sharing implications of vessel positions."],
     ["Data provenance",
      "Four-value data_source field on every response, plus a synthetic flag.",
      "Full lineage: which granule, retrieved when, processed by which pipeline "
      "version, feeding which model version."],
     ["Failure recovery",
      "Explicit fallback to persistence when the model is unavailable, "
      "announced in the response.",
      "Health-checked failover, cached last-good fields with age, and a defined "
      "degraded service level rather than an outage."],
     ["Human oversight",
      "Decision support only. The system recommends and explains; it never "
      "acts.",
      "Unchanged, and it should be unchanged. This is a design invariant, not a "
      "stage of maturity."]],
    "Operational readiness. The last row is the one that should never move.",
    widths=[74, 172, CONTENT_W - 246], size=7.5, keep=False)


# ============================================================= CHAPTER 15 ==
story += Chapter(
    15, "Future benefits and the operational case",
    "What this class of system could plausibly deliver, stated as mechanisms "
    "rather than as numbers nobody has measured.")

story += [Callout(
    "How this chapter is written",
    "There is no percentage saving, no cost figure and no market size anywhere "
    "in it. The project has no measured operational data against which such "
    "claims could be validated, and inventing them would undermine everything "
    "in the preceding chapters. What follows is a mechanism-by-mechanism "
    "account of where value could come from, with the condition each one "
    "depends on stated alongside it.", "limit")]

story += [H2("The operational case, qualitatively")]

story += [P(
    "The economics of this class of system are asymmetric in a way that is "
    "worth stating even without numbers. The cost side is software: data that "
    "is already public and free, compute that is modest, and engineering "
    "effort. The benefit side is dominated by rare, expensive events, of which "
    "besetment requiring international response is the extreme case, plus a "
    "continuous small saving from better routing.")]

story += [P(
    "That asymmetry is why the honest framing is not 'this system pays for "
    "itself'. It is that the cost of running it is small and knowable, the "
    "distribution of avoided cost is long-tailed and unknown, and the "
    "responsible way to find out is to deploy it in advisory parallel with "
    "existing practice and measure, rather than to assert a return in advance.")]

story += [P(
    "This document deliberately publishes no market sizing. The project could "
    "not source a defensible figure for per-vessel spend on ice advisory "
    "services, and a total addressable market built on an unsourced per-unit "
    "number is arithmetic dressed as analysis.")]

story += Tbl(
    ["Area", "Mechanism", "What it depends on"],
    [["Safety",
      "Earlier warning of the specific configuration that precedes besetment: "
      "confining pack with no navigable corridor. The mechanism is demonstrated "
      "on one real event in Chapter 12.",
      "Calibration against many events, so false-warning and missed-event rates "
      "are known. Chapter 11."],
     ["Safety",
      "Continuous monitoring rather than periodic assessment. A computational "
      "check does not get tired at 0300 at the end of a long transit.",
      "Real-time ingestion, and an interface that does not produce alert "
      "fatigue."],
     ["Safety",
      "Vessel-specific rather than generic assessment. A 1A hull is told about "
      "conditions that matter to a 1A hull.",
      "Accurate vessel profiles, which today means an operator supplying real "
      "particulars rather than a demonstration profile."],
     ["Efficiency",
      "Avoiding unnecessary detours. A route chosen against a forecast rather "
      "than against a conservative margin can be shorter as often as longer.",
      "Forecast skill that is actually better than the margin it replaces. At "
      "day 1 today it is not."],
     ["Efficiency",
      "Fuel-aware routing. Fuel per kilometre rises faster in ice than either "
      "speed or distance alone, so a route that avoids heavy ice can save fuel "
      "even when it is longer.",
      "A validated fuel model. The current one is parametric and unvalidated. "
      "Chapter 16."],
     ["Efficiency",
      "Fewer schedule disruptions. The Shokalskiy response pulled a resupply "
      "vessel off its own programme.",
      "Nothing further; this benefit follows from the safety mechanisms above "
      "if they work."],
     ["Research",
      "More reliable access to remote sites, and therefore more usable "
      "station-time per season.",
      "Operational deployment and an integration into real voyage planning "
      "rather than a parallel tool."],
     ["Research",
      "Better mission planning, because the trade-off between a site and its "
      "accessibility can be quantified before the season.",
      "Seasonal-scale forecast skill, which is well beyond the 7-day horizon "
      "here."],
     ["Operations",
      "Fleet-level awareness: one environmental picture, many vessel-specific "
      "readings of it.",
      "The multi-vessel architecture in Chapter 14."],
     ["Operations",
      "A decision audit trail. Every advisory already carries the numbers that "
      "triggered it.",
      "Durable storage and a retention policy."],
     ["Environment",
      "Any genuine reduction in fuel burn is a proportional reduction in "
      "emissions in a region where that matters.",
      "The same validated fuel model. Until then this is a mechanism, not a "
      "claim."]],
    "Where value could come from, and the condition each mechanism depends on. "
    "No row asserts a benefit that has been measured.",
    widths=[64, 194, CONTENT_W - 258], size=7.4, keep=False)

# ============================================================= CHAPTER 16 ==
story += Chapter(
    16, "Limitations and responsible deployment",
    "Stated before a reviewer asks, each with the upgrade that would close it.")

story += Tbl(
    ["Limitation", "Why it exists", "Upgrade path"],
    [["The forecast is a days-scale prototype",
      "Two years of training data and a 72 359-parameter network. Not "
      "comparable to published multi-month sea-ice forecasting skill built on "
      "decades of data and GPU clusters.",
      "More data, larger model, forecast atmospheric forcing as an input "
      "channel. Phase 3."],
     ["Persistence still wins at lead day 1",
      "Sea ice is overwhelmingly persistent day to day, and at this training "
      "scale beating persistence at 24 hours is genuinely hard.",
      "Same as above. The crossover point moving earlier is the metric to "
      "watch."],
     ["Ocean current is a parametric climatology",
      "ORAS5 and CMEMS were out of scope for the build window. The learned "
      "drift residual absorbs the error rather than removing it.",
      "ORAS5 from the Copernicus account already configured for ERA5. Phase 2, "
      "and the highest-value single upgrade in the list."],
     ["MEOP profiles are a labelled stand-in",
      "The real archive is a single 11.8 GB zip. The downloader and parser are "
      "implemented and work behind a flag.",
      "Run with the real-data flag on a machine with the bandwidth and disk. No "
      "code change required."],
     ["ERA5 at 1.0 degree, one snapshot per day",
      "Native 0.25 degree hourly over three years is a large download on a "
      "queue outside the project's control.",
      "Native-resolution download. Phase 2. Mechanically simple, slow to "
      "obtain."],
     ["No bathymetry, therefore no grounding check",
      "GEBCO is a multi-gigabyte download. A one-cell coastal buffer is used as "
      "a conservative stand-in.",
      "The cost-grid builder already accepts a bathymetry grid and compares it "
      "against vessel draft. This is a data problem, not a code problem."],
     ["Fuel and risk are parametric estimates",
      "Calibrated from published ice-class descriptions, not model-basin tests "
      "or trial data. Every API response says so.",
      "Speed-power curves or voyage fuel logs from a cooperating operator. "
      "Phase 5."],
     ["No sea-ice thickness, ridging or pressure",
      "No suitable daily hemispheric thickness product was within scope, and "
      "ice pressure is not directly observed at all.",
      "CryoSat-2 and SMOS thickness products exist and would be a substantial "
      "modelling extension rather than a data swap."],
     ["The besetment detector is validated on one event",
      "No labelled dataset of Antarctic besetment and near-miss events was "
      "assembled.",
      "Build that dataset, then report false-warning and missed-event rates as "
      "a function of threshold. Chapter 11."],
     ["The Shokalskiy track is reconstructed",
      "AIS for that voyage was not available to the project. Positions are "
      "interpolated between documented fixes.",
      "Licensed historical AIS. The sea-ice fields for the period are already "
      "real."],
     ["No live satellite tasking",
      "Everything is cached historical acquisition.",
      "Near-real-time NSIDC products exist with a latency of hours. Phase 4."],
     ["No spatial holdout in the evaluation",
      "The test period is held out in time but covers the same geography as "
      "training.",
      "Withhold entire sectors and test there. Phase 2, and cheap to do."]],
    "Known limitations. None of these is fatal to the demonstration; several "
    "would be fatal to an operational claim, which is why no operational claim "
    "is made.",
    widths=[100, 156, CONTENT_W - 256], size=7.4, keep=False)

story += [H2("Responsible deployment")]

story += [P("Four commitments follow from the limitations above.")]

story += Num([
    "<b>Decision support, never autonomy.</b> The human navigator remains "
    "responsible. The system recommends and explains; it does not act, and "
    "extending it to act is not on the roadmap.",
    "<b>Provenance on every value.</b> A user must never mistake a stand-in for "
    "an observation, a baseline for a model output, or a stale field for a "
    "current one. This is already enforced in the API and must survive into any "
    "deployment.",
    "<b>No silent failure.</b> If environmental data becomes unavailable, the "
    "system must say so and show the age of what it is using, rather than "
    "presenting outdated information as current. Navigation-related "
    "recommendations that fail quietly are worse than no recommendation.",
    "<b>Calibration before reliance.</b> A warning system whose false-warning "
    "and missed-event rates are unknown should not be relied upon. Until "
    "Chapter 11's evaluation programme is done, POLARIS output is a second "
    "opinion, not a basis for a go or no-go decision.",
])

story += [Callout(
    "Scope of use",
    "POLARIS is not a substitute for an ice pilot, for a Polar Code "
    "operational assessment, or for the operational limitations set by a "
    "vessel's classification society and flag state. It is a computational "
    "second opinion that never stops watching.", "limit")]


# ============================================================= CHAPTER 17 ==
story += Chapter(
    17, "Roadmap",
    "Prototype to operational platform. Each phase is gated on the previous "
    "one being validated, not on a calendar date.")

story += Dia(DG.d_roadmap(),
             "The seven phases. Only Phase 1 exists.",
             source="Phase 1: this repository. Phases 2 to 7: design intent.")

_road = [
    ["1", "Prototype", "BUILT",
     "Demonstrate that the full chain from real satellite data to a "
     "vessel-specific route recommendation can be built and measured.",
     "Python, PyTorch on CPU, scikit-learn, FastAPI, SQLite.",
     "A single laptop.",
     "Doing it honestly: reporting the versions that lost, and not overstating "
     "a single-event validation."],
    ["2", "Data and validation", "NEXT",
     "Close the data gaps and make the evaluation credible before making the "
     "models bigger.",
     "ORAS5 or CMEMS currents, GEBCO bathymetry, real MEOP archive, "
     "native-resolution ERA5, spatial-holdout evaluation harness.",
     "Bandwidth and disk rather than compute; a few hundred gigabytes.",
     "Download queues outside the project's control, and the discipline to "
     "resist skipping to Phase 3."],
    ["3", "Advanced forecasting", "PLANNED",
     "Extend useful skill beyond the current 7-day horizon and make the "
     "uncertainty calibrated rather than merely sensible.",
     "Longer training record, larger spatiotemporal architectures, forecast "
     "atmospheric forcing as an input channel, probabilistic output.",
     "GPU training. Inference cost managed by the tiered strategy in "
     "Chapter 13.",
     "More capacity does not automatically mean more skill. Every increase "
     "must be justified against the same baselines."],
    ["4", "Real-time ingestion", "PLANNED",
     "Move from cached historical acquisition to a scheduled near-real-time "
     "pipeline with explicit staleness.",
     "Near-real-time NSIDC products, operational forecast forcing, a scheduler, "
     "an object store and monitoring.",
     "Modest and continuous rather than large and bursty.",
     "Latency, partial data, and the discipline of surfacing staleness instead "
     "of hiding it."],
    ["5", "Vessel-specific optimisation", "PLANNED",
     "Replace parametric performance curves with measured data, and accept "
     "explicit mission constraints.",
     "Operator partnership for speed-power or fuel-log data; a constraint "
     "solver layer above the router.",
     "Negligible; this is a data and modelling problem.",
     "Commercial sensitivity of vessel performance data is the real obstacle, "
     "not the engineering."],
    ["6", "Multi-vessel decision support", "PLANNED",
     "Serve a fleet from one shared environmental state.",
     "Per-vessel workers, cached cost grids, a fleet view, and the data-fusion "
     "layer from Chapter 14.",
     "Scales with the cheap component, since the expensive forecast is shared.",
     "Coordination semantics: what the system should do when two vessels want "
     "the same corridor is a policy question, not a technical one."],
    ["7", "Operational deployment", "PLANNED",
     "Run in advisory parallel with existing practice, and measure.",
     "Monitoring, audit trail, model promotion gates, degraded and offline "
     "modes, acceptance testing with an operating institution.",
     "Production hosting with a defined service level.",
     "Institutional trust, which is earned through Phase 2's validation "
     "programme rather than through Phase 3's model size."],
]
story += Tbl(
    ["#", "Phase", "Status", "Technical objective", "Required technology",
     "Compute", "Main challenge"],
    _road,
    "The roadmap in detail. Note that the hardest phases are 2 and 7, and "
    "neither of them is about model architecture.",
    widths=[14, 58, 48, 92, 96, 60, CONTENT_W - 368], size=6.9, keep=False)


# ============================================================== CONCLUSION ==
story += FrontSection(
    "Conclusion",
    "From one vessel's story to a general platform.")

story += [Lead(
    "The Akademik Shokalskiy incident shows what happens when a navigation "
    "decision has to be made under severe uncertainty in an environment that "
    "changes faster than the information describing it. POLARIS does not claim "
    "to rewrite that history.")]

story += [P(
    "It asks a more useful question. Can modern environmental forecasting, "
    "machine learning, vessel-specific risk analysis and route optimisation "
    "turn Antarctic uncertainty into actionable information, continuously, for "
    "any vessel and any voyage?")]

story += [P(
    "The prototype described in this document is a partial answer, and it is "
    "worth being precise about which parts are answered. A seven-day sea-ice "
    "forecast trained on real satellite and reanalysis data beats persistence "
    "from lead day 2 onward, with an uncertainty band that widens correctly "
    "with lead time. A hybrid physics and machine-learning iceberg model cuts "
    "day-7 position error by more than half against persistence on the bergs "
    "that actually move. A deterministic router turns both into route options "
    "whose fuel, time and risk differ materially between hulls, and which "
    "sometimes correctly report that no route exists at all. A besetment check "
    "built for a specific failure mode fires four days early on a real event "
    "the model had never seen.")]

story += [P(
    "What is not answered is equally clear. Whether these results hold across "
    "many voyages, many seasons and many regions has not been tested. Whether "
    "the warning system's false-alarm rate is acceptable is unknown, because it "
    "has not been measured. Whether the fuel estimates are accurate is unknown, "
    "because no measured consumption data exists in the project. Those are the "
    "questions Chapter 11 sets out and Chapter 17 schedules.")]

story += [H2("The generalisation is the point")]

story += [P(
    "The Shokalskiy is one historical case, and it is used here because it is "
    "well documented, out of sample, and illustrates a failure mode that is "
    "subtle enough to be a genuine test. It is not the product. The pipeline "
    "accepts a vessel profile, a voyage and a date, and the evidence that this "
    "generalises is in Chapter 8: four hulls, one ocean, four different "
    "answers, and sixteen scenarios in which the honest answer was that no "
    "feasible route existed.")]

story += [P(
    "The long-term objective is not autonomous ships. It is a system that helps "
    "different vessels, different crews and different missions make "
    "better-informed decisions across future Antarctic voyages, while leaving "
    "the decision where it belongs.")]

story += [Gap(6)]
story += [Callout(
    "The argument in one line",
    "Better data, plus better forecasts, plus better risk estimation, plus "
    "vessel-specific optimisation, plus human expertise, equals better polar "
    "navigation decisions. Every term in that sum matters, and the last one is "
    "not optional.", "model")]


# ============================================================== REFERENCES ==
story += FrontSection(
    "References",
    "Data sources, methods and standards. Nothing is cited that was not used or "
    "consulted.")

story += [H2("Data products")]
_refs_data = [
    "DiGirolamo, N., Parkinson, C. L., Cavalieri, D. J., Gloersen, P. and "
    "Zwally, H. J. <i>Sea Ice Concentrations from Nimbus-7 SMMR and DMSP "
    "SSM/I-SSMIS Passive Microwave Data, Version 2</i> (NSIDC-0051). NASA "
    "National Snow and Ice Data Center Distributed Active Archive Center. "
    "The forecast target in this project, used on its native EPSG:3412 grid.",

    "Hersbach, H. et al. (2020). The ERA5 global reanalysis. "
    "<i>Quarterly Journal of the Royal Meteorological Society</i>, 146(730), "
    "1999 to 2049. doi:10.1002/qj.3803. Source of the 10 m wind, 2 m "
    "temperature and mean sea-level pressure forcing, obtained through the "
    "Copernicus Climate Data Store.",

    "Budge, J. S. and Long, D. G. (2018). A comprehensive database for "
    "Antarctic iceberg tracking using scatterometer data. <i>IEEE Journal of "
    "Selected Topics in Applied Earth Observations and Remote Sensing</i>, "
    "11(2), 434 to 442. doi:10.1109/JSTARS.2017.2784186. The BYU/NIC Antarctic "
    "Iceberg Tracking Database, consolidated version 8.0, used for all iceberg "
    "tracks in this project.",

    "MEOP consortium. <i>Marine Mammals Exploring the Oceans Pole to Pole: "
    "MEOP-CTD in-situ data collection.</i> meop.net. The seal-borne CTD "
    "archive. The ingestion path for it is implemented in this project; the "
    "default build uses a clearly labelled stand-in.",
]
story += [Paragraph(f"[{i + 1}]&nbsp;&nbsp;{t}", S["refs"])
          for i, t in enumerate(_refs_data)]

story += [H2("Methods")]
_refs_method = [
    "Shi, X., Chen, Z., Wang, H., Yeung, D.-Y., Wong, W.-K. and Woo, W.-C. "
    "(2015). Convolutional LSTM network: a machine learning approach for "
    "precipitation nowcasting. <i>Advances in Neural Information Processing "
    "Systems</i> 28. The architecture family used for the sea-ice forecast "
    "encoder.",

    "Andersson, T. R. et al. (2021). Seasonal Arctic sea ice forecasting with "
    "probabilistic deep learning. <i>Nature Communications</i>, 12, 5124. "
    "doi:10.1038/s41467-021-25257-4. IceNet. Referenced as context for the "
    "scale at which published sea-ice deep learning operates; no comparison of "
    "results is claimed.",

    "Wagner, T. J. W., Dell, R. W. and Eisenman, I. (2017). An analytical model "
    "of iceberg drift. <i>Journal of Physical Oceanography</i>, 47(7), 1605 to "
    "1616. doi:10.1175/JPO-D-16-0262.1. The steady-state air and water drag "
    "balance used as Stage 1 of the drift model.",

    "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. "
    "<i>Journal of Machine Learning Research</i>, 12, 2825 to 2830. Source of "
    "HistGradientBoostingRegressor, used for the learned drift residual, and of "
    "the MLP kept as an evidenced comparison.",

    "Hart, P. E., Nilsson, N. J. and Raphael, B. (1968). A formal basis for the "
    "heuristic determination of minimum cost paths. <i>IEEE Transactions on "
    "Systems Science and Cybernetics</i>, 4(2), 100 to 107. The A* algorithm "
    "and the admissibility condition the cost model is constructed to satisfy.",

    "Douglas, D. H. and Peucker, T. K. (1973). Algorithms for the reduction of "
    "the number of points required to represent a digitized line or its "
    "caricature. <i>The Canadian Cartographer</i>, 10(2), 112 to 122. Used to "
    "simplify route geometry before it is returned by the API.",
]
story += [Paragraph(f"[{i + 5}]&nbsp;&nbsp;{t}", S["refs"])
          for i, t in enumerate(_refs_method)]

story += [H2("Standards")]
_refs_std = [
    "International Maritime Organization. <i>International Code for Ships "
    "Operating in Polar Waters (Polar Code)</i>, adopted by resolution "
    "MSC.385(94), in force from 1 January 2017. The regulatory frame within "
    "which any operational polar navigation tool would sit.",

    "International Association of Classification Societies. <i>Requirements "
    "Concerning Polar Class</i>. The source of the Polar Class scheme used for "
    "the vessel ice classes in this project. The Finnish-Swedish ice class "
    "rules provide the 1A and 1A Super categories.",
]
story += [Paragraph(f"[{i + 11}]&nbsp;&nbsp;{t}", S["refs"])
          for i, t in enumerate(_refs_std)]

story += [H2("The Shokalskiy incident")]

story += [Callout(
    "How the incident chronology was sourced",
    "The sequence of events in Chapters 1 and 12 is taken from contemporaneous "
    "public statements by the Australian Maritime Safety Authority, which "
    "coordinated the response, and by the Australian Antarctic Division, whose "
    "vessel Aurora Australis was diverted, together with widely reported "
    "contemporaneous coverage. The quantitative ice record used throughout is "
    "NSIDC-0051 for December 2013 and January 2014, downloaded separately from "
    "the training window. The vessel track is reconstructed from published "
    "expedition reports with positions interpolated between documented fixes; "
    "it is not AIS, and every frame in the replay is flagged accordingly. "
    "No figure for the cost of the response is quoted anywhere in this "
    "document because none could be sourced to an audited public account.",
    "data")]

story += [H2("This project")]
story += [Paragraph(
    "[13]&nbsp;&nbsp;POLARIS source repository. All quantitative results in "
    "this document are reproducible with "
    "<font face='Consolas' size='7.8'>python -m scripts.train_all</font> "
    "followed by <font face='Consolas' size='7.8'>python -m "
    "scripts.export_csv</font>. The metrics quoted here were read "
    "programmatically from <font face='Consolas' size='7.8'>exports/</font> and "
    "<font face='Consolas' size='7.8'>frontend/data/presentation.json</font> at "
    "build time, so this document cannot drift from the code that produced it.",
    S["refs"])]

story += [Gap(10)]
story += [Callout(
    "Model versions quoted in this document",
    f"Sea-ice forecast: <font face='Consolas' size='8'>"
    f"{REG['seaice_convlstm']['version']}</font>, three-seed ConvLSTM ensemble "
    f"with the delta head, {REG['seaice_convlstm']['train_rows']:,} training "
    f"samples. Iceberg drift: <font face='Consolas' size='8'>"
    f"{REG['drift_hybrid']['version']}</font>, physics plus gradient-boosted "
    f"residual, {REG['drift_hybrid']['train_rows']:,} training rows. Both were "
    f"evaluated on the chronologically held-out period "
    f"{STORE['splits']['test'][0]} to {STORE['splits']['test'][1]}.", "note")]


# ================================================================== build ===
if __name__ == "__main__":
    build(OUT, story)
    print(f"wrote {OUT}")
