"""Vector diagrams for the POLARIS technical case study.

Drawn directly with reportlab.graphics so they stay crisp at any zoom and
carry no rasterisation. Every diagram describes something that actually
exists in the codebase, or is explicitly marked as a future stage.

A small layout helper sits at the top: boxes with wrapped text, arrows,
lanes and legends. The diagram functions below use only that helper, so the
visual language stays consistent across all twelve figures.
"""

from __future__ import annotations

from reportlab.graphics.shapes import Drawing, Group, Line, Polygon, Rect, String
from reportlab.lib.colors import HexColor, Color
from reportlab.pdfbase import pdfmetrics

# --------------------------------------------------------------- palette ---
INK = HexColor("#10151d")
GREY = HexColor("#6b7684")
FAINT = HexColor("#98a2b0")
RULE = HexColor("#ccd4de")
BLUE = HexColor("#0a5fb4")      # model / learned
TEAL = HexColor("#0c7f72")      # observed data
AMBER = HexColor("#b06a00")     # counterfactual / hypothetical
CRIMSON = HexColor("#9d2235")   # hard constraint / hazard
SLATE = HexColor("#5c6878")
WHITE = HexColor("#ffffff")

PALE_BLUE = HexColor("#e8f0fa")
PALE_TEAL = HexColor("#e3f2ef")
PALE_AMBER = HexColor("#fbf1e0")
PALE_CRIM = HexColor("#faeaec")
PALE_GREY = HexColor("#f1f4f8")

SANS = "Calibri"
SANS_B = "Calibri-B"
MONO = "Consolas"

CONTENT_W = 470.0   # points; matches the PDF text frame


# ------------------------------------------------------------- primitives ---

def _wrap(text: str, font: str, size: float, max_w: float) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if pdfmetrics.stringWidth(trial, font, size) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class Canvas:
    """Thin wrapper that accumulates shapes into a reportlab Drawing."""

    def __init__(self, width: float, height: float):
        self.d = Drawing(width, height)
        self.w = width
        self.h = height

    # ---- text -------------------------------------------------------------
    def text(self, x, y, s, size=7.4, font=SANS, colour=INK, anchor="start"):
        self.d.add(String(x, y, s, fontName=font, fontSize=size,
                          fillColor=colour, textAnchor=anchor))

    def wrapped(self, x, y, s, w, size=6.9, font=SANS, colour=INK,
                anchor="middle", leading=None):
        leading = leading or size * 1.28
        lines = _wrap(s, font, size, w)
        for i, ln in enumerate(lines):
            self.text(x, y - i * leading, ln, size=size, font=font,
                      colour=colour, anchor=anchor)
        return len(lines) * leading

    # ---- shapes -----------------------------------------------------------
    def box(self, x, y, w, h, title=None, sub=None, fill=PALE_GREY,
            stroke=RULE, title_colour=INK, sub_colour=GREY, radius=2.5,
            title_size=7.6, sub_size=6.5, dashed=False, lw=0.7,
            accent=None):
        r = Rect(x, y, w, h, fillColor=fill, strokeColor=stroke,
                 strokeWidth=lw, rx=radius, ry=radius)
        if dashed:
            r.strokeDashArray = [2.2, 1.8]
        self.d.add(r)
        if accent:
            bar = Rect(x, y, 2.6, h, fillColor=accent, strokeColor=None,
                       rx=1.2, ry=1.2)
            self.d.add(bar)
        pad = 6.0 + (3.0 if accent else 0.0)
        inner = w - 2 * pad
        cx = x + pad + inner / 2
        if title and sub:
            t_lines = _wrap(title, SANS_B, title_size, inner)
            s_lines = _wrap(sub, SANS, sub_size, inner)
            total = len(t_lines) * title_size * 1.22 + 2.2 + len(s_lines) * sub_size * 1.26
            cy = y + h / 2 + total / 2 - title_size * 0.92
            for i, ln in enumerate(t_lines):
                self.text(cx, cy - i * title_size * 1.22, ln, size=title_size,
                          font=SANS_B, colour=title_colour, anchor="middle")
            cy -= len(t_lines) * title_size * 1.22 + 2.2
            for i, ln in enumerate(s_lines):
                self.text(cx, cy - i * sub_size * 1.26, ln, size=sub_size,
                          font=SANS, colour=sub_colour, anchor="middle")
        elif title:
            t_lines = _wrap(title, SANS_B, title_size, inner)
            total = len(t_lines) * title_size * 1.22
            cy = y + h / 2 + total / 2 - title_size * 0.92
            for i, ln in enumerate(t_lines):
                self.text(cx, cy - i * title_size * 1.22, ln, size=title_size,
                          font=SANS_B, colour=title_colour, anchor="middle")
        return (x, y, w, h)

    def line(self, x1, y1, x2, y2, colour=RULE, lw=0.7, dashed=False):
        ln = Line(x1, y1, x2, y2, strokeColor=colour, strokeWidth=lw)
        if dashed:
            ln.strokeDashArray = [2.2, 1.8]
        self.d.add(ln)

    def arrow(self, x1, y1, x2, y2, colour=SLATE, lw=0.9, head=4.2,
              dashed=False, label=None, label_size=6.2, label_colour=None,
              label_side=1):
        import math
        ang = math.atan2(y2 - y1, x2 - x1)
        bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
        self.line(x1, y1, bx, by, colour=colour, lw=lw, dashed=dashed)
        perp = ang + math.pi / 2
        hw = head * 0.52
        pts = [x2, y2,
               bx + hw * math.cos(perp), by + hw * math.sin(perp),
               bx - hw * math.cos(perp), by - hw * math.sin(perp)]
        self.d.add(Polygon(pts, fillColor=colour, strokeColor=colour,
                           strokeWidth=0.3))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            off = 4.4 * label_side
            self.text(mx + (off if abs(y2 - y1) > abs(x2 - x1) else 0),
                      my + (0 if abs(y2 - y1) > abs(x2 - x1) else off),
                      label, size=label_size,
                      colour=label_colour or colour,
                      anchor="start" if abs(y2 - y1) > abs(x2 - x1) else "middle")

    def down(self, x, y_top, y_bot, **kw):
        self.arrow(x, y_top, x, y_bot, **kw)

    def band(self, x, y, w, h, label, fill=PALE_GREY, colour=GREY, size=6.2):
        self.d.add(Rect(x, y, w, h, fillColor=fill, strokeColor=None,
                        rx=2, ry=2))
        self.text(x + 5, y + h - size - 2.4, label, size=size, font=SANS_B,
                  colour=colour)

    def chip(self, x, y, label, fill, colour, w=None, h=10.0, size=5.9):
        tw = pdfmetrics.stringWidth(label, SANS_B, size)
        w = w or tw + 11
        self.d.add(Rect(x, y, w, h, fillColor=fill, strokeColor=None,
                        rx=h / 2, ry=h / 2))
        self.text(x + w / 2, y + (h - size) / 2 + 0.6, label, size=size,
                  font=SANS_B, colour=colour, anchor="middle")
        return w

    def rule(self, x1, x2, y, colour=RULE, lw=0.6):
        self.line(x1, y, x2, y, colour=colour, lw=lw)

    def caption_note(self, x, y, s, size=6.2, colour=FAINT):
        self.text(x, y, s, size=size, colour=colour, font=SANS)


def _legend(c: Canvas, x, y, items, size=5.9):
    """items: list of (label, fill, text_colour)."""
    for label, fill, tc in items:
        w = c.chip(x, y, label, fill, tc, size=size)
        x += w + 5


# ============================================================== diagrams ===

def d_pipeline() -> Drawing:
    """Figure: the complete POLARIS pipeline, data to decision."""
    c = Canvas(CONTENT_W, 406)
    col_w = 196.0
    x_mid = 64.0
    x_side = x_mid + col_w + 16

    stages = [
        ("Data sources", "NSIDC-0051 SIC, ERA5 u10/v10/t2m/msl, BYU/NIC iceberg tracks, MEOP CTD", TEAL, PALE_TEAL),
        ("Ingestion and QC", "hole filling, land masking, 95% coverage gate, common-date intersection", TEAL, PALE_TEAL),
        ("Spatio-temporal alignment", "everything onto one grid: EPSG:3412, 332x316 at 25 km, daily", TEAL, PALE_TEAL),
        ("Feature engineering", "7-day history windows, train-split normalisation and climatology", TEAL, PALE_TEAL),
        ("Sea-ice forecast", "ConvLSTM encoder, delta head, 3-seed ensemble, 7 daily maps", BLUE, PALE_BLUE),
        ("Iceberg drift forecast", "closed-form drag balance plus gradient-boosted residual", BLUE, PALE_BLUE),
        ("Environmental risk field", "ice risk + iceberg exclusion, per cell, per forecast day", AMBER, PALE_AMBER),
        ("Vessel constraints", "ice-class limit, speed curve, fuel curve, draft", AMBER, PALE_AMBER),
        ("Route optimisation", "deterministic 8-connected A* over the cost grid, 3 weight profiles", CRIMSON, PALE_CRIM),
        ("Decision support", "route options, risk score, fuel and time estimates, traceable advisories", CRIMSON, PALE_CRIM),
    ]
    side = [
        None, None, None, None,
        "RMSE 0.0627, edge F1 0.9689\n171 held-out windows",
        "FDE 15.03 km pooled\n28.34 km mobile-only",
        "risk = 1 + 8(SIC/limit)^3\n+ iceberg penalty",
        "6 ice classes, limits\n0.15 to 0.95 concentration",
        "optimal for its own cost\nsurface, and reproducible",
        "every claim carries an\nevidence object",
    ]

    h = 30.0
    gap = 7.0
    y = 406 - 14
    for (title, sub, accent, fill), note in zip(stages, side):
        y -= h
        c.box(x_mid, y, col_w, h, title, sub, fill=fill, stroke=RULE,
              accent=accent, title_size=7.2, sub_size=5.7)
        if note:
            for i, ln in enumerate(note.split("\n")):
                c.text(x_side, y + h - 8.6 - i * 7.2, ln, size=6.0,
                       colour=GREY, font=MONO if i else SANS_B)
            c.line(x_mid + col_w + 4, y + h / 2, x_side - 4, y + h / 2,
                   colour=RULE, lw=0.5, dashed=True)
        if title != stages[-1][0]:
            c.arrow(x_mid + col_w / 2, y - 1.2, x_mid + col_w / 2, y - gap + 0.8,
                    colour=FAINT, lw=0.8, head=3.4)
        y -= gap

    # phase brackets on the left
    phases = [("OBSERVE", 4, TEAL), ("PREDICT", 2, BLUE), ("ASSESS", 2, AMBER),
              ("DECIDE", 2, CRIMSON)]
    ytop = 406 - 14
    for name, n, colour in phases:
        span = n * h + (n - 1) * gap
        ybot = ytop - span
        c.line(x_mid - 11, ytop, x_mid - 11, ybot, colour=colour, lw=1.6)
        c.d.add(Group())
        cy = (ytop + ybot) / 2
        c.text(x_mid - 16, cy - 2.0, name, size=6.1, font=SANS_B,
               colour=colour, anchor="end")
        ytop = ybot - gap

    c.caption_note(x_mid, 12,
                   "The human navigator remains the decision-maker at every stage. "
                   "POLARIS never issues a command.")
    return c.d


def d_ingest() -> Drawing:
    """Figure: data ingestion and the packed memory-mapped store."""
    c = Canvas(CONTENT_W, 220)
    top = 206

    sources = [
        ("NSIDC-0051 v2", "daily SH concentration, 25 km, native EPSG:3412, "
                          "via NASA Earthdata", TEAL),
        ("ERA5", "u10, v10, t2m, msl at 1.0 deg, 12:00 UTC, via Copernicus CDS", TEAL),
        ("BYU / NIC v8.0", "74 icebergs, 38 242 position fixes, public download", TEAL),
        ("MEOP-CTD", "seal-borne ocean profiles, labelled stand-in by default", AMBER),
    ]
    bw, bh = 110.0, 42.0
    gap = (CONTENT_W - 4 * bw) / 3
    for i, (name, sub, colour) in enumerate(sources):
        x = i * (bw + gap)
        c.box(x, top - bh, bw, bh, name, sub,
              fill=PALE_TEAL if colour is TEAL else PALE_AMBER,
              accent=colour, title_size=7.2, sub_size=5.5)
        c.arrow(x + bw / 2, top - bh - 1.5, x + bw / 2, top - bh - 14,
                colour=FAINT, lw=0.8, head=3.4)

    QC_H = 62.0
    qc_y = top - bh - 14 - QC_H
    c.d.add(Rect(0, qc_y, CONTENT_W, QC_H, fillColor=WHITE, strokeColor=RULE,
                 strokeWidth=0.7, rx=2.5, ry=2.5))
    c.d.add(Rect(0, qc_y, 2.6, QC_H, fillColor=BLUE, strokeColor=None, rx=1.2, ry=1.2))
    c.text(10, qc_y + QC_H - 12, "QUALITY CONTROL, APPLIED IN A FIXED ORDER",
           size=6.9, font=SANS_B, colour=INK)

    steps = [
        "intersect NSIDC and ERA5 on their common dates",
        "fill flag holes from the nearest valid day",
        "force land cells to zero concentration",
        "drop any day below 95% valid coverage",
        "compute the climatology on the TRAIN split only",
    ]
    sw = (CONTENT_W - 20 - 4 * 6) / 5
    for i, step in enumerate(steps):
        x = 12 + i * (sw + 6)
        c.d.add(Rect(x, qc_y + QC_H - 34, 9, 9, fillColor=BLUE, strokeColor=None,
                     rx=4.5, ry=4.5))
        c.text(x + 4.5, qc_y + QC_H - 31.4, str(i + 1), size=5.8, font=SANS_B,
               colour=WHITE, anchor="middle")
        c.wrapped(x, qc_y + QC_H - 39, step, sw, size=5.5, colour=INK,
                  anchor="start")
        if i < 4:
            c.text(x + sw + 1.5, qc_y + QC_H - 30, ">", size=6.4, colour=FAINT)

    c.arrow(CONTENT_W / 2, qc_y - 1.5, CONTENT_W / 2, qc_y - 14,
            colour=FAINT, lw=0.8, head=3.4)

    store_y = qc_y - 14 - 46
    c.box(0, store_y, 300, 46,
          "Packed, memory-mapped store  (data/processed/)",
          "uint8 concentration and int16 forcing, one .npy per variable plus a "
          "manifest. 1095 days on the 332x316 grid. Training reads only the 64x64 "
          "patches it touches.",
          fill=PALE_BLUE, accent=BLUE, title_size=7.2, sub_size=5.7)

    c.box(314, store_y, CONTENT_W - 314, 46, "Why packed",
          "float32 would be 2.2 GB for five channels; the build machine had 1.8 GB "
          "free. Quantisation error is 1/500 in concentration, far below sensor "
          "uncertainty.",
          fill=PALE_GREY, accent=SLATE, title_size=7.2, sub_size=5.7)

    c.caption_note(0, store_y - 14,
                   "MEOP is the one amber path: the ingestion method is real, the "
                   "profiles are a labelled stand-in unless --meop-real is passed. "
                   "Step 5 matters because climatology is one of the baselines the "
                   "model is scored against.")
    return c.d


def d_seaice() -> Drawing:
    """Figure: the sea-ice forecasting workflow."""
    c = Canvas(CONTENT_W, 200)
    top = 186

    # input tensor
    c.box(0, top - 34, 96, 34, "Input tensor",
          "[B, 7, 5, H, W]  seven days of SIC, u10, v10, t2m, msl",
          fill=PALE_TEAL, accent=TEAL, title_size=7.4, sub_size=5.5)

    xs = 108
    blocks = [
        ("ConvLSTM(16)", "recurrent state\nacross the window", 78),
        ("ConvLSTM(32)", "deeper spatial\ncontext", 78),
        ("Conv3x3 + GroupNorm\n+ GELU + Conv1x1", "direct multi-step\nhead", 100),
    ]
    x = xs
    for name, sub, w in blocks:
        c.box(x, top - 34, w, 34, name.replace("\n", " "), sub.replace("\n", " "),
              fill=PALE_BLUE, accent=BLUE, title_size=7.0, sub_size=5.7)
        c.arrow(x - 9, top - 17, x - 1.5, top - 17, colour=FAINT, lw=0.8, head=3.4)
        x += w + 9

    c.box(x, top - 34, CONTENT_W - x, 34, "clamp(last + delta)",
          "7 daily maps, emitted in one shot", fill=PALE_AMBER, accent=AMBER,
          title_size=7.0, sub_size=5.7)
    c.arrow(x - 9, top - 17, x - 1.5, top - 17, colour=FAINT, lw=0.8, head=3.4)

    # the delta identity line
    c.line(48, top - 35.5, 48, top - 47, colour=AMBER, lw=0.8, dashed=True)
    c.line(48, top - 47, CONTENT_W - 30, top - 47, colour=AMBER, lw=0.8, dashed=True)
    c.arrow(CONTENT_W - 30, top - 47, CONTENT_W - 30, top - 35.5, colour=AMBER,
            lw=0.8, head=3.4)
    c.text(CONTENT_W / 2, top - 57,
           "the last observed map is added back, so the network only has to "
           "learn the change",
           size=6.0, colour=AMBER, anchor="middle")

    y2 = top - 78
    panes = [
        ("Loss", "land-masked MSE + 0.25 x L1 restricted to the 5-50% marginal "
                 "ice zone, where the ice edge actually is", BLUE),
        ("Training", "AdamW, lr 1.5e-3, cosine annealing, grad clip 1.0. Random 64x64 "
                     "space-time patches, so it trains on CPU", BLUE),
        ("Ensemble", "3 seeds (13, 29, 47). Mean is the forecast; across-seed standard "
                     "deviation is the uncertainty band", BLUE),
    ]
    pw = (CONTENT_W - 2 * 10) / 3
    for i, (t, s, col) in enumerate(panes):
        c.box(i * (pw + 10), y2 - 40, pw, 40, t, s, fill=WHITE, stroke=RULE,
              accent=col, title_size=7.2, sub_size=5.8)

    y3 = y2 - 40 - 12
    c.box(0, y3 - 32, CONTENT_W, 32,
          "Fully convolutional, so inference runs on the full 332x316 grid unchanged",
          "72 359 parameters. Full-grid forecast in about 0.95 s. "
          "Chronological split: train 2021-2022, validate Jan-Jun 2023, test Jul-Dec 2023.",
          fill=PALE_GREY, accent=SLATE, title_size=7.4, sub_size=5.9)

    c.caption_note(0, 6,
                   "Direct multi-step, not autoregressive rollout: feeding predictions back "
                   "would compound error and would need forecast atmospheric forcing, "
                   "which is not available at inference time.")
    return c.d


def d_drift() -> Drawing:
    """Figure: hybrid iceberg drift prediction."""
    c = Canvas(CONTENT_W, 252)
    top = 238
    LANE_H = 84

    # ---- stage 1 -----------------------------------------------------------
    c.band(0, top - LANE_H, 226, LANE_H, "STAGE 1   PHYSICS, NOTHING LEARNED",
           fill=PALE_TEAL, colour=TEAL)
    c.box(8, top - 46, 100, 26, "Forcing at the berg cell",
          "ERA5 wind, ocean current", fill=WHITE, accent=TEAL,
          title_size=6.7, sub_size=5.5)
    c.box(8, top - 76, 100, 26, "Berg geometry",
          "length, width, draft, sail and keel area", fill=WHITE, accent=TEAL,
          title_size=6.7, sub_size=5.5)
    c.box(118, top - 76, 100, 56, "Steady-state drag balance",
          "solved in closed form, published drag coefficients, no fitted parameters",
          fill=WHITE, accent=TEAL, title_size=6.7, sub_size=5.5)
    c.arrow(109, top - 33, 116, top - 40, colour=FAINT, lw=0.8, head=3.2)
    c.arrow(109, top - 63, 116, top - 56, colour=FAINT, lw=0.8, head=3.2)

    # ---- stage 2 -----------------------------------------------------------
    c.band(244, top - LANE_H, CONTENT_W - 244, LANE_H,
           "STAGE 2   LEARNED RESIDUAL", fill=PALE_BLUE, colour=BLUE)
    c.box(252, top - 46, 102, 26, "33 tabular features",
          "wind, current, SIC gradient, physics term, geometry", fill=WHITE,
          accent=BLUE, title_size=6.7, sub_size=5.3)
    c.box(252, top - 76, 102, 26, "Mobility features",
          "recent_speed, frac_static_14d, has_history", fill=WHITE,
          accent=BLUE, title_size=6.7, sub_size=5.3)
    c.box(364, top - 76, CONTENT_W - 372, 56, "HistGradientBoostingRegressor",
          "one per velocity component, learning observed minus physics. "
          "max_depth 3, lr 0.08, 300 iterations.",
          fill=WHITE, accent=BLUE, title_size=6.7, sub_size=5.3)
    c.arrow(355, top - 33, 362, top - 40, colour=FAINT, lw=0.8, head=3.2)
    c.arrow(355, top - 63, 362, top - 56, colour=FAINT, lw=0.8, head=3.2)

    c.arrow(228, top - 48, 242, top - 48, colour=SLATE, lw=1.0, head=4.0)

    # ---- the equations -----------------------------------------------------
    y_eq = top - LANE_H - 10 - 32
    c.box(0, y_eq, CONTENT_W, 32, None, None, fill=WHITE, stroke=RULE,
          accent=TEAL)
    c.text(CONTENT_W / 2, y_eq + 20,
           "alpha = sqrt( Cd_a . rho_a . A_sail  /  Cd_w . rho_w . A_keel )",
           size=6.6, font=MONO, colour=INK, anchor="middle")
    c.text(CONTENT_W / 2, y_eq + 8,
           "U_ice = ( U_water + alpha . U_air ) / ( 1 + alpha )",
           size=6.6, font=MONO, colour=INK, anchor="middle")

    # ---- combination -------------------------------------------------------
    y2 = y_eq - 10 - 26
    c.box(0, y2, CONTENT_W, 26, "U_forecast  =  U_physics  +  U_residual",
          "integrated forward day by day to give a 7-day trajectory",
          fill=PALE_AMBER, accent=AMBER, title_size=7.6, sub_size=5.9)
    c.arrow(113, y_eq - 1.5, 113, y2 + 27, colour=FAINT, lw=0.8, head=3.0)
    c.arrow(357, y_eq - 1.5, 357, y2 + 27, colour=FAINT, lw=0.8, head=3.0)

    # ---- consequences ------------------------------------------------------
    y3 = y2 - 10 - 34
    c.box(0, y3, 228, 34, "The trajectory becomes a routing constraint",
          "predicted positions expand into exclusion cylinders: cells inside the "
          "radius are hard-blocked, cells near it are penalised",
          fill=PALE_CRIM, accent=CRIMSON, title_size=6.9, sub_size=5.6)
    c.box(242, y3, CONTENT_W - 242, 34, "Grounded bergs are kept, not filtered out",
          "about half the catalogue is pinned at any moment. B09B, which closed "
          "Commonwealth Bay, is one of them. Metrics are reported stratified.",
          fill=PALE_GREY, accent=SLATE, title_size=6.9, sub_size=5.6)

    c.caption_note(0, y3 - 14,
                   "For a large tabular berg alpha is about 0.017, so it inherits "
                   "roughly 1.6% of the wind. These bergs are current-followers "
                   "because their keels are enormous.")
    return c.d


def d_routing() -> Drawing:
    """Figure: cost-grid construction and the A* search."""
    c = Canvas(CONTENT_W, 280)
    top = 266

    inputs = [
        ("Forecast SIC", "per forecast day", TEAL, PALE_TEAL),
        ("Iceberg positions", "hybrid drift forecast", BLUE, PALE_BLUE),
        ("Vessel profile", "ice class, speed, fuel, draft", AMBER, PALE_AMBER),
        ("Land and domain mask", "plus one-cell coastal buffer", CRIMSON, PALE_CRIM),
    ]
    bw = (CONTENT_W - 3 * 9) / 4
    for i, (t, s_, acc, fill) in enumerate(inputs):
        x = i * (bw + 9)
        c.box(x, top - 28, bw, 28, t, s_, fill=fill, accent=acc,
              title_size=6.9, sub_size=5.6)
        c.arrow(x + bw / 2, top - 29.5, x + bw / 2, top - 41, colour=FAINT,
                lw=0.8, head=3.2)

    H1 = 88.0
    y1 = top - 41 - H1
    c.box(0, y1, CONTENT_W, H1, None, None, fill=WHITE, stroke=RULE, accent=SLATE)
    c.text(10, y1 + H1 - 13,
           "COST DENSITY PER CELL, dimensionless, exactly 1.0 in ideal open water",
           size=7.0, font=SANS_B, colour=INK)
    c.line(330, y1 + 6, 330, y1 + H1 - 20, colour=RULE, lw=0.6)

    terms = [
        ("time_term", "1 / speed_factor(SIC)", "w_time"),
        ("fuel_term", "power_factor(SIC) / speed_factor(SIC)", "w_fuel"),
        ("risk_term", "1 + 8(SIC/limit)^3 + iceberg penalty", "w_risk"),
    ]
    ty = y1 + H1 - 28
    for name, expr, w in terms:
        c.text(14, ty, name, size=6.4, font=SANS_B, colour=BLUE)
        c.text(66, ty, "=", size=6.4, colour=GREY)
        c.text(76, ty, expr, size=6.2, font=MONO, colour=INK)
        c.text(258, ty, "weight", size=5.8, colour=FAINT)
        c.text(286, ty, w, size=6.2, font=MONO, colour=AMBER)
        ty -= 11.5
    c.rule(14, 318, ty + 4)
    c.text(14, ty - 7,
           "cost_density = w_time.time_term + w_fuel.fuel_term + w_risk.risk_term",
           size=6.3, font=MONO, colour=INK)
    c.text(14, ty - 17,
           "Weights sum to 1.0, which is what keeps the A* heuristic admissible.",
           size=5.9, colour=GREY)

    c.text(342, y1 + H1 - 28, "SAFETY_FIRST", size=6.2, font=SANS_B, colour=CRIMSON)
    c.text(462, y1 + H1 - 28, "70 / 20 / 10", size=6.0, font=MONO, colour=GREY,
           anchor="end")
    c.text(342, y1 + H1 - 41, "BALANCED", size=6.2, font=SANS_B, colour=BLUE)
    c.text(462, y1 + H1 - 41, "40 / 30 / 30", size=6.0, font=MONO, colour=GREY,
           anchor="end")
    c.text(342, y1 + H1 - 54, "SPEED_FIRST", size=6.2, font=SANS_B, colour=TEAL)
    c.text(462, y1 + H1 - 54, "20 / 20 / 60", size=6.0, font=MONO, colour=GREY,
           anchor="end")
    c.text(342, y1 + H1 - 66, "risk / fuel / time, per cent", size=5.6, colour=FAINT)
    c.text(342, y1 + H1 - 77, "The same grid, three instructions.", size=5.9,
           colour=SLATE, font=SANS_B)

    c.arrow(CONTENT_W / 2, y1 - 1.5, CONTENT_W / 2, y1 - 13, colour=FAINT,
            lw=0.8, head=3.2)

    y2 = y1 - 13 - 40
    c.box(0, y2, 232, 40, "Hard blocks, which no weighting can override",
          "land and a one-cell buffer  |  concentration above the vessel's ice-class "
          "limit  |  inside an iceberg exclusion radius  |  outside the domain",
          fill=PALE_CRIM, accent=CRIMSON, title_size=7.0, sub_size=5.7)
    c.box(244, y2, CONTENT_W - 244, 40, "Deterministic 8-connected A*",
          "edge cost = segment_km x mean density; heuristic = great-circle km x "
          "min density. Ties broken by (f, h, row, col), a total order, so the same "
          "request always returns the same route.",
          fill=PALE_BLUE, accent=BLUE, title_size=7.0, sub_size=5.7)
    c.arrow(234, y2 + 20, 242, y2 + 20, colour=FAINT, lw=0.8, head=3.2)

    c.arrow(CONTENT_W / 2, y2 - 1.5, CONTENT_W / 2, y2 - 13, colour=FAINT,
            lw=0.8, head=3.2)

    y3 = y2 - 13 - 34
    c.box(0, y3, CONTENT_W, 34, "Route options, scored and comparable",
          "distance, duration, fuel tonnes, and a 0-100 risk score weighting peak "
          "concentration 40%, heavy-ice share 25%, iceberg proximity 20%, mean "
          "concentration 15%. Corridor diversification adds a non-negative penalty "
          "along an accepted route and re-searches, so alternatives stay optimal for "
          "their own cost surface.",
          fill=PALE_AMBER, accent=AMBER, title_size=7.0, sub_size=5.6)

    c.caption_note(0, 10,
                   "NetworkX is deliberately not used: a 105 000-node graph object costs "
                   "memory and makes deterministic tie-breaking harder to guarantee than "
                   "a NumPy array plus heapq.")
    return c.d


def d_vessel() -> Drawing:
    """Figure: same environment, different vessel, different decision."""
    c = Canvas(CONTENT_W, 228)
    top = 214

    c.box(0, top - 30, CONTENT_W, 30, "ONE ENVIRONMENT",
          "Weddell Sea to Prydz Bay, 15 June 2023. Identical endpoints, identical "
          "forecast ice field, identical iceberg set.",
          fill=PALE_TEAL, accent=TEAL, title_size=7.4, sub_size=5.9)

    vessels = [
        ("MV Southern Aurora", "PC3", "0.95", "5 344 km", "486 t", "risk 16.7",
         "shortest line, heaviest fuel bill", BLUE, PALE_BLUE),
        ("MV Bharati Explorer", "PC5", "0.85", "5 364 km", "280 t", "risk 19.7",
         "small detour, moderate exposure", TEAL, PALE_TEAL),
        ("MV Polar Tourist", "1A", "0.55", "5 425 km", "186 t", "risk 37.4",
         "longest detour, highest exposure", AMBER, PALE_AMBER),
        ("Akademik Shokalskiy", "1A", "0.55", "5 425 km", "161 t", "risk 37.4",
         "same corridor, slower and thirstier", CRIMSON, PALE_CRIM),
    ]
    bw = (CONTENT_W - 3 * 8) / 4
    ytop = top - 43
    CH = 68.0
    for i, (name, cls, lim, km, tonnes, risk, note, acc, fill) in enumerate(vessels):
        x = i * (bw + 8)
        c.arrow(x + bw / 2, ytop + 12, x + bw / 2, ytop + 1.0, colour=FAINT,
                lw=0.8, head=3.2)
        c.d.add(Rect(x, ytop - CH, bw, CH, fillColor=fill, strokeColor=RULE,
                     strokeWidth=0.7, rx=2.5, ry=2.5))
        c.d.add(Rect(x, ytop - CH, 2.6, CH, fillColor=acc, strokeColor=None,
                     rx=1.2, ry=1.2))
        cx = x + bw / 2 + 1.3
        c.text(cx, ytop - 12, name, size=6.9, font=SANS_B, colour=INK,
               anchor="middle")
        c.text(cx, ytop - 23, f"{cls}   limit {lim}", size=6.0, font=MONO,
               colour=GREY, anchor="middle")
        c.rule(x + 10, x + bw - 8, ytop - 29)
        c.text(cx, ytop - 41, km, size=6.6, font=SANS_B, colour=INK, anchor="middle")
        c.text(cx, ytop - 51, tonnes, size=6.6, font=SANS_B, colour=INK,
               anchor="middle")
        c.text(cx, ytop - 61, risk, size=6.8, font=SANS_B, colour=acc,
               anchor="middle")
        c.wrapped(x + bw / 2, ytop - CH - 8, note, bw - 4, size=5.7, colour=GREY)

    y2 = ytop - CH - 26 - 38
    c.box(0, y2, CONTENT_W, 38, "FOUR DIFFERENT ANSWERS",
          "The router did not look for the best Antarctic route. It looked for the "
          "best feasible route for each hull. Across the full 160-scenario sweep the "
          "PC3 profile had a feasible route in 48 of 48 cases, PC5 in 42 of 44, and "
          "the two 1A profiles in 27 of 34 each.",
          fill=WHITE, stroke=RULE, accent=CRIMSON, title_size=7.4, sub_size=5.9)

    c.caption_note(0, y2 - 13,
                   "Model-derived from exports/route_scenarios.csv. Fuel and risk are "
                   "parametric estimates, not measured consumption.")
    return c.d


def d_shokalskiy_timeline() -> Drawing:
    """Figure: the Shokalskiy sequence, historical record only."""
    c = Canvas(CONTENT_W, 152)
    y_axis = 74
    x0, x1 = 26, CONTENT_W - 12
    c.line(x0, y_axis, x1, y_axis, colour=SLATE, lw=1.0)

    events = [
        (0.00, "8 Dec 2013", "AAE departs\nBluff, NZ", TEAL, True),
        (0.30, "19 Dec", "Ice at vessel\ncell: 14%", TEAL, False),
        (0.40, "20 Dec", "Concentration\njumps to 59%", TEAL, True),
        (0.52, "23 Dec", "76%, pack\nclosing", TEAL, False),
        (0.60, "24 Dec", "BESET\n66.87S 144.33E", CRIMSON, True),
        (0.72, "25 Dec", "Distress call;\nthree ships divert", AMBER, False),
        (0.80, "2 Jan 2014", "52 passengers lifted\nby Xue Long helicopter", AMBER, True),
        (0.88, "3 Jan", "Xue Long herself\nbecomes stuck", CRIMSON, False),
        (1.00, "7 Jan", "Both vessels\nbreak free", TEAL, True),
    ]
    for frac, date, label, colour, above in events:
        x = x0 + frac * (x1 - x0)
        c.d.add(Rect(x - 2.2, y_axis - 2.2, 4.4, 4.4, fillColor=colour,
                     strokeColor=colour, rx=2.2, ry=2.2))
        if above:
            c.line(x, y_axis + 3, x, y_axis + 13, colour=RULE, lw=0.6)
            c.text(x, y_axis + 17, date, size=6.3, font=SANS_B, colour=colour,
                   anchor="middle")
            parts = label.split("\n")
            for i, ln in enumerate(parts):
                c.text(x, y_axis + 26 + (len(parts) - 1 - i) * 7.4, ln,
                       size=5.9, colour=GREY, anchor="middle")
        else:
            c.line(x, y_axis - 3, x, y_axis - 13, colour=RULE, lw=0.6)
            c.text(x, y_axis - 21, date, size=6.3, font=SANS_B, colour=colour,
                   anchor="middle")
            for i, ln in enumerate(label.split("\n")):
                c.text(x, y_axis - 29.5 - i * 7.4, ln, size=5.9, colour=GREY,
                       anchor="middle")

    # B09B context bar
    c.d.add(Rect(x0, y_axis + 52, x1 - x0, 12, fillColor=PALE_CRIM,
                 strokeColor=None, rx=2, ry=2))
    c.text(x0 + 6, y_axis + 55.6,
           "Context: iceberg B09B had grounded near Commonwealth Bay in 2010, "
           "changing the bay's fast-ice regime for years before this voyage.",
           size=5.9, colour=CRIMSON)

    c.text(x0, 6, "HISTORICAL RECORD ONLY. No model output appears in this figure.",
           size=6.1, font=SANS_B, colour=SLATE)
    return c.d


def d_counterfactual() -> Drawing:
    """Figure: how the three evidence classes are kept apart."""
    c = Canvas(CONTENT_W, 210)
    top = 196
    lane_w = (CONTENT_W - 2 * 10) / 3

    lanes = [
        ("HISTORICAL FACT", TEAL, PALE_TEAL,
         ["Vessel beset 24 Dec 2013 at 66.87S 144.33E",
          "52 passengers evacuated 2 Jan 2014",
          "Xue Long beset in turn 3 Jan 2014",
          "Both vessels freed 7 Jan 2014",
          "B09B grounded near Commonwealth Bay",
          "NSIDC-0051 concentration fields for the period"],
         "Sourced from published expedition reports, NSIDC archives and "
         "contemporaneous coverage."),
        ("MODEL-DERIVED", BLUE, PALE_BLUE,
         ["Concentration at the vessel cell each day",
          "Local mean over the 50 km neighbourhood",
          "Navigable fraction of surrounding cells",
          "Besetment check first fires 20 Dec",
          "Escalates to CRITICAL on 23 Dec",
          "Advisory text with its evidence object"],
         "Computed by the shipped detector, replayed over real 2013 fields the "
         "model never trained on."),
        ("HYPOTHETICAL", AMBER, PALE_AMBER,
         ["What a navigator might have done with 4 days notice",
          "Whether an alternative corridor was reachable",
          "Whether the besetment would have been avoided",
          "Any cost, delay or fuel figure for the incident"],
         "Not computed and not claimed. POLARIS cannot show that the outcome "
         "would have changed."),
    ]
    for i, (title, colour, fill, items, note) in enumerate(lanes):
        x = i * (lane_w + 10)
        c.d.add(Rect(x, top - 122, lane_w, 122, fillColor=fill, strokeColor=None,
                     rx=3, ry=3))
        c.d.add(Rect(x, top - 16, lane_w, 16, fillColor=colour, strokeColor=None,
                     rx=3, ry=3))
        c.d.add(Rect(x, top - 16, lane_w, 8, fillColor=colour, strokeColor=None))
        c.text(x + lane_w / 2, top - 11.5, title, size=6.8, font=SANS_B,
               colour=WHITE, anchor="middle")
        yy = top - 30
        for it in items:
            c.d.add(Rect(x + 8, yy - 1.2, 2.6, 2.6, fillColor=colour,
                         strokeColor=None))
            used = c.wrapped(x + 15, yy, it, lane_w - 24, size=5.9, colour=INK,
                             anchor="start")
            yy -= used + 3.6
        c.rule(x + 8, x + lane_w - 8, yy + 2)
        c.wrapped(x + 8, yy - 8, note, lane_w - 16, size=5.7, colour=GREY,
                  anchor="start")

    c.box(0, 20, CONTENT_W, 40,
          "The claim POLARIS actually makes",
          "A besetment check built for this failure mode, replayed against real "
          "satellite observations the model had never seen, would have raised a "
          "warning four days before the vessel was beset. What a crew would have "
          "done with that warning is outside what this system can demonstrate.",
          fill=WHITE, stroke=RULE, accent=SLATE, title_size=7.2, sub_size=5.8)
    return c.d


def d_current_future() -> Drawing:
    """Figure: current prototype against the proposed production architecture."""
    c = Canvas(CONTENT_W, 264)
    top = 250
    col = (CONTENT_W - 22) / 2

    def stack(x, title, colour, fill, rows, badge):
        c.d.add(Rect(x, top - 18, col, 18, fillColor=colour, strokeColor=None,
                     rx=3, ry=3))
        c.d.add(Rect(x, top - 18, col, 9, fillColor=colour, strokeColor=None))
        c.text(x + 9, top - 13, title, size=7.4, font=SANS_B, colour=WHITE)
        c.chip(x + col - 62, top - 15.5, badge, WHITE, colour, w=56, h=11, size=5.8)
        y = top - 18 - 8
        for label, sub in rows:
            h = 28.0
            y -= h
            c.box(x, y, col, h, label, sub, fill=fill, stroke=RULE,
                  accent=colour, title_size=6.9, sub_size=5.6)
            y -= 5.5
        return y

    left = [
        ("Cached historical acquisition", "NSIDC and ERA5 downloaded once, 1095 days"),
        ("Packed memory-mapped store", "uint8 / int16 on local disk, about 1.1 GB"),
        ("ConvLSTM ensemble, CPU", "3 seeds, 72 k parameters, 0.95 s per full grid"),
        ("Physics + GBM drift", "trains in seconds on 25 700 rows"),
        ("A* over the cost grid", "in-process, deterministic, no queue"),
        ("FastAPI single process", "SQLite, JWT auth, static presentation site"),
    ]
    right = [
        ("Scheduled real-time ingestion", "near-real-time SIC, ERA5/IFS forecast forcing, "
                                          "ORAS5 or CMEMS currents, AIS where licensed"),
        ("Object store plus feature store", "versioned rasters, reproducible feature "
                                            "snapshots, data-provenance records"),
        ("GPU inference with CPU fallback", "batched hemispheric pass, on-demand "
                                            "high-resolution pass over flagged regions"),
        ("Drift service with uncertainty", "ensemble spread and calibrated exclusion radii"),
        ("Route service, horizontally scaled", "per-vessel workers, cached cost grids, "
                                               "multi-vessel fleet view"),
        ("Containerised services", "model registry, monitoring, structured audit log, "
                                   "degraded and offline modes"),
    ]
    stack(0, "CURRENT PROTOTYPE", BLUE, PALE_BLUE, left, "IMPLEMENTED")
    ybot = stack(col + 22, "PROPOSED PRODUCTION", SLATE, PALE_GREY, right, "PLANNED")

    for i in range(6):
        y = top - 26 - i * 33.5 - 14
        c.arrow(col + 5, y, col + 17, y, colour=FAINT, lw=0.8, head=3.4)

    c.caption_note(0, ybot - 12,
                   "The left column is what runs today and what every number in this "
                   "document was produced by. The right column is a design target, not "
                   "a description of existing capability.")
    return c.d


def d_compute() -> Drawing:
    """Figure: keeping heavier future models affordable."""
    c = Canvas(CONTENT_W, 220)
    top = 206

    c.box(0, top - 26, CONTENT_W, 26,
          "The rule: do not run the most expensive model everywhere",
          "Antarctic risk is spatially concentrated. Most of the 82 907 ocean cells "
          "are nowhere near any vessel on any given day.",
          fill=PALE_GREY, accent=SLATE, title_size=7.4, sub_size=5.9)

    tiers = [
        ("TIER 1", "Hemispheric sweep", "cheap model, full 332x316 grid, "
         "runs on a schedule", TEAL, PALE_TEAL, "every cell"),
        ("TIER 2", "Region triage", "flag cells where forecast risk, vessel "
         "proximity or ensemble spread is high", AMBER, PALE_AMBER, "perhaps 5-10% of cells"),
        ("TIER 3", "High-resolution pass", "heavier model, finer grid, only inside "
         "flagged regions and along candidate corridors", BLUE, PALE_BLUE, "a few tiles"),
        ("TIER 4", "Route optimisation", "unchanged: A* is already cheap next to "
         "any forecasting model", CRIMSON, PALE_CRIM, "one search per option"),
    ]
    bw = (CONTENT_W - 3 * 9) / 4
    for i, (tag, name, sub, acc, fill, vol) in enumerate(tiers):
        x = i * (bw + 9)
        c.box(x, top - 26 - 10 - 58, bw, 58, name, sub, fill=fill, accent=acc,
              title_size=7.0, sub_size=5.7)
        c.chip(x + 6, top - 26 - 10 - 58 + 46, tag, WHITE, acc, size=5.6)
        c.text(x + bw / 2, top - 26 - 10 - 58 - 9, vol, size=5.8, colour=GREY,
               anchor="middle")
        if i < 3:
            c.arrow(x + bw + 1, top - 26 - 10 - 29, x + bw + 8, top - 26 - 10 - 29,
                    colour=FAINT, lw=0.8, head=3.2)

    y2 = top - 26 - 10 - 58 - 22
    c.text(0, y2 - 8, "TECHNIQUES THAT MAKE A HEAVIER MODEL DEPLOYABLE",
           size=6.8, font=SANS_B, colour=INK)
    groups = [
        ("Make the model smaller", ["distillation into a compact student",
                                    "structured pruning", "8-bit quantisation",
                                    "low-precision inference"], BLUE),
        ("Do less work", ["spatial tiling and downsampling",
                          "temporal subsampling of forcing",
                          "hierarchical coarse-to-fine forecasting",
                          "cache and reuse unchanged tiles"], AMBER),
        ("Move the work", ["batch overnight, serve from cache",
                           "asynchronous job queue",
                           "GPU where available, CPU fallback",
                           "on-vessel edge inference when offline"], TEAL),
    ]
    gw = (CONTENT_W - 2 * 10) / 3
    for i, (title, items, colour) in enumerate(groups):
        x = i * (gw + 10)
        c.d.add(Rect(x, y2 - 74, gw, 58, fillColor=WHITE, strokeColor=RULE,
                     strokeWidth=0.7, rx=2.5, ry=2.5))
        c.d.add(Rect(x, y2 - 74, 2.6, 58, fillColor=colour, strokeColor=None,
                     rx=1.2, ry=1.2))
        c.text(x + 9, y2 - 27, title, size=6.6, font=SANS_B, colour=colour)
        yy = y2 - 37
        for it in items:
            c.text(x + 9, yy, "-", size=5.9, colour=FAINT)
            c.wrapped(x + 15, yy, it, gw - 22, size=5.8, colour=INK, anchor="start")
            yy -= 9.6

    c.caption_note(0, 6,
                   "All of this is future work. The current prototype needs none of it: "
                   "a full-grid forecast takes about 0.95 s on CPU.")
    return c.d


def d_multivessel() -> Drawing:
    """Figure: proposed multi-vessel decision-support architecture."""
    c = Canvas(CONTENT_W, 244)
    top = 230
    R = CONTENT_W - 18          # content right edge; the strip beyond is the loop channel

    c.chip(0, top - 11, "PLANNED ARCHITECTURE, NOT IMPLEMENTED", PALE_AMBER, AMBER,
           h=12, size=6.0)

    feeds = [("Satellite SIC", TEAL), ("Atmospheric forecast", TEAL),
             ("Ocean forecast", TEAL), ("Iceberg tracking", TEAL),
             ("Vessel telemetry", AMBER)]
    fw = (R - 4 * 7) / 5
    fy = top - 18 - 22
    for i, (name, colour) in enumerate(feeds):
        x = i * (fw + 7)
        c.box(x, fy, fw, 22, name, None,
              fill=PALE_TEAL if colour is TEAL else PALE_AMBER,
              accent=colour, title_size=6.4)
        c.arrow(x + fw / 2, fy - 1.5, x + fw / 2, fy - 12, colour=FAINT,
                lw=0.8, head=3.0)

    y1 = fy - 12 - 24
    c.box(0, y1, R, 24, "Data fusion and provenance layer",
          "one grid, one clock, one record of where every value came from and how "
          "stale it is", fill=PALE_BLUE, accent=BLUE, title_size=7.0, sub_size=5.7)
    c.arrow(R / 2, y1 - 1.5, R / 2, y1 - 14, colour=FAINT, lw=0.8, head=3.0)

    y2 = y1 - 14 - 36
    shared = [("Spatio-temporal sea-ice forecasting",
               "one hemispheric field per forecast day", BLUE, PALE_BLUE),
              ("Iceberg trajectory service",
               "every tracked berg, with exclusion radii", BLUE, PALE_BLUE),
              ("Uncertainty estimation",
               "ensemble spread carried through to the risk field", AMBER, PALE_AMBER)]
    sw = (R - 2 * 8) / 3
    for i, (name, sub, colour, fill) in enumerate(shared):
        c.box(i * (sw + 8), y2, sw, 36, name, sub, fill=fill, accent=colour,
              title_size=6.7, sub_size=5.5)
    c.text(R / 2 - 9, y2 - 11,
           "SHARED ENVIRONMENTAL STATE, computed once for everyone",
           size=6.2, font=SANS_B, colour=SLATE, anchor="end")

    y3 = y2 - 21 - 46
    bus = y3 + 54
    c.line(R / 2, y2 - 2, R / 2, bus, colour=FAINT, lw=0.8)
    vw = (R - 2 * 9) / 3
    for i, (name, cls) in enumerate([("Vessel A", "PC3 icebreaker"),
                                     ("Vessel B", "PC5 resupply"),
                                     ("Vessel C", "1A expedition")]):
        x = i * (vw + 9)
        c.line(x + vw / 2, bus, R / 2, bus, colour=FAINT, lw=0.8)
        c.arrow(x + vw / 2, bus, x + vw / 2, y3 + 47, colour=FAINT, lw=0.8, head=3.0)
        c.box(x, y3, vw, 46, name,
              f"{cls}. Its own cost grid, its own hard limits, its own route "
              f"options and its own risk and fuel estimates.",
              fill=PALE_GREY, accent=CRIMSON, title_size=6.9, sub_size=5.5)
    c.text(R / 2, y3 - 11, "PER-VESSEL COST GRIDS AND ROUTES, computed separately",
           size=6.2, font=SANS_B, colour=SLATE, anchor="middle")

    y4 = y3 - 21 - 26
    c.box(0, y4, 292, 26, "Human decision, per vessel",
          "the master accepts, modifies or rejects; the choice is logged",
          fill=PALE_CRIM, accent=CRIMSON, title_size=6.9, sub_size=5.6)
    c.box(304, y4, R - 304, 26, "Outcome feedback",
          "actual track and conditions return as evaluation data",
          fill=PALE_AMBER, accent=AMBER, title_size=6.9, sub_size=5.6)
    c.arrow(294, y4 + 13, 302, y4 + 13, colour=FAINT, lw=0.8, head=3.0)

    # feedback loop runs in the clear channel to the right of every row
    ch = CONTENT_W - 8
    c.line(R + 2, y4 + 13, ch, y4 + 13, colour=AMBER, lw=0.7, dashed=True)
    c.line(ch, y4 + 13, ch, y2 + 18, colour=AMBER, lw=0.7, dashed=True)
    c.arrow(ch, y2 + 18, R - 2, y2 + 18, colour=AMBER, lw=0.7, head=3.2, dashed=True)
    c.text(ch - 3, y2 + 44, "model", size=5.6, colour=AMBER, anchor="end")
    c.text(ch - 3, y2 + 37, "improvement", size=5.6, colour=AMBER, anchor="end")
    c.text(ch - 3, y2 + 30, "loop", size=5.6, colour=AMBER, anchor="end")
    return c.d


def d_modes() -> Drawing:
    """Figure: operating modes under Antarctic connectivity."""
    c = Canvas(CONTENT_W, 134)
    c.chip(0, 121, "PLANNED, NOT IMPLEMENTED", PALE_AMBER, AMBER, h=12, size=6.0)
    top = 113

    modes = [
        ("ONLINE", "Full connectivity", TEAL, PALE_TEAL,
         ["latest satellite and forecast data",
          "server-side heavy inference",
          "fleet-wide shared state",
          "every field labelled with its age"]),
        ("DEGRADED", "Intermittent link", AMBER, PALE_AMBER,
         ["last successful fetch is reused",
          "staleness shown on every field",
          "advisories re-scored against aged data",
          "no silent substitution of old for new"]),
        ("OFFLINE", "No link", CRIMSON, PALE_CRIM,
         ["compact on-vessel model runs locally",
          "route planning continues on cached grids",
          "outputs marked stale and provisional",
          "queued for reconciliation on reconnect"]),
    ]
    bw = (CONTENT_W - 2 * 10) / 3
    for i, (tag, sub, colour, fill, items) in enumerate(modes):
        x = i * (bw + 10)
        c.d.add(Rect(x, top - 88, bw, 88, fillColor=fill, strokeColor=None,
                     rx=3, ry=3))
        c.d.add(Rect(x, top - 20, bw, 20, fillColor=colour, strokeColor=None,
                     rx=3, ry=3))
        c.d.add(Rect(x, top - 20, bw, 10, fillColor=colour, strokeColor=None))
        c.text(x + 9, top - 13.5, tag, size=7.6, font=SANS_B, colour=WHITE)
        c.text(x + bw - 9, top - 13, sub, size=6.0, colour=WHITE, anchor="end")
        yy = top - 34
        for it in items:
            c.d.add(Rect(x + 9, yy - 1.0, 2.4, 2.4, fillColor=colour, strokeColor=None))
            used = c.wrapped(x + 16, yy, it, bw - 26, size=5.9, colour=INK,
                             anchor="start")
            yy -= used + 4.4
        if i < 2:
            c.arrow(x + bw + 1.5, top - 50, x + bw + 8.5, top - 50, colour=FAINT,
                    lw=0.8, head=3.2)

    c.text(0, 10,
           "The governing rule: a navigation tool must never present stale data as "
           "current. Degrading loudly is a feature, not a failure.",
           size=6.1, font=SANS_B, colour=SLATE)
    return c.d


def d_roadmap() -> Drawing:
    """Figure: phased roadmap from prototype to operational platform."""
    rows = [
        ("1", "Prototype", "BUILT",
         "Real NSIDC and ERA5 ingest, three trained models, deterministic router, "
         "held-out evaluation, reproducible CSV exports.", TEAL, PALE_TEAL),
        ("2", "Data and validation", "NEXT",
         "ORAS5 or CMEMS currents, GEBCO bathymetry, real MEOP profiles, and "
         "multi-season spatial holdout evaluation.", BLUE, PALE_BLUE),
        ("3", "Advanced forecasting", "PLANNED",
         "Longer history, larger networks, calibrated probabilistic output, "
         "forecast atmospheric forcing as an input channel.", SLATE, PALE_GREY),
        ("4", "Real-time ingestion", "PLANNED",
         "Scheduled near-real-time acquisition with explicit staleness tracking "
         "and a degraded-connectivity path.", SLATE, PALE_GREY),
        ("5", "Vessel-specific tuning", "PLANNED",
         "Replace parametric speed and fuel curves with measured performance data "
         "from operators willing to share logs.", SLATE, PALE_GREY),
        ("6", "Multi-vessel support", "PLANNED",
         "Shared environmental state computed once, per-vessel cost grids and "
         "routes, fleet-level situational picture.", SLATE, PALE_GREY),
        ("7", "Operational deployment", "PLANNED",
         "Monitoring, audit trail, model versioning, human oversight, and "
         "acceptance testing with an operating institution.", CRIMSON, PALE_CRIM),
    ]
    RH = 26.0
    GAP = 4.5
    H = 18 + len(rows) * (RH + GAP) + 16
    c = Canvas(CONTENT_W, H)
    y = H - 14

    for num, name, tag, detail, colour, fill in rows:
        y -= RH
        c.d.add(Rect(0, y, CONTENT_W, RH, fillColor=fill, strokeColor=None,
                     rx=2.5, ry=2.5))
        c.d.add(Rect(0, y, 2.6, RH, fillColor=colour, strokeColor=None,
                     rx=1.2, ry=1.2))
        c.d.add(Rect(11, y + RH / 2 - 6.5, 13, 13, fillColor=colour,
                     strokeColor=None, rx=6.5, ry=6.5))
        c.text(17.5, y + RH / 2 - 2.4, num, size=7.0, font=SANS_B, colour=WHITE,
               anchor="middle")
        c.text(32, y + RH - 10, name, size=7.2, font=SANS_B, colour=INK)
        c.chip(32, y + 4.5, tag, WHITE, colour, w=44, h=9.5, size=5.5)
        c.line(148, y + 4, 148, y + RH - 4, colour=RULE, lw=0.5)
        c.wrapped(156, y + RH - 10, detail, CONTENT_W - 164, size=5.9, colour=GREY,
                  anchor="start", leading=8.0)
        y -= GAP

    c.caption_note(0, 6,
                   "Each phase is gated on the previous one being validated, not on "
                   "a calendar date. Only Phase 1 is built; everything below it is "
                   "design intent.")
    return c.d


ALL = {
    "pipeline": d_pipeline,
    "ingest": d_ingest,
    "seaice": d_seaice,
    "drift": d_drift,
    "routing": d_routing,
    "vessel": d_vessel,
    "sk_timeline": d_shokalskiy_timeline,
    "counterfactual": d_counterfactual,
    "current_future": d_current_future,
    "compute": d_compute,
    "multivessel": d_multivessel,
    "modes": d_modes,
    "roadmap": d_roadmap,
}
