"""Rebuild the reference tech-stack architecture template with POLARIS content.

Same boxes, same bands, same connections, same visual language as the
template. Every technology, label and number is replaced with what this
project actually contains.

Output: arch_polaris.pdf  (2000 x 1090 pt) and a high-resolution PNG.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from reportlab.lib.colors import HexColor, Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdfcanvas

HERE = Path(__file__).resolve().parent
LOGOS = HERE / "logos"
CACHE = HERE / "logo_png"
CACHE.mkdir(exist_ok=True)

# ------------------------------------------------------------------ fonts ---
F = Path("C:/Windows/Fonts")
for name, fn in [("Sans", "calibri.ttf"), ("Sans-B", "calibrib.ttf"),
                 ("Sans-I", "calibrii.ttf"), ("Mono", "consola.ttf"),
                 ("Mono-B", "consolab.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(F / fn)))

W, H = 2000.0, 1090.0


def Y(v: float) -> float:
    """Top-down y to reportlab bottom-up y."""
    return H - v


# --------------------------------------------------------------- palette ----
NAVY = HexColor("#12314f")
INK = HexColor("#14243a")
GREY = HexColor("#5b6b80")
FAINT = HexColor("#8a9aad")
WHITE = HexColor("#ffffff")

ARROW_C = HexColor("#22a7c4")     # cyan leg
ARROW_B = HexColor("#1c7ed6")     # blue leg
ARROW_G = HexColor("#2fa36b")     # green leg (inside backend)
ARROW_P = HexColor("#9775fa")     # purple leg (to validation)

BANDS = {
    "top":   dict(pill=HexColor("#12314f"), bg=HexColor("#eef4fd"),
                  bd=HexColor("#1e3a5f")),
    "front": dict(pill=HexColor("#1f4e79"), bg=HexColor("#f1f7fd"),
                  bd=HexColor("#b8d4ee"), card=HexColor("#ffffff")),
    "auth":  dict(pill=HexColor("#6d28a8"), bg=HexColor("#f8f1fd"),
                  bd=HexColor("#d9bff0"), card=HexColor("#ffffff")),
    "back":  dict(pill=HexColor("#1b5c40"), bg=HexColor("#edf9f1"),
                  bd=HexColor("#b3ddc4"), card=HexColor("#f4fcf7")),
    "data":  dict(pill=HexColor("#1b5c40"), bg=HexColor("#edf9f1"),
                  bd=HexColor("#b3ddc4"), card=HexColor("#ffffff")),
    "valid": dict(pill=HexColor("#9c2178"), bg=HexColor("#fdf0f8"),
                  bd=HexColor("#f0c4e0"), card=HexColor("#ffffff")),
    "src":   dict(pill=HexColor("#12314f"), bg=HexColor("#f2f6fd"),
                  bd=HexColor("#c4d8ef"), card=HexColor("#ffffff")),
}

BRAND = {
    "python": "#3776AB", "pytorch": "#EE4C2C", "scikitlearn": "#F7931E",
    "numpy": "#013243", "scipy": "#8CAAE6", "fastapi": "#009688",
    "pydantic": "#E92063", "sqlite": "#003B57", "sqlalchemy": "#D71F00",
    "docker": "#2496ED", "pytest": "#0A9EDC", "threedotjs": "#0d1117",
    "javascript": "#F7DF1E", "html5": "#E34F26", "css3": "#1572B6",
    "nasa": "#E03C31", "googlechrome": "#4285F4", "jsonwebtokens": "#D63AFF",
    "pandas": "#150458", "apacheparquet": "#50ABF1",
}


# ---------------------------------------------------------------- logos -----
def logo_png(slug: str, px: int = 256) -> Path:
    """Rasterise a simple-icons SVG, tinted to its brand colour."""
    out = CACHE / f"{slug}_{px}.png"
    if out.exists():
        return out
    svg = (LOGOS / f"{slug}.svg").read_text(encoding="utf-8")
    colour = BRAND.get(slug, "#14243a")
    svg = svg.replace("<svg ", f'<svg fill="{colour}" ', 1)
    svg = re.sub(r'<path ', f'<path fill="{colour}" ', svg)
    tmp = CACHE / f"{slug}_tint.svg"
    tmp.write_text(svg, encoding="utf-8")
    doc = pymupdf.open(str(tmp))
    page = doc[0]
    zoom = px / max(page.rect.width, page.rect.height)
    page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True).save(str(out))
    return out


# ============================================================== primitives ==
c = pdfcanvas.Canvas(str(HERE / "arch_polaris.pdf"), pagesize=(W, H))


def text(x, y, s, size=13, font="Sans", col=INK, anchor="start"):
    c.setFont(font, size)
    c.setFillColor(col)
    if anchor == "middle":
        c.drawCentredString(x, Y(y), s)
    elif anchor == "end":
        c.drawRightString(x, Y(y), s)
    else:
        c.drawString(x, Y(y), s)


def wrap(s, font, size, maxw):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        t = f"{cur} {w_}".strip()
        if pdfmetrics.stringWidth(t, font, size) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def textblock(cx, y, s, size, font, col, maxw, leading=None, anchor="middle"):
    leading = leading or size * 1.22
    for i, ln in enumerate(wrap(s, font, size, maxw)):
        text(cx, y + i * leading, ln, size, font, col, anchor)
    return len(wrap(s, font, size, maxw)) * leading


def box(x, y, w, h, fill=None, stroke=None, r=14, lw=1.6, dash=None):
    if fill:
        c.setFillColor(fill)
    if stroke:
        c.setStrokeColor(stroke)
        c.setLineWidth(lw)
    c.setDash(dash or [])
    c.roundRect(x, Y(y + h), w, h, r, stroke=1 if stroke else 0,
                fill=1 if fill else 0)
    c.setDash([])


def pill(cx, y, label, fill, size=17, padx=20, hgt=36):
    tw = pdfmetrics.stringWidth(label, "Sans-B", size)
    w_ = tw + 2 * padx
    box(cx - w_ / 2, y, w_, hgt, fill=fill, r=hgt / 2)
    text(cx, y + hgt / 2 + size * 0.36, label, size, "Sans-B", WHITE, "middle")
    return w_


def arrow(x1, y1, x2, y2, col=ARROW_B, lw=4.0, head=13.0, dash=None):
    import math
    ang = math.atan2(-(y2 - y1), x2 - x1)
    bx = x2 - head * math.cos(ang)
    by = y2 + head * math.sin(ang)
    c.setStrokeColor(col)
    c.setLineWidth(lw)
    c.setLineCap(1)
    c.setDash(dash or [])
    c.line(x1, Y(y1), bx, Y(by))
    c.setDash([])
    hw = head * 0.52
    p = c.beginPath()
    p.moveTo(x2, Y(y2))
    p.lineTo(bx + hw * math.cos(ang + math.pi / 2),
             Y(by - hw * math.sin(ang + math.pi / 2)))
    p.lineTo(bx + hw * math.cos(ang - math.pi / 2),
             Y(by - hw * math.sin(ang - math.pi / 2)))
    p.close()
    c.setFillColor(col)
    c.drawPath(p, stroke=0, fill=1)


def elbow(pts, col=ARROW_B, lw=4.0, head=13.0):
    """Orthogonal polyline with an arrowhead on the last segment."""
    c.setStrokeColor(col)
    c.setLineWidth(lw)
    c.setLineCap(1)
    c.setLineJoin(1)
    for i in range(len(pts) - 2):
        c.line(pts[i][0], Y(pts[i][1]), pts[i + 1][0], Y(pts[i + 1][1]))
    arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], col, lw, head)


def img(slug, cx, cy, size):
    p = logo_png(slug)
    c.drawImage(str(p), cx - size / 2, Y(cy + size / 2), size, size,
                mask="auto")


def tile(cx, cy, slug, s=46, plate=52, bd=HexColor("#dfe7f0")):
    """White rounded plate with a brand logo centred in it."""
    box(cx - plate / 2, cy - plate / 2, plate, plate, fill=WHITE, stroke=bd,
        r=11, lw=1.2)
    img(slug, cx, cy, s)


# ============================================== custom glyphs (not brands) ==
def g_person(cx, cy, s=1.0, col=HexColor("#2b6cb0"), skin=HexColor("#f3c9a8")):
    c.setFillColor(HexColor("#eaf2fb"))
    c.circle(cx, Y(cy), 46 * s, stroke=0, fill=1)
    c.setStrokeColor(col)
    c.setLineWidth(3 * s)
    c.circle(cx, Y(cy), 46 * s, stroke=1, fill=0)
    c.setFillColor(skin)
    c.circle(cx, Y(cy - 12 * s), 17 * s, stroke=0, fill=1)
    c.setFillColor(HexColor("#3b3b45"))
    p = c.beginPath()
    p.moveTo(cx - 17 * s, Y(cy - 18 * s))
    p.curveTo(cx - 15 * s, Y(cy - 38 * s), cx + 15 * s, Y(cy - 38 * s),
              cx + 17 * s, Y(cy - 18 * s))
    p.lineTo(cx + 12 * s, Y(cy - 22 * s))
    p.curveTo(cx + 6 * s, Y(cy - 30 * s), cx - 6 * s, Y(cy - 30 * s),
              cx - 12 * s, Y(cy - 22 * s))
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.setFillColor(col)
    p = c.beginPath()
    p.moveTo(cx - 30 * s, Y(cy + 34 * s))
    p.curveTo(cx - 28 * s, Y(cy + 4 * s), cx + 28 * s, Y(cy + 4 * s),
              cx + 30 * s, Y(cy + 34 * s))
    p.close()
    c.drawPath(p, stroke=0, fill=1)


def g_satellite(cx, cy, s=1.0, col=HexColor("#0b5fa5")):
    c.setFillColor(col)
    c.setStrokeColor(col)
    c.setLineWidth(3.0 * s)
    c.roundRect(cx - 7 * s, Y(cy + 9 * s), 14 * s, 18 * s, 3 * s,
                stroke=0, fill=1)
    c.setFillColor(HexColor("#7fb3e0"))
    for sx in (-1, 1):
        c.roundRect(cx + sx * 26 * s - 9 * s, Y(cy + 7 * s), 18 * s, 14 * s,
                    2 * s, stroke=1, fill=1)
    c.setFillColor(col)
    for sx in (-1, 1):
        c.line(cx + sx * 7 * s, Y(cy), cx + sx * 17 * s, Y(cy))
    c.setLineWidth(2.6 * s)
    c.line(cx, Y(cy - 9 * s), cx, Y(cy - 20 * s))
    c.circle(cx, Y(cy - 24 * s), 4 * s, stroke=0, fill=1)


def g_iceberg(cx, cy, s=1.0, top=HexColor("#7fd3e8"), bot=HexColor("#2b7fa8")):
    c.setFillColor(top)
    p = c.beginPath()
    p.moveTo(cx, Y(cy - 26 * s))
    p.lineTo(cx + 24 * s, Y(cy + 2 * s))
    p.lineTo(cx - 24 * s, Y(cy + 2 * s))
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.setFillColor(bot)
    p = c.beginPath()
    p.moveTo(cx - 24 * s, Y(cy + 2 * s))
    p.lineTo(cx + 24 * s, Y(cy + 2 * s))
    p.lineTo(cx + 10 * s, Y(cy + 26 * s))
    p.lineTo(cx - 14 * s, Y(cy + 26 * s))
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.setStrokeColor(WHITE)
    c.setLineWidth(2.6 * s)
    c.line(cx - 30 * s, Y(cy + 2 * s), cx + 30 * s, Y(cy + 2 * s))


def g_probe(cx, cy, s=1.0, col=HexColor("#0f8a7a")):
    c.setStrokeColor(col)
    c.setFillColor(col)
    c.setLineWidth(2.6 * s)
    for i, dy in enumerate((-20, -10, 0)):
        c.line(cx - 26 * s, Y(cy + dy * s), cx + 26 * s, Y(cy + dy * s))
    c.setLineWidth(3.0 * s)
    c.line(cx, Y(cy - 24 * s), cx, Y(cy + 16 * s))
    c.circle(cx, Y(cy + 20 * s), 5.5 * s, stroke=0, fill=1)


def g_chart(cx, cy, s=1.0, col=HexColor("#c2185b")):
    c.setFillColor(col)
    for i, (dx, hh) in enumerate(((-18, 14), (-2, 26), (14, 38))):
        c.roundRect(cx + dx * s, Y(cy + 20 * s), 12 * s, hh * s, 2 * s,
                    stroke=0, fill=1)
    c.setStrokeColor(col)
    c.setLineWidth(2.4 * s)
    c.line(cx - 26 * s, Y(cy + 22 * s), cx + 30 * s, Y(cy + 22 * s))


def g_tag(cx, cy, s=1.0, col=HexColor("#7b1fa2")):
    c.setFillColor(col)
    p = c.beginPath()
    p.moveTo(cx - 26 * s, Y(cy - 16 * s))
    p.lineTo(cx + 12 * s, Y(cy - 16 * s))
    p.lineTo(cx + 28 * s, Y(cy))
    p.lineTo(cx + 12 * s, Y(cy + 16 * s))
    p.lineTo(cx - 26 * s, Y(cy + 16 * s))
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.circle(cx + 12 * s, Y(cy), 4.5 * s, stroke=0, fill=1)


def g_wheel(cx, cy, s=1.0, col=HexColor("#12314f")):
    import math
    c.setStrokeColor(col)
    c.setLineWidth(3.4 * s)
    c.circle(cx, Y(cy), 22 * s, stroke=1, fill=0)
    c.setFillColor(col)
    c.circle(cx, Y(cy), 6 * s, stroke=0, fill=1)
    for k in range(6):
        a = k * math.pi / 3
        c.setLineWidth(3.0 * s)
        c.line(cx + 6 * s * math.cos(a), Y(cy + 6 * s * math.sin(a)),
               cx + 30 * s * math.cos(a), Y(cy + 30 * s * math.sin(a)))


def g_stack(cx, cy, s=1.0, col=HexColor("#013243")):
    c.setFillColor(col)
    for i, dy in enumerate((-14, 0, 14)):
        c.roundRect(cx - 24 * s, Y(cy + dy * s + 5 * s), 48 * s, 10 * s,
                    3 * s, stroke=0, fill=1)


# ================================================================ backdrop ==
c.setFillColor(HexColor("#fbfdff"))
c.rect(0, 0, W, H, stroke=0, fill=1)
c.setFillColor(HexColor("#f2f7fd"))
c.rect(0, 0, W, H * 0.55, stroke=0, fill=1)

# faint contour decoration, top-right and bottom-left
c.setStrokeColor(HexColor("#dbe8f5"))
c.setLineWidth(1.4)
for k in range(9):
    p = c.beginPath()
    p.moveTo(W - 250 + k * 22, Y(0))
    p.curveTo(W - 120 + k * 20, Y(60), W - 60 + k * 16, Y(130),
              W + 10, Y(150 + k * 12))
    c.drawPath(p, stroke=1, fill=0)
for k in range(9):
    p = c.beginPath()
    p.moveTo(-10, Y(H - 240 - k * 16))
    p.curveTo(70 + k * 14, Y(H - 150 - k * 12), 130 + k * 16, Y(H - 70),
              215 + k * 20, Y(H))
    c.drawPath(p, stroke=1, fill=0)

# ==================================================================== title =
_TA, _TB = "POLARIS  ", "TECH STACK ARCHITECTURE & WORKFLOW"
_wa = pdfmetrics.stringWidth(_TA, "Sans-B", 46)
_wb = pdfmetrics.stringWidth(_TB, "Sans-B", 46)
_x0 = (W - (_wa + _wb)) / 2
text(_x0, 78, _TA, 46, "Sans-B", HexColor("#0f8a7a"))
text(_x0 + _wa, 78, _TB, 46, "Sans-B", NAVY)
text(W / 2, 104, "AI/ML Antarctic Sea-Ice, Iceberg Drift & Vessel-Specific "
                 "Route Optimisation", 16, "Sans-I", GREY, "middle")

# ======================================================= BAND 1: pipeline ===
B = BANDS["top"]
box(45, 130, W - 90, 178, fill=B["bg"], stroke=B["bd"], r=16, lw=2.0,
    dash=[9, 6])
pill(W / 2, 132, "OFFLINE ML PIPELINE  &  MODEL LIFECYCLE", B["pill"], size=18)

ROW = 218
g_person(150, ROW - 8, 0.92)
text(150, ROW + 58, "ML Engineer", 17, "Sans-B", INK, "middle")

tile(452, ROW - 8, "python", 54, 74)
text(452, ROW + 58, "Python 3.13", 17, "Sans-B", INK, "middle")
text(452, ROW + 78, "11,933 lines", 13, "Sans", GREY, "middle")

tile(720, ROW - 8, "pytest", 54, 74)
text(720, ROW + 58, "pytest", 17, "Sans-B", INK, "middle")
text(720, ROW + 78, "123 tests passing", 13, "Sans", GREY, "middle")

text(945, ROW - 14, "Train & Evaluate", 19, "Sans-B", INK, "middle")
text(945, ROW + 10, "3 ConvLSTM seeds + GBM", 13, "Sans", GREY, "middle")
text(945, ROW + 30, "~50 min, 4 CPU threads", 13, "Sans", GREY, "middle")

box(1092, ROW - 56, 300, 96, fill=HexColor("#e8f4fd"),
    stroke=HexColor("#a9d4f2"), r=13, lw=1.5)
img("docker", 1140, ROW - 8, 56)
text(1180, ROW - 18, "Containerise", 19, "Sans-B", INK)
text(1180, ROW + 6, "with Docker", 19, "Sans-B", INK)
text(1242, ROW + 58, "Image is reproducible", 13, "Sans", GREY, "middle")

text(1540, ROW - 4, "Deployment", 19, "Sans-B", INK, "middle")

box(1672, ROW - 58, 258, 100, fill=WHITE, stroke=HexColor("#cddcec"),
    r=13, lw=1.5)
img("docker", 1716, ROW - 14, 44)
text(1748, ROW - 24, "Docker Compose", 17, "Sans-B", INK)
text(1748, ROW - 2, "Self-hosted", 17, "Sans-B", INK)
text(1801, ROW + 26, "No GPU required", 13, "Sans", GREY, "middle")

for a, b in ((196, 400), (508, 668), (776, 862), (1030, 1084),
             (1400, 1476), (1608, 1664)):
    arrow(a, ROW - 8, b, ROW - 8, ARROW_B if a > 700 else ARROW_C, 4.2, 14)

# ==================================================== LEFT: the human user ==
g_person(118, 600, 1.0, HexColor("#1b8f6a"), HexColor("#f3c9a8"))
text(118, 682, "SHIP MASTER", 18, "Sans-B", INK, "middle")
text(118, 704, "NCPOR analyst", 14, "Sans", GREY, "middle")

tile(348, 566, "googlechrome", 66, 0)
text(348, 638, "Web Browser", 20, "Sans-B", INK, "middle")
text(348, 660, "POLARIS console", 14, "Sans", GREY, "middle")

text(232, 542, "Opens", 15, "Sans", INK, "middle")
text(232, 562, "console", 15, "Sans", INK, "middle")
arrow(170, 586, 302, 574, ARROW_C, 4.2, 14)

# ======================================================= BOX: FRONTEND ======
B = BANDS["front"]
FX, FY, FW, FH = 447, 358, 288, 472
box(FX, FY, FW, FH, fill=B["bg"], stroke=B["bd"], r=16, lw=1.8)
pill(FX + FW / 2, 342, "FRONTEND", B["pill"])
text(FX + FW / 2, 404, "CLIENT SIDE  (UI)", 15, "Sans-B", HexColor("#31527a"),
     "middle")

box(FX + 16, 420, FW - 32, 232, fill=WHITE, stroke=HexColor("#dbe7f3"),
    r=12, lw=1.2)
img("threedotjs", FX + 58, 452, 42)
text(FX + 92, 446, "Three.js 0.160", 19, "Sans-B", INK)
text(FX + 92, 468, "WebGL Antarctic globe", 13, "Sans", GREY)
c.setStrokeColor(HexColor("#e6eef7"))
c.setLineWidth(1.2)
c.line(FX + 30, Y(486), FX + FW - 30, Y(486))
img("javascript", FX + 58, 522, 42)
text(FX + 92, 516, "Vanilla ES Modules", 19, "Sans-B", INK)
text(FX + 92, 538, "No bundler, no framework", 13, "Sans", GREY)
c.line(FX + 30, Y(556), FX + FW - 30, Y(556))
img("html5", FX + 52, 592, 44)
img("css3", FX + 112, 592, 44)
g_stack(FX + 178, 592, 0.72, HexColor("#0f8a7a"))
text(FX + 178, 626, "Canvas 2D", 12, "Sans", GREY, "middle")
text(FX + 52, 626, "HTML5", 12, "Sans", GREY, "middle")
text(FX + 112, 626, "CSS3", 12, "Sans", GREY, "middle")

box(FX + 16, 666, FW - 32, 148, fill=WHITE, stroke=HexColor("#dbe7f3"),
    r=12, lw=1.2)
text(FX + FW / 2, 694, "Served by:", 15, "Sans", GREY, "middle")
img("fastapi", FX + FW / 2 - 62, 726, 44)
text(FX + FW / 2 + 6, 734, "FastAPI", 26, "Sans-B", INK, "middle")
text(FX + FW / 2, 772, "The same app serves", 13, "Sans", GREY, "middle")
text(FX + FW / 2, 792, "the API and the UI", 13, "Sans", GREY, "middle")

# ================================================== BOX: AUTHENTICATION =====
B = BANDS["auth"]
AX, AY, AW, AH = 795, 358, 306, 196
box(AX, AY, AW, AH, fill=B["bg"], stroke=B["bd"], r=16, lw=1.8)
pill(AX + AW / 2, 342, "AUTHENTICATION", B["pill"])
text(AX + AW / 2, 404, "IDENTITY & AUTH", 15, "Sans-B", HexColor("#6d28a8"),
     "middle")
box(AX + 18, 420, AW - 36, 118, fill=WHITE, stroke=HexColor("#e2d0f2"),
    r=12, lw=1.2)
img("jsonwebtokens", AX + 62, 462, 48)
text(AX + 100, 454, "JWT + bcrypt", 21, "Sans-B", INK)
text(AX + 100, 478, "python-jose, 12-round", 13, "Sans", GREY)
text(AX + 100, 498, "bcrypt. No third party.", 13, "Sans", GREY)
text(AX + AW / 2, 528, "32 endpoints, open reads / authed writes", 12,
     "Sans", FAINT, "middle")

# ======================================================== BOX: BACKEND ======
B = BANDS["back"]
KX, KY, KW, KH = 1160, 358, 326, 472
box(KX, KY, KW, KH, fill=B["bg"], stroke=B["bd"], r=16, lw=1.8)
pill(KX + KW / 2, 342, "BACKEND", B["pill"])
text(KX + KW / 2, 404, "SERVER SIDE  (API)", 15, "Sans-B",
     HexColor("#1b5c40"), "middle")

box(KX + 20, 420, KW - 40, 106, fill=B["card"], stroke=HexColor("#bfe2cd"),
    r=12, lw=1.2)
img("fastapi", KX + 74, 462, 56)
text(KX + 112, 474, "FastAPI", 34, "Sans-B", INK)
text(KX + KW / 2, 512, "Python 3.13  ·  Uvicorn ASGI", 13, "Sans", GREY,
     "middle")

img("pydantic", KX + 52, 556, 34)
text(KX + 76, 552, "Pydantic v2", 15, "Sans-B", HexColor("#31527a"))
text(KX + 76, 572, "the schema is the contract", 12, "Sans", GREY)
text(KX + KW - 24, 552, "32 REST", 15, "Sans-B", HexColor("#1b5c40"), "end")
text(KX + KW - 24, 572, "endpoints", 15, "Sans-B", HexColor("#1b5c40"), "end")

box(KX + 20, 592, KW - 40, 112, fill=B["card"], stroke=HexColor("#bfe2cd"),
    r=12, lw=1.2)
text(KX + KW / 2, 620, "AI / ML ENGINE", 20, "Sans-B", INK, "middle")
img("pytorch", KX + 92, 652, 34)
text(KX + 116, 656, "ConvLSTM x3 ensemble", 14, "Sans", INK)
img("scikitlearn", KX + 92, 684, 34)
text(KX + 116, 688, "GBM drift residual", 14, "Sans", INK)

box(KX + 20, 726, KW - 40, 88, fill=B["card"], stroke=HexColor("#bfe2cd"),
    r=12, lw=1.2)
text(KX + KW / 2, 754, "ROUTE OPTIMISER", 20, "Sans-B", INK, "middle")
img("numpy", KX + 96, 784, 32)
text(KX + 120, 788, "Deterministic A*", 14, "Sans", INK)

arrow(KX + KW / 2, 578, KX + KW / 2, 590, ARROW_G, 4.0, 12)
arrow(KX + KW / 2, 706, KX + KW / 2, 724, ARROW_G, 4.0, 12)

# ===================================================== BOX: DATA LAYER ======
B = BANDS["data"]
DX, DY, DW, DH = 1615, 358, 338, 322
box(DX, DY, DW, DH, fill=B["bg"], stroke=B["bd"], r=16, lw=1.8)
pill(DX + DW / 2, 342, "DATA LAYER", B["pill"])
text(DX + DW / 2, 404, "STORAGE", 15, "Sans-B", HexColor("#1b5c40"), "middle")

box(DX + 20, 420, DW - 40, 104, fill=WHITE, stroke=HexColor("#bfe2cd"),
    r=12, lw=1.2)
img("sqlite", DX + 68, 452, 46)
text(DX + 104, 458, "SQLite + SQLAlchemy 2.0", 18, "Sans-B", INK)
text(DX + DW / 2, 498, "Iceberg registry  ·  vessels  ·  persisted routes",
     13, "Sans", GREY, "middle")

text(DX + DW / 2, 552, "Packed Memory-Mapped Store", 17, "Sans-B", INK,
     "middle")
for i, (lab, sub) in enumerate((("SIC", "uint8"), ("ERA5", "int16"),
                                ("1.1 GB", "on disk"))):
    cw = 92
    cx = DX + 30 + i * (cw + 12) + cw / 2
    box(cx - cw / 2, 570, cw, 52, fill=WHITE, stroke=HexColor("#bfe2cd"),
        r=10, lw=1.2)
    text(cx, 592, lab, 16, "Sans-B", INK, "middle")
    text(cx, 612, sub, 12, "Sans", GREY, "middle")
c.setStrokeColor(HexColor("#8fc9a7"))
c.setLineWidth(1.6)
for i in range(3):
    cx = DX + 30 + i * 104 + 46
    c.line(cx, Y(566), cx, Y(556))
c.line(DX + 76, Y(556), DX + 284, Y(556))

img("numpy", DX + 52, 650, 30)
text(DX + 76, 646, "1,095 days on the 332 x 316", 13, "Sans", GREY)
text(DX + 76, 666, "EPSG:3412 grid  ·  104,912 cells", 13, "Sans", GREY)

text(1550, 492, "ORM via", 13, "Sans", GREY, "middle")
text(1550, 510, "SQLAlchemy 2.0", 13, "Sans", GREY, "middle")

# ========================================== dashed callout: docker runtime ==
box(893, 716, 236, 92, fill=HexColor("#f4faff"),
    stroke=HexColor("#8fc2e8"), r=13, lw=1.8, dash=[7, 5])
text(1011, 706, "Backend runs in:", 14, "Sans", GREY, "middle")
img("docker", 946, 762, 46)
text(978, 754, "Docker", 19, "Sans-B", INK)
text(978, 778, "Container", 19, "Sans-B", INK)

# ============================================ BOX: VALIDATION & PROVENANCE ==
B = BANDS["valid"]
VX, VY, VW, VH = 683, 906, 586, 152
box(VX, VY, VW, VH, fill=B["bg"], stroke=B["bd"], r=16, lw=1.8)
pill(VX + VW / 2, 890, "VALIDATION & PROVENANCE", B["pill"])

box(VX + 20, 946, 272, 96, fill=WHITE, stroke=HexColor("#f0cbe3"), r=12,
    lw=1.2)
g_chart(VX + 66, 994, 1.0)
text(VX + 104, 976, "Held-Out Evaluation", 18, "Sans-B", INK)
text(VX + 104, 998, "171 sea-ice + 302 drift", 13, "Sans", GREY)
text(VX + 104, 1018, "windows, chronological split", 13, "Sans", GREY)

box(VX + 300, 946, 266, 96, fill=WHITE, stroke=HexColor("#f0cbe3"), r=12,
    lw=1.2)
g_tag(VX + 346, 994, 1.0)
text(VX + 384, 976, "Provenance Tagging", 18, "Sans-B", INK)
text(VX + 384, 998, "observed | model |", 12, "Mono", GREY)
text(VX + 384, 1017, "baseline | synthetic", 12, "Mono", GREY)

# ============================== terminal node: the human decision ==========
g_wheel(1400, 928, 1.15, HexColor("#12314f"))
text(1400, 986, "NAVIGATOR DECIDES", 19, "Sans-B", NAVY, "middle")
text(1400, 1010, "POLARIS recommends and", 13, "Sans", GREY, "middle")
text(1400, 1030, "explains. It never steers.", 13, "Sans", GREY, "middle")

# ============================================== BOX: DATA SOURCES (inputs) ==
B = BANDS["src"]
SX, SY, SW, SH = 1601, 700, 352, 358
box(SX, SY, SW, SH, fill=B["bg"], stroke=B["bd"], r=16, lw=1.8)
pill(SX + SW / 2, 684, "DATA SOURCES  ·  REAL & FREE", B["pill"], size=15)

CW, CH2 = 158, 148
cells = [
    ("nasa", "NASA Earthdata", ["NSIDC-0051 sea ice", "25 km, daily"]),
    (None, "Copernicus CDS", ["ERA5 wind, temp,", "pressure"]),
    (None, "BYU / NIC v8.0", ["74 icebergs", "38,242 fixes"]),
    (None, "MEOP-CTD", ["Under-ice ocean", "profiles"]),
]
glyphs = [None, g_satellite, g_iceberg, g_probe]
for i, (slug, title, subs) in enumerate(cells):
    col = i % 2
    row = i // 2
    x = SX + 14 + col * (CW + 8)
    y = SY + 36 + row * (CH2 + 8)
    box(x, y, CW, CH2, fill=WHITE, stroke=HexColor("#cddcec"), r=12, lw=1.2)
    if slug:
        img(slug, x + CW / 2, y + 42, 54)
    else:
        glyphs[i](x + CW / 2, y + 42, 1.0)
    text(x + CW / 2, y + 84, title, 15, "Sans-B", INK, "middle")
    for j, s_ in enumerate(subs):
        text(x + CW / 2, y + 106 + j * 18, s_, 12, "Sans", GREY, "middle")

# ================================================================ arrows ====
# browser  ->  frontend  (horizontal, mirrors the template)
arrow(392, 566, FX - 10, 566, ARROW_C, 4.4, 14)

# frontend <-> auth
arrow(FX + FW + 8, 470, AX - 8, 470, ARROW_C, 4.0, 13)
arrow(AX - 8, 496, FX + FW + 8, 496, ARROW_B, 4.0, 13)

# auth <-> backend
arrow(AX + AW + 8, 470, KX - 8, 470, ARROW_P, 4.0, 13)
arrow(KX - 8, 496, AX + AW + 8, 496, ARROW_B, 4.0, 13)

# frontend -> backend (API requests)
text(945, 606, "API requests over HTTPS", 16, "Sans-B", INK, "middle")
text(945, 630, "JSON  ·  every response carries meta.data_source", 12,
     "Sans", GREY, "middle")
arrow(FX + FW + 8, 660, KX - 8, 660, ARROW_C, 4.4, 14)

# backend <-> data layer
arrow(KX + KW + 8, 460, DX - 8, 460, ARROW_G, 4.0, 13)
arrow(DX - 8, 532, KX + KW + 8, 532, ARROW_B, 4.0, 13)

# data sources -> backend  (the ingest direction: right to left)
elbow([(SX - 6, 782), (1546, 782), (1546, 690), (KX + KW + 8, 690)],
      ARROW_C, 4.4, 14)
text(1556, 742, "ingest", 13, "Sans-B", HexColor("#12314f"))

# backend -> validation
elbow([(KX + 60, KY + KH + 8), (KX + 60, 872), (VX + VW - 140, 872),
       (VX + VW - 140, 900)], ARROW_P, 4.0, 13)
# frontend -> validation
elbow([(FX + 40, FY + FH + 6), (FX + 40, 840), (VX + 150, 840),
       (VX + 150, 900)], ARROW_P, 4.0, 13)

# backend -> the navigator
arrow(1400, KY + KH + 8, 1400, 894, ARROW_B, 4.4, 14)


# pipeline band -> backend / frontend / data layer
arrow(1242, 312, 1242, 336, ARROW_G, 4.0, 13)
elbow([(600, 312), (600, 326), (FX + FW / 2, 326), (FX + FW / 2, 334)],
      ARROW_B, 3.6, 12)
elbow([(1801, 312), (1801, 326), (DX + DW / 2, 326), (DX + DW / 2, 334)],
      ARROW_B, 3.6, 12)

c.showPage()
c.save()
print("wrote arch_polaris.pdf")

# --------------------------------------------------------------- rasterise --
doc = pymupdf.open(str(HERE / "arch_polaris.pdf"))
for scale, tag in ((2.0, "2x"), (3.0, "3x")):
    pm = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale))
    out = HERE / f"POLARIS_architecture_{tag}.png"
    pm.save(str(out))
    print(f"  {out.name}  {pm.width} x {pm.height}")
