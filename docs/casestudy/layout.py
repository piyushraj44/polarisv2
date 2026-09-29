"""Typography, page furniture and flowables for the POLARIS case-study PDF.

Kept separate from the content so the document body reads as prose plus
structural calls rather than as layout code.

House style note: this document contains no em dashes, matching the rest of
the POLARIS project's written material.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether,
    NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer, Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "fig"

# ---------------------------------------------------------------- fonts ----
_WIN = Path("C:/Windows/Fonts")
_FACES = [
    ("Cambria", "cambria.ttc", 0), ("Cambria-B", "cambriab.ttf", None),
    ("Cambria-I", "cambriai.ttf", None), ("Cambria-BI", "cambriaz.ttf", None),
    ("Calibri", "calibri.ttf", None), ("Calibri-B", "calibrib.ttf", None),
    ("Calibri-I", "calibrii.ttf", None), ("Calibri-BI", "calibriz.ttf", None),
    ("Consolas", "consola.ttf", None), ("Consolas-B", "consolab.ttf", None),
]


def register_fonts() -> None:
    for name, fn, idx in _FACES:
        path = str(_WIN / fn)
        try:
            if idx is None:
                pdfmetrics.registerFont(TTFont(name, path))
            else:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=idx))
        except Exception as exc:                      # pragma: no cover
            raise RuntimeError(f"cannot register {name} from {path}") from exc
    for fam, reg, bold, ital, bi in (
        ("Cambria", "Cambria", "Cambria-B", "Cambria-I", "Cambria-BI"),
        ("Calibri", "Calibri", "Calibri-B", "Calibri-I", "Calibri-BI"),
        ("Consolas", "Consolas", "Consolas-B", "Consolas", "Consolas"),
    ):
        pdfmetrics.registerFontFamily(fam, normal=reg, bold=bold,
                                      italic=ital, boldItalic=bi)


register_fonts()

# --------------------------------------------------------------- palette ---
INK = HexColor("#10151d")
BODY = HexColor("#1c2430")
GREY = HexColor("#5c6878")
FAINT = HexColor("#8a94a3")
RULE = HexColor("#d3dae3")
HAIR = HexColor("#e6ebf1")
BLUE = HexColor("#0a5fb4")
TEAL = HexColor("#0c7f72")
AMBER = HexColor("#b06a00")
CRIMSON = HexColor("#9d2235")
SLATE = HexColor("#5c6878")
NAVY = HexColor("#0a1626")
WHITE = colors.white

PALE_BLUE = HexColor("#eef4fb")
PALE_TEAL = HexColor("#eaf5f2")
PALE_AMBER = HexColor("#fdf5e8")
PALE_CRIM = HexColor("#fceff1")
PALE_GREY = HexColor("#f4f7fa")

# ------------------------------------------------------------- geometry ----
PAGE_W, PAGE_H = A4
M_L = M_R = 62.0
M_T = 62.0
M_B = 56.0
CONTENT_W = PAGE_W - M_L - M_R          # 471.28 pt

DOC_TITLE = "POLARIS Technical Case Study"

# ---------------------------------------------------------------- styles ---
S = {}

S["body"] = ParagraphStyle(
    "body", fontName="Cambria", fontSize=9.5, leading=13.6, textColor=BODY,
    alignment=TA_JUSTIFY, spaceAfter=7.5, hyphenationLang="en_GB",
)
S["lead"] = ParagraphStyle(
    "lead", parent=S["body"], fontSize=11.2, leading=16.4, textColor=INK,
    spaceAfter=11, alignment=TA_LEFT,
)
S["h1num"] = ParagraphStyle(
    "h1num", fontName="Calibri-B", fontSize=8.4, leading=10, textColor=BLUE,
    spaceAfter=0, alignment=TA_LEFT,
)
S["h1"] = ParagraphStyle(
    "h1", fontName="Calibri-B", fontSize=23, leading=26, textColor=INK,
    spaceBefore=6, spaceAfter=4, alignment=TA_LEFT,
)
S["h1sub"] = ParagraphStyle(
    "h1sub", fontName="Cambria-I", fontSize=10.4, leading=14.4, textColor=GREY,
    spaceAfter=0, alignment=TA_LEFT,
)
S["h2"] = ParagraphStyle(
    "h2", fontName="Calibri-B", fontSize=12.6, leading=15.4, textColor=INK,
    spaceBefore=15, spaceAfter=5.5, alignment=TA_LEFT,
)
S["h3"] = ParagraphStyle(
    "h3", fontName="Calibri-B", fontSize=9.9, leading=12.6, textColor=BLUE,
    spaceBefore=11, spaceAfter=3.5, alignment=TA_LEFT,
)
S["bullet"] = ParagraphStyle(
    "bullet", parent=S["body"], leftIndent=13, bulletIndent=2.5,
    spaceAfter=3.6, alignment=TA_LEFT,
)
S["num"] = ParagraphStyle(
    "num", parent=S["body"], leftIndent=17, bulletIndent=2.5,
    spaceAfter=3.6, alignment=TA_LEFT,
)
S["caption"] = ParagraphStyle(
    "caption", fontName="Calibri", fontSize=7.9, leading=10.6, textColor=GREY,
    spaceBefore=4.5, spaceAfter=1, alignment=TA_LEFT,
)
S["capnum"] = ParagraphStyle(
    "capnum", parent=S["caption"], fontName="Calibri-B", textColor=INK,
)
S["th"] = ParagraphStyle(
    "th", fontName="Calibri-B", fontSize=7.7, leading=9.8, textColor=WHITE,
    alignment=TA_LEFT,
)
S["td"] = ParagraphStyle(
    "td", fontName="Cambria", fontSize=8.1, leading=10.7, textColor=BODY,
    alignment=TA_LEFT,
)
S["tdb"] = ParagraphStyle("tdb", parent=S["td"], fontName="Cambria-B", textColor=INK)
S["tdnum"] = ParagraphStyle("tdnum", parent=S["td"], fontName="Consolas",
                            fontSize=7.6, alignment=TA_RIGHT)
S["code"] = ParagraphStyle(
    "code", fontName="Consolas", fontSize=7.9, leading=11.2, textColor=INK,
    alignment=TA_LEFT, spaceAfter=0,
)
S["callout_t"] = ParagraphStyle(
    "callout_t", fontName="Calibri-B", fontSize=8.6, leading=11, textColor=INK,
    spaceAfter=3.2, alignment=TA_LEFT,
)
S["callout_b"] = ParagraphStyle(
    "callout_b", fontName="Cambria", fontSize=8.7, leading=12.2, textColor=BODY,
    alignment=TA_LEFT, spaceAfter=0,
)
S["statv"] = ParagraphStyle(
    "statv", fontName="Calibri-B", fontSize=15.5, leading=17, textColor=BLUE,
    alignment=TA_CENTER, spaceAfter=1.5,
)
S["statl"] = ParagraphStyle(
    "statl", fontName="Calibri", fontSize=6.9, leading=8.8, textColor=GREY,
    alignment=TA_CENTER,
)
S["toc1"] = ParagraphStyle(
    "toc1", fontName="Calibri-B", fontSize=9.6, leading=13, textColor=INK,
)
S["toc2"] = ParagraphStyle(
    "toc2", fontName="Cambria", fontSize=8.6, leading=11.6, textColor=GREY,
)
# Headings must not be orphaned at the foot of a page.
S["h2"].keepWithNext = 1
S["h3"].keepWithNext = 1
S["caption"].keepWithNext = 1

S["refs"] = ParagraphStyle(
    "refs", fontName="Cambria", fontSize=8.3, leading=11.4, textColor=BODY,
    alignment=TA_LEFT, leftIndent=17, firstLineIndent=-17, spaceAfter=5.2,
)

# ------------------------------------------------- provenance vocabulary ---
PROV = {
    "fact":  ("HISTORICAL FACT", TEAL, PALE_TEAL),
    "model": ("MODEL-DERIVED", BLUE, PALE_BLUE),
    "hypo":  ("HYPOTHETICAL", AMBER, PALE_AMBER),
    "built": ("CURRENTLY IMPLEMENTED", TEAL, PALE_TEAL),
    "proto": ("PROTOTYPE CAPABILITY", BLUE, PALE_BLUE),
    "exp":   ("EXPERIMENTAL", AMBER, PALE_AMBER),
    "plan":  ("PLANNED / FUTURE", SLATE, PALE_GREY),
    "limit": ("CURRENT LIMITATION", CRIMSON, PALE_CRIM),
}


def tag(kind: str) -> str:
    """Inline provenance tag for use inside a Paragraph."""
    label, colour, _ = PROV[kind]
    return (f'<font face="Calibri-B" size="6.8" color="{colour.hexval()}">'
            f'{label}</font>&nbsp;&nbsp;')


# ============================================================= flowables ===

class Rule(Flowable):
    def __init__(self, width=None, thickness=0.6, colour=RULE, space=4):
        super().__init__()
        self.width_ = width
        self.thickness = thickness
        self.colour = colour
        self.space = space

    def wrap(self, aw, ah):
        self._aw = self.width_ or aw
        return (self._aw, self.thickness + self.space)

    def draw(self):
        c = self.canv
        c.setStrokeColor(self.colour)
        c.setLineWidth(self.thickness)
        c.line(0, self.space / 2, self._aw, self.space / 2)


class ChapterMark(Flowable):
    """Zero-height marker recording which chapter a page belongs to."""

    def __init__(self, name: str):
        super().__init__()
        self.chapter_name = name

    def wrap(self, aw, ah):
        return (0, 0)

    def draw(self):
        pass


class Callout(Flowable):
    """Tinted box with an accent bar, a title and body text."""

    def __init__(self, title, body, kind="note", width=None):
        super().__init__()
        colour, fill = {
            "note":   (SLATE, PALE_GREY),
            "model":  (BLUE, PALE_BLUE),
            "data":   (TEAL, PALE_TEAL),
            "warn":   (AMBER, PALE_AMBER),
            "limit":  (CRIMSON, PALE_CRIM),
        }[kind]
        self.colour, self.fill = colour, fill
        self.title, self.body = title, body
        self.width_ = width
        self.padx, self.pady = 11.0, 8.0

    def wrap(self, aw, ah):
        self._aw = self.width_ or aw
        inner = self._aw - 2 * self.padx - 3.0
        self._pt = Paragraph(self.title, S["callout_t"]) if self.title else None
        self._pb = Paragraph(self.body, S["callout_b"]) if self.body else None
        h = 2 * self.pady
        if self._pt:
            h += self._pt.wrap(inner, ah)[1] + S["callout_t"].spaceAfter
        if self._pb:
            h += self._pb.wrap(inner, ah)[1]
        self._h = h
        return (self._aw, h + 9)

    def draw(self):
        c = self.canv
        y = 9
        c.setFillColor(self.fill)
        c.roundRect(0, y, self._aw, self._h, 2.5, stroke=0, fill=1)
        c.setFillColor(self.colour)
        c.roundRect(0, y, 2.8, self._h, 1.3, stroke=0, fill=1)
        yy = y + self._h - self.pady
        x = self.padx + 3.0
        if self._pt:
            yy -= self._pt.height
            self._pt.drawOn(c, x, yy)
            yy -= S["callout_t"].spaceAfter
        if self._pb:
            yy -= self._pb.height
            self._pb.drawOn(c, x, yy)


class Stats(Flowable):
    """A row of headline figures."""

    def __init__(self, items, width=None, colour=BLUE):
        super().__init__()
        self.items = items                # list of (value, label)
        self.width_ = width
        self.colour = colour

    def wrap(self, aw, ah):
        self._aw = self.width_ or aw
        n = len(self.items)
        self._cw = (self._aw - (n - 1) * 8) / n
        inner = self._cw - 10
        self._paras = []
        hmax = 0
        for value, label in self.items:
            pv = Paragraph(value, ParagraphStyle("v", parent=S["statv"],
                                                 textColor=self.colour))
            pl = Paragraph(label, S["statl"])
            hv = pv.wrap(inner, ah)[1]
            hl = pl.wrap(inner, ah)[1]
            hmax = max(hmax, hv + 3 + hl)
            self._paras.append((pv, pl, hv, hl))
        self._h = hmax + 17
        return (self._aw, self._h + 8)

    def draw(self):
        c = self.canv
        y = 8
        for i, (pv, pl, hv, hl) in enumerate(self._paras):
            x = i * (self._cw + 8)
            c.setFillColor(PALE_GREY)
            c.roundRect(x, y, self._cw, self._h, 2.5, stroke=0, fill=1)
            c.setStrokeColor(self.colour)
            c.setLineWidth(1.4)
            c.line(x + 10, y + self._h - 1, x + self._cw - 10, y + self._h - 1)
            top = y + self._h - 10
            pv.drawOn(c, x + 5, top - hv)
            pl.drawOn(c, x + 5, top - hv - 3 - hl)


class CodeBlock(Flowable):
    def __init__(self, lines, width=None, caption=None):
        super().__init__()
        self.lines = lines if isinstance(lines, list) else lines.split("\n")
        self.width_ = width

    def wrap(self, aw, ah):
        self._aw = self.width_ or aw
        self._lh = 11.0
        self._h = len(self.lines) * self._lh + 14
        return (self._aw, self._h + 7)

    def draw(self):
        c = self.canv
        y = 7
        c.setFillColor(HexColor("#f6f8fb"))
        c.setStrokeColor(HAIR)
        c.setLineWidth(0.6)
        c.roundRect(0, y, self._aw, self._h, 2.0, stroke=1, fill=1)
        c.setFillColor(BLUE)
        c.roundRect(0, y, 2.4, self._h, 1.1, stroke=0, fill=1)
        c.setFont("Consolas", 7.9)
        c.setFillColor(INK)
        yy = y + self._h - 14
        for ln in self.lines:
            c.drawString(12, yy, ln)
            yy -= self._lh


class DrawingWrap(Flowable):
    """Centre a reportlab Drawing in the frame and reserve its height."""

    def __init__(self, drawing: Drawing, width=None):
        super().__init__()
        self.dr = drawing
        self.width_ = width

    def wrap(self, aw, ah):
        self._aw = self.width_ or aw
        self._scale = min(1.0, self._aw / self.dr.width)
        self._h = self.dr.height * self._scale
        return (self._aw, self._h)

    def draw(self):
        c = self.canv
        c.saveState()
        dx = (self._aw - self.dr.width * self._scale) / 2
        c.translate(dx, 0)
        if self._scale != 1.0:
            c.scale(self._scale, self._scale)
        self.dr.drawOn(c, 0, 0)
        c.restoreState()


# ---------------------------------------------------- numbering registry ---

class Counters:
    def __init__(self):
        self.chapter = 0
        self.figure = 0
        self.table = 0

    def new_chapter(self, n):
        self.chapter = n
        self.figure = 0
        self.table = 0

    def next_figure(self):
        self.figure += 1
        return f"{self.chapter}.{self.figure}"

    def next_table(self):
        self.table += 1
        return f"{self.chapter}.{self.table}"


CT = Counters()


# ------------------------------------------------------- content helpers ---

def P(text, style="body"):
    return Paragraph(text, S[style])


def Lead(text):
    return Paragraph(text, S["lead"])


def H2(text):
    return Paragraph(text, S["h2"])


def H3(text):
    return Paragraph(text, S["h3"])


def Bul(items, style="bullet"):
    return [Paragraph(t, S[style], bulletText="\u2022") for t in items]


def Num(items):
    return [Paragraph(t, S["num"], bulletText=f"{i + 1}.")
            for i, t in enumerate(items)]


def Gap(h=6):
    return Spacer(1, h)


def _caption(kind, number, text, source=None):
    body = f'<font face="Calibri-B" color="#10151d">{kind} {number}.</font>  {text}'
    if source:
        body += (f'  <font color="#8a94a3">Source: {source}</font>')
    return Paragraph(body, S["caption"])


def Fig(filename, caption, source=None, width=CONTENT_W, keep=True):
    """A raster figure with an auto-numbered caption."""
    from PIL import Image as PILImage
    path = FIGDIR / filename
    with PILImage.open(path) as im:
        iw, ih = im.size
    h = width * ih / iw
    img = Image(str(path), width=width, height=h)
    cap = _caption("Figure", CT.next_figure(), caption, source)
    parts = [img, cap, Spacer(1, 6)]
    return [KeepTogether(parts)] if keep else parts


def Dia(drawing, caption, source=None, width=CONTENT_W, keep=True):
    """A vector diagram with an auto-numbered caption."""
    wrap = DrawingWrap(drawing, width=width)
    cap = _caption("Figure", CT.next_figure(), caption, source)
    parts = [wrap, Spacer(1, 3), cap, Spacer(1, 6)]
    return [KeepTogether(parts)] if keep else parts


def Tbl(header, rows, caption, widths=None, source=None, align=None,
        accent=BLUE, highlight=None, keep=None, size=None):
    """A table with an auto-numbered caption above it.

    `align` is a list of 'L' / 'R' per column. `highlight` is a set of row
    indices (0-based, excluding the header) to emphasise.
    """
    ncol = len(header)
    # A short table looks wrong split across a page; a long one looks worse
    # pushed whole onto the next page and leaving half a page blank.
    if keep is None:
        keep = len(rows) <= 4
    widths = widths or [CONTENT_W / ncol] * ncol
    align = align or ["L"] * ncol
    tdstyle = S["td"] if size is None else ParagraphStyle(
        "tdx", parent=S["td"], fontSize=size, leading=size * 1.32)
    tdnum = S["tdnum"] if size is None else ParagraphStyle(
        "tdnx", parent=S["tdnum"], fontSize=size - 0.5,
        leading=size * 1.32)

    data = [[Paragraph(h, S["th"]) for h in header]]
    for r_i, row in enumerate(rows):
        cells = []
        for c_i, cell in enumerate(row):
            st = tdnum if align[c_i] == "R" else tdstyle
            if highlight and r_i in highlight:
                st = ParagraphStyle(f"hl{r_i}{c_i}", parent=st,
                                    fontName="Consolas-B" if align[c_i] == "R"
                                    else "Cambria-B", textColor=INK)
            cells.append(Paragraph(str(cell), st))
        data.append(cells)

    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), accent),
        ("TOPPADDING", (0, 0), (-1, 0), 5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 1), (-1, -2), 0.4, HAIR),
        ("LINEBELOW", (0, -1), (-1, -1), 0.7, RULE),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            cmds.append(("BACKGROUND", (0, i), (-1, i), HexColor("#fafbfd")))
    if highlight:
        for r_i in highlight:
            cmds.append(("BACKGROUND", (0, r_i + 1), (-1, r_i + 1), PALE_BLUE))
    t.setStyle(TableStyle(cmds))

    cap = _caption("Table", CT.next_table(), caption, source)
    parts = [cap, Spacer(1, 3), t, Spacer(1, 9)]
    return [KeepTogether(parts)] if keep else parts


def Chapter(number, title, subtitle, kicker="CHAPTER"):
    """Chapter opener. Always starts a fresh page."""
    CT.new_chapter(number)
    out = [
        PageBreak(),
        ChapterMark(f"{number}. {title}"),
        Spacer(1, 26),
        Paragraph(f"{kicker} {number}", S["h1num"]),
        Paragraph(title, S["h1"]),
        Rule(thickness=1.6, colour=BLUE, space=9),
        Paragraph(subtitle, S["h1sub"]),
        Spacer(1, 15),
    ]
    return out


def FrontSection(title, subtitle=None, mark=None, num=None):
    """Front- or back-matter section. `num` gives numbered items a prefix,
    e.g. num="A" produces Table A.1."""
    if num is not None:
        CT.new_chapter(num)
    out = [
        PageBreak(),
        ChapterMark(mark or title),
        Spacer(1, 22),
        Paragraph(title, S["h1"]),
        Rule(thickness=1.6, colour=BLUE, space=9),
    ]
    if subtitle:
        out.append(Paragraph(subtitle, S["h1sub"]))
    out.append(Spacer(1, 14))
    return out


# ============================================================== document ===

class NumberedCanvas(pdfcanvas.Canvas):
    """Defers page furniture until the total page count is known."""

    doc_ref = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved)
        for i, state in enumerate(self._saved):
            self.__dict__.update(state)
            self._decorate(i + 1, total)
            super().showPage()
        super().save()

    # ------------------------------------------------------------------
    def _decorate(self, page, total):
        doc = NumberedCanvas.doc_ref
        if doc is None or page in getattr(doc, "plain_pages", set()):
            return

        chapter = ""
        if doc is not None:
            best = 0
            for p, name in doc.page_chapter.items():
                if p <= page and p >= best:
                    best, chapter = p, name

        # running header
        if chapter:
            self.setFont("Calibri", 7.2)
            self.setFillColor(FAINT)
            self.drawString(M_L, PAGE_H - M_T + 22, chapter.upper())
            self.setFont("Calibri", 7.2)
            self.drawRightString(PAGE_W - M_R, PAGE_H - M_T + 22,
                                 DOC_TITLE.upper())
            self.setStrokeColor(HAIR)
            self.setLineWidth(0.5)
            self.line(M_L, PAGE_H - M_T + 16, PAGE_W - M_R, PAGE_H - M_T + 16)

        # footer
        self.setStrokeColor(HAIR)
        self.setLineWidth(0.5)
        self.line(M_L, M_B - 16, PAGE_W - M_R, M_B - 16)
        self.setFont("Calibri", 7.2)
        self.setFillColor(FAINT)
        self.drawString(M_L, M_B - 26, "POLARIS")
        self.setFont("Calibri-B", 7.6)
        self.setFillColor(GREY)
        self.drawRightString(PAGE_W - M_R, M_B - 26, f"{page} / {total}")


class PolarisDoc(BaseDocTemplate):
    def __init__(self, path, **kw):
        super().__init__(path, pagesize=A4,
                         leftMargin=M_L, rightMargin=M_R,
                         topMargin=M_T, bottomMargin=M_B,
                         title=DOC_TITLE,
                         author="POLARIS project",
                         subject="AI/ML-enabled Antarctic navigation decision support",
                         **kw)
        self.page_chapter = {}
        self.plain_pages = set()
        frame = Frame(M_L, M_B, CONTENT_W, PAGE_H - M_T - M_B,
                      id="body", leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame], onPage=self._cover_page),
            PageTemplate(id="body", frames=[frame]),
        ])

    def afterFlowable(self, flowable):
        if isinstance(flowable, ChapterMark):
            self.page_chapter[self.page] = flowable.chapter_name

    # -------------------------------------------------------------- cover
    def _cover_page(self, canvas, doc):
        self.plain_pages.add(canvas.getPageNumber())
        draw_cover(canvas)


def draw_cover(c):
    """Full-bleed cover, drawn directly on the canvas."""
    W, H = PAGE_W, PAGE_H
    c.saveState()

    c.setFillColor(NAVY)
    c.rect(0, 0, W, H, stroke=0, fill=1)

    # subtle latitude arcs, a nod to the polar grid
    c.setStrokeColor(HexColor("#16283f"))
    c.setLineWidth(0.7)
    cx, cy = W * 0.5, H * 0.335
    for r in range(40, 460, 34):
        c.circle(cx, cy, r, stroke=1, fill=0)
    c.setStrokeColor(HexColor("#1b3454"))
    for r in (108, 210, 312):
        c.setLineWidth(1.0)
        c.circle(cx, cy, r, stroke=1, fill=0)

    # the real September-maximum concentration field, held back as a watermark
    try:
        c.drawImage(str(FIGDIR / "f_cover_map.png"),
                    cx - 236, cy - 232, width=472, height=472,
                    mask="auto", preserveAspectRatio=True, anchor="c")
    except Exception:
        pass

    # masthead
    c.setFillColor(HexColor("#5fe3d0"))
    c.setFont("Calibri-B", 8.4)
    c.drawString(M_L, H - 86, "TECHNICAL CASE STUDY")
    c.setStrokeColor(HexColor("#5fe3d0"))
    c.setLineWidth(1.4)
    c.line(M_L, H - 94, M_L + 74, H - 94)

    c.setFillColor(WHITE)
    c.setFont("Calibri-B", 58)
    c.drawString(M_L - 2.5, H - 154, "POLARIS")

    c.setFillColor(HexColor("#9fb6cf"))
    c.setFont("Calibri", 13.2)
    c.drawString(M_L, H - 180, "AI/ML-Enabled Antarctic Sea-Ice, Iceberg")
    c.drawString(M_L, H - 198, "and Navigation Decision Support")

    c.setStrokeColor(HexColor("#24405f"))
    c.setLineWidth(0.8)
    c.line(M_L, H - 218, W - M_R, H - 218)

    c.setFillColor(HexColor("#cfe0f0"))
    c.setFont("Cambria-I", 12.4)
    c.drawString(M_L, H - 244,
                 "From a historical Antarctic entrapment to a generalisable")
    c.drawString(M_L, H - 262, "intelligent navigation platform")

    # provenance key, the document's central discipline
    keys = [("HISTORICAL FACT", "#5fe3d0"), ("MODEL-DERIVED", "#7fb3f0"),
            ("HYPOTHETICAL", "#f0c076")]
    x = M_L
    y = 244
    c.setFont("Calibri-B", 6.9)
    for label, col in keys:
        w = pdfmetrics.stringWidth(label, "Calibri-B", 6.9) + 15
        c.setFillColor(HexColor(col))
        c.roundRect(x, y, w, 13, 6.5, stroke=0, fill=1)
        c.setFillColor(NAVY)
        c.drawCentredString(x + w / 2, y + 4.1, label)
        x += w + 6
    c.setFillColor(HexColor("#7f95ab"))
    c.setFont("Calibri", 7.4)
    c.drawString(M_L, y - 14,
                 "Every claim in this document carries one of these three labels.")

    # footer block
    c.setStrokeColor(HexColor("#24405f"))
    c.setLineWidth(0.8)
    c.line(M_L, 150, W - M_R, 150)

    col_w = (W - M_L - M_R) / 3
    entries = [
        ("PROBLEM STATEMENT", ["Smart India Hackathon 2026, PS 59",
                               "Ministry of Earth Sciences / NCPOR"]),
        ("SCOPE OF THIS DOCUMENT", ["Working prototype, measured results",
                                    "Future work labelled throughout"]),
        ("MOTIVATING CASE", ["Akademik Shokalskiy besetment",
                             "Commonwealth Bay, December 2013"]),
    ]
    for i, (head, lines) in enumerate(entries):
        x = M_L + i * col_w
        c.setFillColor(HexColor("#5fe3d0"))
        c.setFont("Calibri-B", 6.8)
        c.drawString(x, 130, head)
        c.setFillColor(HexColor("#9fb6cf"))
        c.setFont("Calibri", 7.8)
        for j, ln in enumerate(lines):
            c.drawString(x, 116 - j * 10.5, ln)

    c.setFillColor(HexColor("#4a5f78"))
    c.setFont("Calibri", 7.2)
    c.drawString(M_L, 66,
                 "Not an NCPOR or MoES publication. Decision support for a human "
                 "navigator, never autonomous navigation.")
    c.setFillColor(HexColor("#3d5470"))
    c.setFont("Calibri", 6.6)
    c.drawString(M_L, 52,
                 "Cover field: NSIDC-0051 sea-ice concentration, 10 September 2023, "
                 "the seasonal maximum in the project's own ingested record.")
    c.restoreState()


def build(path: Path, story: list) -> None:
    doc = PolarisDoc(str(path))
    NumberedCanvas.doc_ref = doc
    doc.multiBuild(story, canvasmaker=NumberedCanvas)
