"""IMO POLARIS: the Polar Code's Risk Index Outcome (RIO) along a route.

POLARIS here is the IMO methodology of that name (Polar Operational Limit
Assessment Risk Indexing System), not this product, which happens to share
the word. Everything below comes from one document:

    IMO MSC.1/Circ.1519, 6 June 2016, "Guidance on methodologies for
    assessing operational capabilities and limitations in ice", Appendix.

      Table 1.3  Risk Index Values                        -> RIV_TABLE
      Table 1.4  Risk Index Values, decayed ice           -> RIV_TABLE_DECAYED
      1.2.2      RIO = C1 x RIV1 + C2 x RIV2 + ... + Cn x RIVn,
                 C in tenths, over every ice type in the ice regime
      Annex 2    "Ice regime means ... any mix of ice types, including open
                 water", so ice-free water is a term of the sum
      Table 1.1  Risk Index Outcome criteria              -> operation_level
      Table 1.2  Recommended speed limits, elevated risk  -> ELEVATED_SPEED_LIMIT_KN

No value in this module is estimated, tuned or interpolated. The two tables
are the circular's own, row for row, and the test suite checks every cell.

WHAT THIS SYSTEM CAN AND CANNOT FEED IT
---------------------------------------
NSIDC-0051 gives sea-ice CONCENTRATION, not stage of development, and
POLARIS needs both. So every ice regime is modelled as one ice type plus
ice-free water: C_ice = 10 x concentration and C_ice-free = 10 - C_ice.
The ice type defaults to THICK FIRST YEAR ICE, the heaviest first-year type
in Table 1.3. That is conservative for first-year ice and is NOT conservative
where second-year or multi-year ice is present, which the Antarctic also
holds, notably in the western Weddell Sea. Every result carries this
assumption with it, word for word.

Table 1.3 is the one used. Table 1.4 applies only "if ice decay is confirmed
by ice information/visual observation by personnel on board qualified in
accordance with chapter 12 of the Polar Code" (1.1.3); a satellite field
cannot confirm that, so the planner never selects it by itself.

Glacial ice is outside the RIO: 1.7.3 asks for a safe stand-off distance
from it in addition, which is the iceberg safety zone this system keeps.

The circular's own framing applies to every number here: POLARIS "should not
be interpreted as a 'Go/No Go' tool but as a decision support tool" (Annex,
1.4). The navigator decides.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

from polaris.db.models import IceClass

SOURCE = "IMO MSC.1/Circ.1519 (POLARIS), Appendix"

# Column order of Tables 1.3 and 1.4, with the circular's own headings.
ICE_TYPES: tuple[tuple[str, str], ...] = (
    ("ice_free", "Ice-Free"),
    ("new_ice", "New Ice"),
    ("grey_ice", "Grey Ice"),
    ("grey_white_ice", "Grey White Ice"),
    ("thin_fy_1", "Thin First Year Ice 1st Stage"),
    ("thin_fy_2", "Thin First Year Ice 2nd Stage"),
    ("medium_fy_lt_1m", "Medium First Year Ice less than 1 m thick"),
    ("medium_fy", "Medium First Year Ice"),
    ("thick_fy", "Thick First Year Ice"),
    ("second_year", "Second Year Ice"),
    ("light_my", "Light Multi Year Ice, less than 2.5 m thick"),
    ("heavy_my", "Heavy Multi Year Ice"),
)
ICE_TYPE_KEYS: tuple[str, ...] = tuple(k for k, _ in ICE_TYPES)
ICE_TYPE_LABEL: dict[str, str] = dict(ICE_TYPES)
_COL: dict[str, int] = {k: i for i, k in enumerate(ICE_TYPE_KEYS)}

DEFAULT_ICE_TYPE = "thick_fy"

# Table 1.3 Risk Index Values. One row per ice class, columns as ICE_TYPES.
RIV_TABLE: dict[str, tuple[int, ...]] = {
    "PC1": (3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1),
    "PC2": (3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 0),
    "PC3": (3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 0, -1),
    "PC4": (3, 3, 3, 3, 2, 2, 2, 2, 1, 0, -1, -2),
    "PC5": (3, 3, 3, 3, 2, 2, 1, 1, 0, -1, -2, -2),
    "PC6": (3, 2, 2, 2, 2, 1, 1, 0, -1, -2, -3, -3),
    "PC7": (3, 2, 2, 2, 1, 1, 0, -1, -2, -3, -3, -3),
    "IA Super": (3, 2, 2, 2, 2, 1, 0, -1, -2, -3, -4, -4),
    "IA": (3, 2, 2, 2, 1, 0, -1, -2, -3, -4, -5, -5),
    "IB": (3, 2, 2, 1, 0, -1, -2, -3, -4, -5, -6, -6),
    "IC": (3, 2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8),
    "Not Ice Strengthened": (3, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, -8),
}

# Table 1.4 Risk Index Values - decayed ice conditions.
RIV_TABLE_DECAYED: dict[str, tuple[int, ...]] = {
    "PC1": (3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1),
    "PC2": (3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 0),
    "PC3": (3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 0, -1),
    "PC4": (3, 3, 3, 3, 2, 2, 2, 2, 1, 0, -1, -2),
    "PC5": (3, 3, 3, 3, 2, 2, 2, 2, 1, -1, -2, -2),
    "PC6": (3, 2, 2, 2, 2, 1, 2, 1, 0, -2, -3, -3),
    "PC7": (3, 2, 2, 2, 1, 1, 1, 0, -1, -3, -3, -3),
    "IA Super": (3, 2, 2, 2, 2, 1, 1, 0, -1, -3, -4, -4),
    "IA": (3, 2, 2, 2, 1, 0, 0, -1, -2, -4, -5, -5),
    "IB": (3, 2, 2, 1, 0, -1, -1, -2, -3, -5, -6, -6),
    "IC": (3, 2, 1, 0, -1, -2, -2, -3, -4, -6, -7, -8),
    "Not Ice Strengthened": (3, 1, 0, -1, -2, -3, -3, -4, -5, -7, -8, -8),
}

# The row of the circular's tables each hull class in this system takes.
CLASS_ROW: dict[IceClass, str] = {
    IceClass.PC3: "PC3",
    IceClass.PC5: "PC5",
    IceClass.PC7: "PC7",
    IceClass.IA_SUPER: "IA Super",
    IceClass.IA: "IA",
    IceClass.NONE: "Not Ice Strengthened",
}

# Table 1.1 has one column for PC1-PC7 and one for every class below PC7
# and ships not assigned an ice class.
POLAR_CLASS_ROWS = frozenset({"PC1", "PC2", "PC3", "PC4", "PC5", "PC6", "PC7"})

# Table 1.2: PC1 11 kn, PC2 8 kn, PC3-PC5 5 kn, below PC5 3 kn.
ELEVATED_SPEED_LIMIT_KN: dict[str, int] = {
    "PC1": 11, "PC2": 8, "PC3": 5, "PC4": 5, "PC5": 5,
    "PC6": 3, "PC7": 3, "IA Super": 3, "IA": 3, "IB": 3, "IC": 3,
    "Not Ice Strengthened": 3,
}

LEVELS: tuple[str, ...] = ("normal", "elevated", "special")
LEVEL_LABEL: dict[str, str] = {
    "normal": "Normal operation",
    "elevated": "Elevated operational risk",
    "special": "Operation subject to special consideration",
}
_RANK = {lv: i for i, lv in enumerate(LEVELS)}

# Concentrations arrive as float32 fields, so a regime a chart would call
# exactly 6 tenths reads as 6.0000002. Tenths are taken to four decimals and
# the outcome to six before it is compared with a threshold, so float noise
# can never move a regime across one; real data resolve nothing that fine.
_TENTHS_DECIMALS = 4
_RIO_DECIMALS = 6


def class_row(ice_class: IceClass | str) -> str:
    """The circular's table row for a hull class, or a row name given directly."""
    if isinstance(ice_class, IceClass):
        return CLASS_ROW[ice_class]
    if ice_class in RIV_TABLE:
        return ice_class
    return CLASS_ROW[IceClass(ice_class)]


def riv(ice_class: IceClass | str, ice_type: str, decayed: bool = False) -> int:
    """Risk Index Value for one ice class and ice type, from Table 1.3 (or 1.4)."""
    if ice_type not in _COL:
        raise ValueError(f"Unknown ice type {ice_type!r}; expected one of {ICE_TYPE_KEYS}")
    table = RIV_TABLE_DECAYED if decayed else RIV_TABLE
    return table[class_row(ice_class)][_COL[ice_type]]


def rio(regime: Mapping[str, float], ice_class: IceClass | str,
        decayed: bool = False) -> float:
    """RIO of an ice regime given as tenths per ice type, summing to 10 (1.2.2)."""
    total = 0.0
    tenths_sum = 0.0
    for ice_type, tenths in regime.items():
        tenths = float(tenths)
        if tenths < 0.0:
            raise ValueError(f"Negative concentration for {ice_type!r}: {tenths}")
        tenths_sum += tenths
        total += tenths * riv(ice_class, ice_type, decayed)
    if abs(tenths_sum - 10.0) > 1e-6:
        raise ValueError("An ice regime's concentrations, ice-free water included, "
                         f"must sum to 10 tenths; these sum to {tenths_sum:g}.")
    return total


def rio_from_concentration(sic, ice_class: IceClass | str,
                           ice_type: str = DEFAULT_ICE_TYPE,
                           decayed: bool = False):
    """RIO of `sic` (0-1) of one ice type, the rest ice-free; scalar or array."""
    c = np.clip(np.asarray(sic, dtype=float), 0.0, 1.0)
    ice_tenths = np.round(10.0 * c, _TENTHS_DECIMALS)
    free_tenths = 10.0 - ice_tenths
    out = (free_tenths * riv(ice_class, "ice_free", decayed)
           + ice_tenths * riv(ice_class, ice_type, decayed))
    return float(out) if np.ndim(out) == 0 else out


def operation_level(rio_value: float, ice_class: IceClass | str) -> str:
    """Table 1.1: 'normal', 'elevated' or 'special' for a RIO and hull class."""
    value = round(float(rio_value), _RIO_DECIMALS)
    if value >= 0.0:
        return "normal"
    if class_row(ice_class) in POLAR_CLASS_ROWS and value >= -10.0:
        return "elevated"
    return "special"


def assumption_text(ice_type: str = DEFAULT_ICE_TYPE, decayed: bool = False) -> str:
    """The ice-type and table assumption every route RIO is computed under."""
    table = "Table 1.4 (decayed ice, confirmed on board)" if decayed else "Table 1.3"
    return (f"{table}. The forecast gives concentration, not ice type: all ice "
            f"is taken as {ICE_TYPE_LABEL[ice_type]}, with the rest of each cell "
            f"ice-free water. Second-year or multi-year ice would lower the RIO.")


def route_assessment(readings: Iterable[Mapping], ice_class: IceClass | str,
                     ice_type: str = DEFAULT_ICE_TYPE,
                     decayed: bool = False) -> dict:
    """RIO along a route from per-segment ice readings at arrival time.

    Each reading carries `distance_km`, `sic` (None past the forecast
    horizon: unassessed, never assumed clear), `at_hours`, `lead_day`, `lat`
    and `lon`. The route's level is the worst any assessed segment reaches.
    """
    row = class_row(ice_class)
    km = {lv: 0.0 for lv in LEVELS}
    unassessed_km = 0.0
    worst = None
    first_below_zero = None
    worst_level = None

    readings = list(readings)
    assessed = [r for r in readings if r.get("sic") is not None]
    # Every RIO in one array call: element for element what the scalar gives.
    values = iter(np.atleast_1d(rio_from_concentration(
        np.array([float(r["sic"]) for r in assessed], dtype=float),
        row, ice_type, decayed)).tolist()) if assessed else iter(())

    for r in readings:
        d = float(r.get("distance_km") or 0.0)
        sic = r.get("sic")
        if sic is None:
            unassessed_km += d
            continue
        value = next(values)
        level = operation_level(value, row)
        km[level] += d
        point = {"at_hours": round(float(r.get("at_hours") or 0.0), 2),
                 "lead_day": r.get("lead_day"),
                 "lat": round(float(r["lat"]), 5), "lon": round(float(r["lon"]), 5),
                 # + 0.0 so a value that rounds to zero never reads "-0.0".
                 "sic": round(float(sic), 3), "rio": round(value, 2) + 0.0,
                 "level": level}
        if worst is None or value < worst["_rio"]:
            worst = {**point, "_rio": value}
        if first_below_zero is None and level != "normal":
            first_below_zero = point
        if worst_level is None or _RANK[level] > _RANK[worst_level]:
            worst_level = level

    if worst is not None:
        worst.pop("_rio")
    assessed_km = sum(km.values())
    return {
        "method": SOURCE,
        "table": "1.4" if decayed else "1.3",
        "ice_class_row": row,
        "ice_type": ice_type,
        "ice_type_label": ICE_TYPE_LABEL[ice_type],
        "assumption": assumption_text(ice_type, decayed),
        "rio_min": worst["rio"] if worst else None,
        "level": worst_level,
        "level_label": LEVEL_LABEL[worst_level] if worst_level else None,
        "km": {lv: round(v, 1) for lv, v in km.items()},
        "assessed_km": round(assessed_km, 1),
        "unassessed_km": round(unassessed_km, 1),
        "worst": worst,
        "first_non_normal": first_below_zero,
        "speed_limit_kn": (ELEVATED_SPEED_LIMIT_KN[row]
                           if worst_level == "elevated" else None),
    }
