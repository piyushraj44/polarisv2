"""Physics term of the hybrid iceberg-drift model.

Steady-state force balance between air drag on the sail and water drag on the
keel. With acceleration, Coriolis and the sea-surface tilt neglected (all
small for a multi-kilometre tabular berg over a daily timestep):

    0.5 * Cd_a * rho_a * A_a * |Ua - Ui| * (Ua - Ui)
  + 0.5 * Cd_w * rho_w * A_w * |Uw - Ui| * (Uw - Ui)  =  0

The two drag vectors must be antiparallel and equal in magnitude, which after
a little algebra collapses to a closed form with no iteration:

    alpha = sqrt( Cd_a * rho_a * A_a / (Cd_w * rho_w * A_w) )
    Ui    = (Uw + alpha * Ua) / (1 + alpha)

so the berg travels with the current plus a fraction `alpha/(1+alpha)` of the
wind-minus-current difference. Because sail and keel areas share the same plan
axis, that axis cancels and alpha depends only on the freeboard-to-draft ratio,
which FREEBOARD_FRACTION fixes. Every berg therefore gets alpha = 0.0166, i.e.
roughly 1.6% of the wind, whatever its size. That is the
physical reason the Arctic "2% wind rule" fails in the Antarctic, exactly as
the problem statement notes: these bergs are current-followers, not
wind-followers, because their keels are enormous.

Deliberately NOT modelled here, and left for the learned residual:
  * sea-ice drag - a berg locked into heavy pack moves with the pack, not with
    the water. This is the mechanism behind the B09B grounding and the
    Akademik Shokalskiy entrapment. Sea-ice concentration is a feature of the
    residual model instead.
  * grounding on shoals, calving, and Coriolis-driven inertial loops.
  * the fact that our ocean current is a climatology rather than a reanalysis.

No coefficient here is tuned against the test set. The drag coefficients are
published values and stay fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Published drag coefficients for tabular icebergs.
CD_AIR = 1.3
CD_WATER = 0.9
RHO_AIR = 1.28      # kg m^-3
RHO_WATER = 1027.0  # kg m^-3

# Fraction of a tabular berg's thickness that sits above the waterline. Ice at
# ~890 kg/m3 in seawater at ~1027 kg/m3 floats with roughly 13% exposed.
FREEBOARD_FRACTION = 0.133


@dataclass(frozen=True)
class BergGeometry:
    """Dimensions that set the drag ratio. Lengths in km, depths in m."""

    length_km: float
    width_km: float
    draft_m: float
    freeboard_m: float

    @classmethod
    def from_size(cls, length_km: float, width_km: float,
                  draft_m: float | None = None) -> "BergGeometry":
        """Infer keel and sail from plan dimensions when depth is unknown.

        Tabular-berg thickness scales roughly with horizontal extent; we use a
        conservative relation capped at 400 m, which is about the deepest keel
        observed for Antarctic tabular bergs.
        """
        if draft_m is None:
            thickness = float(np.clip(40.0 + 3.2 * min(length_km, 100.0), 60.0, 400.0))
        else:
            thickness = float(draft_m)
        freeboard = thickness * FREEBOARD_FRACTION / (1.0 - FREEBOARD_FRACTION)
        return cls(length_km=length_km, width_km=width_km,
                   draft_m=thickness, freeboard_m=freeboard)

    @property
    def sail_area_m2(self) -> float:
        """Cross-section presented to the wind, using the longer plan axis."""
        return max(self.length_km, self.width_km) * 1000.0 * self.freeboard_m

    @property
    def keel_area_m2(self) -> float:
        return max(self.length_km, self.width_km) * 1000.0 * self.draft_m

    @property
    def alpha(self) -> float:
        """sqrt of the air-to-water drag ratio. Dimensionless."""
        num = CD_AIR * RHO_AIR * self.sail_area_m2
        den = CD_WATER * RHO_WATER * self.keel_area_m2
        return float(np.sqrt(num / max(den, 1e-9)))

    @property
    def wind_factor(self) -> float:
        """Fraction of the wind-minus-current difference the berg inherits."""
        a = self.alpha
        return a / (1.0 + a)

    def as_dict(self) -> dict:
        return {
            "length_km": self.length_km, "width_km": self.width_km,
            "draft_m": round(self.draft_m, 1), "freeboard_m": round(self.freeboard_m, 1),
            "alpha": round(self.alpha, 5), "wind_factor": round(self.wind_factor, 5),
        }


def physics_velocity(
    u_air: float | np.ndarray,
    v_air: float | np.ndarray,
    u_water: float | np.ndarray,
    v_water: float | np.ndarray,
    geometry: BergGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Steady-state drift velocity in m/s. Vectorised over the inputs."""
    a = geometry.alpha
    u = (np.asarray(u_water, dtype=float) + a * np.asarray(u_air, dtype=float)) / (1.0 + a)
    v = (np.asarray(v_water, dtype=float) + a * np.asarray(v_air, dtype=float)) / (1.0 + a)
    return u, v


# ----------------------------------------------------- ocean current field ---
def climatological_current(
    lat: float | np.ndarray, lon: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Southern Ocean surface current climatology, m/s eastward and northward.

    HONEST LABEL: this is a parametric stand-in for ORAS5 or CMEMS, not a
    reanalysis. It reproduces the two circulation features that dominate
    Antarctic iceberg drift:

      * the Antarctic Circumpolar Current, a broad eastward jet centred near
        55 S with peak speeds around 0.18 m/s,
      * the Antarctic Coastal Current (East Wind Drift), a narrower westward
        flow hugging the continent near 66 S,

    plus the Weddell and Ross gyre closures, which is why bergs calved into
    the Weddell Sea drift north-east along the Peninsula rather than west.

    Production upgrade path: ORAS5 is available from the same Copernicus CDS
    account already configured for ERA5 (`reanalysis-oras5`). Swapping this
    function for a lookup into that field is a contained change; the residual
    model below is what currently absorbs the difference.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lr = np.radians(lon)

    acc = 0.18 * np.exp(-((lat + 55.0) / 8.0) ** 2)
    coastal = -0.12 * np.exp(-((lat + 66.5) / 2.6) ** 2)

    # Gyre closure: a meridional component that flips sign across the basins,
    # strongest in the Weddell (around 40 W) and Ross (around 170 W) sectors.
    gyre = (0.05 * np.exp(-((lat + 68.0) / 6.0) ** 2)
            * (np.cos(lr + np.radians(40.0)) + 0.6 * np.cos(lr - np.radians(170.0))))

    u = acc + coastal
    v = gyre + 0.03 * np.sin(np.radians(2.0 * lon)) * np.exp(-((lat + 62.0) / 8.0) ** 2)
    return u.astype(float), v.astype(float)


# ------------------------------------------------ current source selector ---
def current_source() -> str:
    """Provenance tag for whichever current field `ocean_current` will use."""
    from polaris.data.sources import oras5

    return "oras5-reanalysis" if oras5.is_available() else "analytic-climatology"


def ocean_current(
    lat: float | np.ndarray,
    lon: float | np.ndarray,
    when=None,
    draft_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Best available ocean current at these positions, m/s east and north.

    Prefers the cached ORAS5 reanalysis, which is month-varying and averaged
    over the berg's keel, and falls back to `climatological_current` when that
    cache has not been built. The fallback keeps the whole pipeline runnable
    with no credentials, exactly as the other data sources do, but the two are
    not equivalent and every caller tags which one it used.

    `draft_m` matters: the water-drag term integrates over the keel, so a
    400 m berg is forced by a different mean flow than a 60 m one. The
    analytic fallback has no depth dimension and ignores the argument.
    """
    from polaris.data.sources import oras5

    field = oras5.get_currents()
    if field is not None:
        return field.at(lat, lon, when=when, draft_m=draft_m or 120.0)
    return climatological_current(lat, lon)


def wind_factor_table(freeboard_m: float = 30.0) -> list[dict]:
    """Sensitivity of the wind factor to keel depth, at fixed freeboard.

    Note first that for a *self-similar* tabular berg the wind factor is
    independent of horizontal size: sail and keel areas both scale with the
    same plan length, so the ratio - and therefore alpha - cancels out. That is
    why every intact tabular berg in this model inherits about 1.6% of the
    wind regardless of whether it is 5 km or 80 km across.

    What does change the answer is the freeboard-to-draft ratio. A berg that
    has lost keel mass, capsized, or fragmented into a bergy bit presents the
    same sail over a much shallower keel, and becomes markedly more
    wind-driven. This table is what the explainability panel shows.
    """
    rows = []
    for draft in (40.0, 80.0, 150.0, 250.0, 400.0):
        g = BergGeometry(length_km=20.0, width_km=12.0,
                         draft_m=draft, freeboard_m=freeboard_m)
        rows.append({
            "draft_m": draft,
            "freeboard_m": freeboard_m,
            "freeboard_to_draft": round(freeboard_m / draft, 3),
            "alpha": round(g.alpha, 5),
            "wind_percent": round(100.0 * g.wind_factor, 2),
            "regime": "wind-driven" if g.wind_factor > 0.02 else "current-following",
        })
    return rows
