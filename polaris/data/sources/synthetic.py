"""Physically-plausible synthetic stand-ins for NSIDC and ERA5.

This module exists so the whole system can be trained, evaluated and demoed on
a machine with no network access and no Earthdata/CDS account. It is a
*fallback*, never a silent one: every array produced here is tagged
`DataSource.SYNTHETIC`, the tag is carried through the model registry into the
API response `meta.data_source`, and the API sets `meta.synthetic = true`.

What is modelled, and why it is learnable rather than noise:

* A seasonal ice-edge latitude per longitude sector (Antarctic minimum in late
  February, maximum in late September), so the annual cycle is real.
* A smooth spatial anomaly field advected eastward by a circumpolar drift and
  damped by an AR(1) process. That gives the field genuine spatio-temporal
  structure a ConvLSTM can learn and persistence cannot fully capture, which
  is exactly the property under test.
* Surface forcing (10 m wind, 2 m temperature, mean sea-level pressure) built
  from a zonal westerly jet plus three travelling low-pressure systems, with
  the wind field derived from the pressure field geostrophically. The forcing
  is therefore physically consistent with the pressure field rather than four
  independent noise channels.

Nothing here is a substitute for real data and nothing here should be shown to
a judge as an observation.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from polaris.grid import MasterGrid, get_grid

# Approximate Antarctic coastal latitude sampled every 10 deg of longitude,
# starting at 180 W and running east. Used ONLY to build a land mask when no
# real NSIDC granule is available; the real mask is read from the NSIDC flag
# values whenever the download succeeds.
_COAST_LON = np.arange(-180.0, 181.0, 10.0)
_COAST_LAT = np.array([
    -78.0, -78.5, -77.5, -76.2, -75.2, -74.6, -74.2, -74.4, -74.6, -73.6,
    -72.2, -68.4, -64.0, -74.0, -77.6, -77.8, -75.6, -72.0, -70.2, -70.0,
    -70.0, -69.0, -68.2, -67.2, -67.4, -68.4, -68.8, -66.8, -66.4, -66.5,
    -66.5, -66.5, -66.8, -68.4, -70.4, -72.6, -78.0,
])

# Mean ice-edge latitude at the seasonal minimum and maximum, per sector.
_EDGE_MIN_LAT = -72.2   # late February, tuned to a ~3.0 Mkm2 minimum extent
_EDGE_MAX_LAT = -62.0   # late September, tuned to a ~18.6 Mkm2 maximum extent

_DOY_MIN = 52.0    # ~21 February
_DOY_MAX = 265.0   # ~22 September


def _coast_lat(lon: np.ndarray) -> np.ndarray:
    """Interpolated coastal latitude for each longitude."""
    return np.interp(np.asarray(lon), _COAST_LON, _COAST_LAT)


def build_land_mask(grid: MasterGrid | None = None) -> np.ndarray:
    """Boolean land mask, True where the cell is land or ice shelf."""
    grid = grid or get_grid()
    lat, lon = grid.lat_lon
    return lat <= _coast_lat(lon)


def build_valid_mask(grid: MasterGrid | None = None) -> np.ndarray:
    """Ocean cells inside the useful analysis domain.

    Excludes land and the far-field corners of the projection where the grid
    reaches into the subtropics and sea ice never occurs.
    """
    grid = grid or get_grid()
    lat, _ = grid.lat_lon
    return (~build_land_mask(grid)) & (lat <= -50.0)


def _seasonal_edge_lat(doy: np.ndarray | float) -> np.ndarray:
    """Ice-edge latitude from day of year, sinusoidal between min and max."""
    doy = np.asarray(doy, dtype=float)
    phase = 2.0 * np.pi * (doy - _DOY_MIN) / 365.25
    amp = 0.5 * (_EDGE_MAX_LAT - _EDGE_MIN_LAT)
    mid = 0.5 * (_EDGE_MAX_LAT + _EDGE_MIN_LAT)
    return mid - amp * np.cos(phase)


def _sector_offset(lon: np.ndarray) -> np.ndarray:
    """Longitude-dependent ice-edge offset in degrees of latitude.

    Reproduces the first-order regional asymmetry: the Weddell and Ross gyres
    push ice much further north than the Indian-Ocean sector does.
    """
    lr = np.radians(lon)
    return (
        2.6 * np.cos(lr + np.radians(45.0))      # Weddell bulge
        + 1.4 * np.cos(2.0 * lr - np.radians(30.0))
        + 0.8 * np.sin(3.0 * lr)
    )


def _smooth(field: np.ndarray, passes: int = 6) -> np.ndarray:
    """Cheap separable box smoothing. Avoids a SciPy dependency here."""
    out = field.astype(np.float32)
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4.0 * out
        ) / 8.0
    return out


class SyntheticOcean:
    """Generates a temporally-consistent synthetic sea-ice and forcing series.

    One instance produces one deterministic realisation for a given seed. Call
    `series(start, end)` once; do not interleave calls, because the anomaly
    field carries state forward in time on purpose.
    """

    def __init__(self, grid: MasterGrid | None = None, seed: int = 20260101) -> None:
        self.grid = grid or get_grid()
        self.rng = np.random.default_rng(seed)
        self.lat, self.lon = self.grid.lat_lon
        self.land = build_land_mask(self.grid)
        self.valid = build_valid_mask(self.grid)
        self._anom = self._random_field(scale=0.16)
        self._lows = self._init_lows()

    # ------------------------------------------------------------ helpers ---
    def _random_field(self, scale: float) -> np.ndarray:
        raw = self.rng.standard_normal(self.grid.shape).astype(np.float32)
        sm = _smooth(raw, passes=10)
        sd = float(sm.std()) or 1.0
        return (sm / sd * scale).astype(np.float32)

    def _init_lows(self) -> list[dict]:
        """Three travelling Southern Ocean lows, incl. an Amundsen Sea Low."""
        return [
            {"lon": -110.0, "lat": -68.0, "depth": 2600.0, "speed": 7.5},
            {"lon": 20.0, "lat": -63.0, "depth": 2100.0, "speed": 9.0},
            {"lon": 130.0, "lat": -61.0, "depth": 1800.0, "speed": 8.2},
        ]

    # -------------------------------------------------------------- fields ---
    def _sic_climatology(self, day: date) -> np.ndarray:
        doy = float(day.timetuple().tm_yday)
        edge = _seasonal_edge_lat(doy) + _sector_offset(self.lon)
        # Logistic ramp from open water at the edge to near-full pack poleward.
        width = 2.4  # degrees of latitude over which SIC goes 0.1 -> 0.9
        sic = 1.0 / (1.0 + np.exp((self.lat - edge) / (width / 4.4)))
        # The interior pack does not reach 100% everywhere; leads and polynyas.
        sic = 0.97 * sic
        return sic.astype(np.float32)

    def _step_anomaly(self) -> None:
        """AR(1) in time, advected one cell eastward along the drift."""
        rolled = np.roll(self._anom, shift=1, axis=1)
        fresh = self._random_field(scale=0.16)
        self._anom = (0.90 * rolled + 0.30 * fresh).astype(np.float32)
        sd = float(self._anom[self.valid].std()) or 1.0
        self._anom = (self._anom / sd * 0.15).astype(np.float32)

    def _step_lows(self) -> None:
        for low in self._lows:
            low["lon"] = ((low["lon"] + low["speed"] + 180.0) % 360.0) - 180.0
            low["lat"] = float(np.clip(
                low["lat"] + self.rng.normal(0.0, 0.35), -72.0, -55.0))
            low["depth"] = float(np.clip(
                low["depth"] + self.rng.normal(0.0, 90.0), 900.0, 3400.0))

    def _pressure(self, day: date) -> np.ndarray:
        """Mean sea-level pressure in Pa."""
        doy = float(day.timetuple().tm_yday)
        # Zonal structure: subpolar trough near 65 S, high over the plateau.
        base = (
            100_800.0
            + 1_500.0 * np.tanh((self.lat + 65.0) / 8.0)
            + 250.0 * np.cos(2.0 * np.pi * doy / 365.25)
        )
        field = base.astype(np.float32)
        for low in self._lows:
            dlon = np.radians(((self.lon - low["lon"] + 180.0) % 360.0) - 180.0)
            dlat = np.radians(self.lat - low["lat"])
            # Great-circle-ish separation in degrees, scaled by cos(lat).
            r = np.degrees(np.sqrt((dlon * np.cos(np.radians(self.lat))) ** 2 + dlat ** 2))
            field = field - low["depth"] * np.exp(-(r / 9.0) ** 2)
        return field.astype(np.float32)

    def _wind_from_pressure(self, msl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Geostrophic wind plus a cross-isobar ageostrophic component.

        Southern hemisphere: f < 0, so the geostrophic relation flips sign
        relative to the northern hemisphere. Flow is clockwise around a low.
        """
        dy_m = -self.grid.cell_size_m   # row index increases southward
        dx_m = self.grid.cell_size_m
        dpdy, dpdx = np.gradient(msl.astype(np.float64), dy_m, dx_m)

        omega = 7.2921e-5
        f = 2.0 * omega * np.sin(np.radians(self.lat))
        f = np.where(np.abs(f) < 2.0e-5, -2.0e-5, f)
        rho = 1.28

        ug = dpdy / (rho * f)
        vg = -dpdx / (rho * f)
        # Surface friction: back the wind ~25 deg toward low pressure, scale 0.7.
        ang = np.radians(25.0)
        u = 0.7 * (ug * np.cos(ang) - vg * np.sin(ang))
        v = 0.7 * (ug * np.sin(ang) + vg * np.cos(ang))
        cap = 32.0
        return (np.clip(u, -cap, cap).astype(np.float32),
                np.clip(v, -cap, cap).astype(np.float32))

    def _t2m(self, day: date, sic: np.ndarray) -> np.ndarray:
        """2 m air temperature in kelvin."""
        doy = float(day.timetuple().tm_yday)
        seasonal = -14.0 * np.cos(2.0 * np.pi * (doy - 15.0) / 365.25)
        t = 273.15 + 6.0 + 0.85 * (self.lat + 50.0) + seasonal
        t = t - 7.0 * sic          # ice cover insulates the ocean, cools the air
        t = t - 9.0 * self.land    # continental interior is much colder
        return t.astype(np.float32)

    def _ocean_current(self) -> tuple[np.ndarray, np.ndarray]:
        """Static background current: ACC eastward, coastal current westward."""
        acc = 0.16 * np.exp(-((self.lat + 57.0) / 7.0) ** 2)
        coastal = -0.11 * np.exp(-((self.lat + 66.5) / 3.0) ** 2)
        speed = acc + coastal
        # Rotate slightly so the flow follows the coast rather than pure zonal.
        u = speed
        v = 0.22 * speed * np.sin(np.radians(2.0 * self.lon))
        return u.astype(np.float32), v.astype(np.float32)

    # --------------------------------------------------------------- public ---
    def series(self, start: date, end: date) -> dict[str, np.ndarray | list[date]]:
        """Generate the full daily series. Returns arrays of shape (T, ny, nx)."""
        days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        n = len(days)
        ny, nx = self.grid.shape

        sic = np.zeros((n, ny, nx), dtype=np.float32)
        u10 = np.zeros_like(sic)
        v10 = np.zeros_like(sic)
        t2m = np.zeros_like(sic)
        msl = np.zeros_like(sic)

        for i, day in enumerate(days):
            self._step_anomaly()
            self._step_lows()

            clim = self._sic_climatology(day)
            p = self._pressure(day)
            u, v = self._wind_from_pressure(p)

            # Ice responds to the forcing: offshore (southerly) wind opens the
            # pack near the edge, onshore wind compacts it. Small but real.
            wind_effect = -0.010 * v * (clim > 0.05) * (clim < 0.95)
            field = np.clip(clim + self._anom * (clim > 0.02) + wind_effect, 0.0, 1.0)
            field[self.land] = 0.0
            field[~self.valid] = 0.0

            sic[i] = field
            u10[i] = u
            v10[i] = v
            msl[i] = p
            t2m[i] = self._t2m(day, field)

        uo, vo = self._ocean_current()
        return {
            "dates": days,
            "sic": sic,
            "u10": u10,
            "v10": v10,
            "t2m": t2m,
            "msl": msl,
            "uo": np.repeat(uo[None, ...], n, axis=0),
            "vo": np.repeat(vo[None, ...], n, axis=0),
            "land_mask": self.land,
            "valid_mask": self.valid,
        }
