"""The master grid. Everything geospatial depends on these being right."""

from __future__ import annotations

import numpy as np
import pytest

from polaris.grid import (
    NX, NY, displace_lonlat, get_grid, haversine_km,
)


def test_grid_matches_the_nsidc_product(grid):
    """332x316 at 25 km is the shape NSIDC-0051 actually ships."""
    assert grid.shape == (NY, NX) == (332, 316)
    assert grid.cell_size_m == 25_000.0
    # Corner coordinates of the NSIDC SH polar stereographic grid.
    assert grid.x_centers[0] == pytest.approx(-3_937_500.0)
    assert grid.x_centers[-1] == pytest.approx(3_937_500.0)
    assert grid.y_centers[0] == pytest.approx(4_337_500.0)
    assert grid.y_centers[-1] == pytest.approx(-3_937_500.0)


def test_south_pole_lands_at_the_projection_origin(grid):
    row, col = grid.lonlat_to_rowcol(0.0, -90.0)
    # x=0 -> col 158, y=0 -> row 174.
    assert (int(row), int(col)) == (174, 158)
    assert float(grid.lat[174, 158]) < -88.0


def test_roundtrip_lonlat_rowcol_is_stable(grid):
    """A cell centre must map back into the same cell."""
    for lon, lat in [(76.19, -69.40), (11.73, -70.77), (144.33, -66.87),
                     (-45.0, -65.0), (170.0, -72.0), (-170.0, -74.0)]:
        row, col = grid.lonlat_to_rowcol(lon, lat)
        back_lon, back_lat = grid.rowcol_to_lonlat(row, col)
        again_row, again_col = grid.lonlat_to_rowcol(float(back_lon), float(back_lat))
        assert (int(row), int(col)) == (int(again_row), int(again_col))
        # Within half a diagonal of the original point.
        assert float(haversine_km(lon, lat, back_lon, back_lat)) < 18.0


def test_latitude_field_is_physically_sane(grid):
    lat, lon = grid.lat_lon
    assert lat.shape == grid.shape
    assert lat.min() > -90.1
    assert lat.max() < -39.0        # the grid never reaches the tropics
    assert -180.0 <= lon.min() and lon.max() <= 180.0
    assert np.isfinite(lat).all() and np.isfinite(lon).all()


def test_haversine_against_known_distances():
    # Cape Town to Prydz Bay, roughly 5260 km.
    assert float(haversine_km(18.42, -33.93, 76.19, -69.40)) == pytest.approx(5264, abs=40)
    # One degree of latitude is about 111 km anywhere.
    assert float(haversine_km(0.0, -60.0, 0.0, -61.0)) == pytest.approx(111.2, abs=1.0)
    # A point is zero km from itself.
    assert float(haversine_km(10.0, -65.0, 10.0, -65.0)) == pytest.approx(0.0, abs=1e-9)


def test_haversine_is_symmetric_and_vectorised():
    a = float(haversine_km(20.0, -60.0, 40.0, -70.0))
    b = float(haversine_km(40.0, -70.0, 20.0, -60.0))
    assert a == pytest.approx(b)

    lons = np.array([20.0, 30.0, 40.0])
    lats = np.array([-60.0, -65.0, -70.0])
    out = haversine_km(0.0, -60.0, lons, lats)
    assert out.shape == (3,)
    assert (out > 0).all()


def test_displacement_moves_the_expected_distance():
    """1 m/s for a day is 86.4 km."""
    lon, lat = displace_lonlat(0.0, -65.0, 0.0, 1.0, 86400.0)
    assert lon == pytest.approx(0.0, abs=1e-6)
    assert float(haversine_km(0.0, -65.0, lon, lat)) == pytest.approx(86.4, abs=1.0)

    lon, lat = displace_lonlat(0.0, -65.0, 1.0, 0.0, 86400.0)
    assert float(haversine_km(0.0, -65.0, lon, lat)) == pytest.approx(86.4, abs=2.0)


def test_displacement_wraps_the_antimeridian():
    lon, lat = displace_lonlat(179.9, -65.0, 20.0, 0.0, 86400.0)
    assert -180.0 <= lon <= 180.0
    assert lon < 0.0        # crossed into the western hemisphere


def test_contains_lonlat_rejects_the_tropics(grid):
    assert grid.contains_lonlat(76.0, -66.0)
    assert grid.contains_lonlat(0.0, -89.0)
    assert not grid.contains_lonlat(0.0, 0.0)
    assert not grid.contains_lonlat(18.42, -33.93)   # Cape Town is off-grid


def test_indices_are_clipped_not_wrapped(grid):
    """An out-of-domain point must clamp to the edge, never wrap around."""
    row, col = grid.lonlat_to_rowcol(0.0, -10.0)
    assert 0 <= int(row) < grid.ny
    assert 0 <= int(col) < grid.nx
