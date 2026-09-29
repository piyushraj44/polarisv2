"""ORAS5 ingestion: depth averaging, tripolar regridding, and the fallback.

These tests never touch the network. ORAS5 delivers several GB per
variable-year, so the pipeline is exercised against a synthetic file that has
the same awkward shape as the real thing: 2D `nav_lat` / `nav_lon` on a
curvilinear grid, a 75-level depth axis, land as NaN, and shelf columns that
run out of water part way down.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from polaris.data.sources import oras5
from polaris.grid import get_grid

xr = pytest.importorskip("xarray")


# --------------------------------------------------------------- helpers ---
def _orca_like(tmp_path, month=3, u_value=0.25, ny=90, nx=180):
    """A small ORCA-style monthly velocity file with a known answer.

    The velocity is `u_value` everywhere in the top 200 m and 0 below, so the
    thickness-weighted mean over 0->draft has a closed form we can assert on.
    """
    lat1d = np.linspace(-78.0, -30.0, ny)
    lon1d = np.linspace(-180.0, 179.0, nx)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    # Bend the grid so nav_lat/nav_lon are genuinely 2D, as ORCA025 is.
    lat2d = lat2d + 0.4 * np.cos(np.radians(lon2d))

    depth = np.concatenate([np.linspace(5.0, 200.0, 20),
                            np.linspace(220.0, 5500.0, 55)])
    cube = np.zeros((len(depth), ny, nx), dtype=np.float32)
    cube[depth <= 200.0] = u_value

    # A land block and a shallow shelf that has no water below 100 m.
    cube[:, :5, :] = np.nan
    cube[depth > 100.0, 5:10, :] = np.nan

    ds = xr.Dataset(
        {"vozocrte": (("deptht", "y", "x"), cube)},
        coords={
            "deptht": ("deptht", depth),
            "nav_lat": (("y", "x"), lat2d.astype(np.float32)),
            "nav_lon": (("y", "x"), lon2d.astype(np.float32)),
            "time_counter": ("time_counter", [np.datetime64(f"2022-{month:02d}-15")]),
        },
    )
    path = tmp_path / f"vozocrte_ORAS5_1m_2022{month:02d}_grid_U_02.nc"
    ds.to_netcdf(path)
    return path


# ------------------------------------------------------- depth averaging ---
def test_depth_mean_is_thickness_weighted_not_level_weighted():
    """Uneven level thickness must not bias the keel average.

    Two thin levels near the surface and one thick level below should give a
    mean dominated by the thick level, which a naive mean over levels gets
    badly wrong.
    """
    depth = np.array([5.0, 15.0, 100.0])
    cube = np.array([1.0, 1.0, 0.0]).reshape(3, 1, 1)

    out = oras5._depth_mean_to_drafts(cube, depth)
    drafts = np.asarray(oras5.DRAFT_LEVELS)

    # Level edges: 0, 10, 57.5, 142.5. Over 0->120 m the two ones contribute
    # 10 + 47.5 = 57.5 m of the 120 m column, the zero contributes 62.5 m.
    i120 = int(np.where(drafts == 120.0)[0][0])
    assert out[i120, 0, 0] == pytest.approx(57.5 / 120.0, rel=1e-6)

    # A naive mean over the three levels would be 2/3, which is very different.
    assert abs(out[i120, 0, 0] - 2.0 / 3.0) > 0.1


def test_depth_mean_shallower_than_draft_uses_available_water():
    """A shelf column with no water below 50 m must not become NaN at 400 m."""
    depth = np.array([5.0, 25.0, 300.0])
    cube = np.array([0.4, 0.4, np.nan]).reshape(3, 1, 1)

    out = oras5._depth_mean_to_drafts(cube, depth)
    assert np.isfinite(out[-1, 0, 0])
    assert out[-1, 0, 0] == pytest.approx(0.4, rel=1e-6)


def test_depth_mean_all_land_stays_nan():
    depth = np.array([5.0, 25.0, 300.0])
    cube = np.full((3, 1, 1), np.nan)
    out = oras5._depth_mean_to_drafts(cube, depth)
    assert np.all(np.isnan(out))


# ------------------------------------------------------------ regridding ---
def test_regridder_reproduces_a_known_smooth_field():
    """IDW onto the master grid must recover a field it was built from."""
    lat = np.linspace(-80.0, -40.0, 60)
    lon = np.linspace(-180.0, 179.0, 120)
    lon2d, lat2d = np.meshgrid(lon, lat)

    rg = oras5._Regridder(lat2d.ravel(), lon2d.ravel())
    truth = np.sin(np.radians(lat2d)).ravel()
    out = rg.apply(truth)

    grid = get_grid()
    glat, _ = grid.lat_lon
    expect = np.sin(np.radians(glat))

    inside = np.isfinite(out) & (glat <= -45.0) & (glat >= -78.0)
    assert inside.sum() > 1000
    assert np.abs(out[inside] - expect[inside]).max() < 0.02


def test_regridder_has_no_antimeridian_seam():
    """Points either side of 180 E must interpolate, not clamp.

    A KD-tree built on raw lon/lat would treat -179 and +179 as 358 degrees
    apart. Building it on unit-sphere xyz is what makes this pass.
    """
    lat = np.full(400, -65.0)
    lon = np.linspace(-180.0, 179.1, 400)
    rg = oras5._Regridder(lat, lon)

    # A field that is smooth across the seam in real space.
    truth = np.cos(np.radians(lon))
    out = rg.apply(truth)

    grid = get_grid()
    glat, glon = grid.lat_lon
    near = np.isfinite(out) & (np.abs(glat + 65.0) < 1.5) & (np.abs(np.abs(glon) - 180.0) < 5.0)
    assert near.sum() > 0
    assert np.abs(out[near] - np.cos(np.radians(glon[near]))).max() < 0.05


def test_regridder_drops_neighbours_beyond_the_distance_cap():
    """A lone source point must not colour the whole hemisphere."""
    rg = oras5._Regridder(np.array([-65.0]), np.array([0.0]))
    out = rg.apply(np.array([1.0]))
    covered = np.isfinite(out)
    assert covered.any()
    # Only cells within the cap of that single point may be filled.
    assert covered.sum() < 40


# --------------------------------------------------- end-to-end reduction ---
def test_reduce_member_recovers_the_known_velocity(tmp_path):
    path = _orca_like(tmp_path, month=3, u_value=0.25)
    month, field, rg = oras5._reduce_member(path, "vozocrte", None)

    assert month == 3
    assert field.shape == (len(oras5.DRAFT_LEVELS),) + get_grid().shape
    assert rg is not None

    wet = np.isfinite(field[0])
    assert wet.sum() > 500

    # Top 200 m is uniformly u_value, so the 30 m and 120 m keel means are
    # exactly u_value wherever there is water.
    for i, draft in enumerate(oras5.DRAFT_LEVELS):
        if draft > 200.0:
            continue
        vals = field[i][np.isfinite(field[i])]
        assert np.allclose(vals, 0.25, atol=1e-3), f"draft {draft} m"

    # Over open water the 400 m mean must be diluted by the motionless layer
    # below 200 m: roughly (200 m x 0.25) / 400 m.
    deep = field[-1][np.isfinite(field[-1])]
    assert np.median(deep) == pytest.approx(0.131, abs=0.01)

    # Shelf columns are the exception. Where there is no water below 100 m the
    # keel can only average the water that exists, so they stay at 0.25 and
    # must not be dragged down by depths the berg would never reach.
    assert deep.max() == pytest.approx(0.25, abs=1e-3)


def test_reduce_member_reuses_the_regridder(tmp_path):
    """The tree is built once; a second month must not rebuild it."""
    a = _orca_like(tmp_path, month=1)
    b = _orca_like(tmp_path, month=2)
    _, _, rg1 = oras5._reduce_member(a, "vozocrte", None)
    _, _, rg2 = oras5._reduce_member(b, "vozocrte", rg1)
    assert rg2 is rg1


def test_month_is_read_from_the_time_axis(tmp_path):
    path = _orca_like(tmp_path, month=11)
    month, _, _ = oras5._reduce_member(path, "vozocrte", None)
    assert month == 11


# ------------------------------------------------------ lookup + fallback ---
def _fake_cache(tmp_path, u_val=0.3, v_val=-0.1):
    grid = get_grid()
    ny, nx = grid.shape
    nd = len(oras5.DRAFT_LEVELS)
    u = np.full((12, nd, ny, nx), u_val, dtype=np.float32)
    v = np.full((12, nd, ny, nx), v_val, dtype=np.float32)
    # Deepest band is faster, so draft interpolation is observable.
    u[:, -1] = u_val * 2.0
    path = tmp_path / oras5.CACHE_NAME
    np.savez_compressed(path, u=u, v=v,
                        drafts=np.asarray(oras5.DRAFT_LEVELS, dtype=np.float32),
                        years=np.asarray([2022], dtype=np.int32))
    return path


def test_lookup_interpolates_between_draft_bands(tmp_path):
    field = oras5.OceanCurrents(_fake_cache(tmp_path))
    lat, lon = -65.0, 0.0

    shallow, _ = field.at(lat, lon, when=date(2022, 3, 1), draft_m=30.0)
    deep, _ = field.at(lat, lon, when=date(2022, 3, 1), draft_m=400.0)
    mid, _ = field.at(lat, lon, when=date(2022, 3, 1), draft_m=325.0)

    assert shallow[0] == pytest.approx(0.3, rel=1e-5)
    assert deep[0] == pytest.approx(0.6, rel=1e-5)
    # 325 m is halfway between the 250 m and 400 m reference drafts.
    assert mid[0] == pytest.approx(0.45, rel=1e-5)


def test_lookup_clamps_outside_the_draft_range(tmp_path):
    field = oras5.OceanCurrents(_fake_cache(tmp_path))
    below, _ = field.at(-65.0, 0.0, when=date(2022, 1, 1), draft_m=1.0)
    above, _ = field.at(-65.0, 0.0, when=date(2022, 1, 1), draft_m=9999.0)
    assert below[0] == pytest.approx(0.3, rel=1e-5)
    assert above[0] == pytest.approx(0.6, rel=1e-5)


def test_lookup_falls_back_where_oras5_has_no_water(tmp_path):
    """A NaN cell must return the analytic current, never NaN."""
    from polaris.ml.drift.physics import climatological_current

    path = _fake_cache(tmp_path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    data["u"][:, :, :, :] = np.nan
    data["v"][:, :, :, :] = np.nan
    np.savez_compressed(path, **data)

    field = oras5.OceanCurrents(path)
    u, v = field.at(-60.0, 10.0, when=date(2022, 6, 1), draft_m=120.0)
    eu, ev = climatological_current(np.array([-60.0]), np.array([10.0]))

    assert np.isfinite(u).all() and np.isfinite(v).all()
    assert u[0] == pytest.approx(float(eu[0]), rel=1e-6)
    assert v[0] == pytest.approx(float(ev[0]), rel=1e-6)


def test_missing_cache_raises_not_crashes(tmp_path):
    with pytest.raises(oras5.ORAS5Unavailable):
        oras5.OceanCurrents(tmp_path / "definitely_absent.npz")


# ---------------------------------------------------------- integration ---
def test_ocean_current_uses_the_analytic_fallback_when_no_cache(monkeypatch):
    """`ocean_current` must stay finite and match the fallback with no cache."""
    from polaris.ml.drift import physics

    monkeypatch.setattr(oras5, "get_currents", lambda: None)

    u, v = physics.ocean_current(-55.0, 0.0, when=date(2022, 1, 1), draft_m=200.0)
    eu, ev = physics.climatological_current(-55.0, 0.0)
    assert float(np.ravel(u)[0]) == pytest.approx(float(np.ravel(eu)[0]))
    assert float(np.ravel(v)[0]) == pytest.approx(float(np.ravel(ev)[0]))
    assert physics.current_source() == "analytic-climatology"


def test_current_source_reports_oras5_when_present(tmp_path, monkeypatch):
    from polaris.ml.drift import physics

    field = oras5.OceanCurrents(_fake_cache(tmp_path))
    monkeypatch.setattr(oras5, "get_currents", lambda: field)
    assert physics.current_source() == "oras5-reanalysis"

    u, _ = physics.ocean_current(-65.0, 0.0, when=date(2022, 5, 1), draft_m=30.0)
    assert float(np.ravel(u)[0]) == pytest.approx(0.3, rel=1e-5)


def test_regridder_is_agnostic_to_the_longitude_convention():
    """ORAS5 may ship nav_lon as 0..360 rather than -180..180.

    The CDS catalogue advertises the collection extent as [0, -89, 360, 89],
    so this is not hypothetical. Building the tree on unit-sphere coordinates
    makes the convention irrelevant, because sin and cos do not care. A
    regridder that compared raw longitudes would silently mismatch every
    eastern-hemisphere cell.
    """
    lat = np.linspace(-80.0, -40.0, 50)
    lon_signed = np.linspace(-180.0, 179.0, 100)
    lon_0360 = lon_signed % 360.0

    lo_s, la_s = np.meshgrid(lon_signed, lat)
    lo_p, la_p = np.meshgrid(lon_0360, lat)

    truth = np.cos(np.radians(lo_s)).ravel()

    a = oras5._Regridder(la_s.ravel(), lo_s.ravel()).apply(truth)
    b = oras5._Regridder(la_p.ravel(), lo_p.ravel()).apply(truth)

    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 1000
    assert np.abs(a[both] - b[both]).max() < 1e-5


def test_reduce_member_handles_0_360_longitudes(tmp_path):
    """End to end on a 0..360 grid: the field must land in the right place."""
    path = _orca_like(tmp_path, month=6, u_value=0.2)
    with xr.open_dataset(path) as ds:
        shifted = ds.load()
    shifted["nav_lon"] = (("y", "x"), (shifted["nav_lon"].values % 360.0).astype("float32"))
    out = tmp_path / "vozocrte_ORAS5_1m_202206_grid_U_02_0360.nc"
    shifted.to_netcdf(out)

    month, field, _ = oras5._reduce_member(out, "vozocrte", None)
    assert month == 6
    vals = field[0][np.isfinite(field[0])]
    assert vals.size > 500
    assert np.allclose(vals, 0.2, atol=1e-3)
