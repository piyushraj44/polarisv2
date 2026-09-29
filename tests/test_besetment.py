"""Probabilistic besetment-condition model.

Three things need guarding here. The convergence operator has to be right in
the projection frame, not just at the prime meridian. The criterion has to be
vessel-specific, because the same ice traps a light hull and is navigable for
an icebreaker. And the Beta posterior has to stay honest at n = 3, never
returning 0 or 1 from three agreeing members of an ensemble that is measurably
nine times under-dispersed.
"""

from __future__ import annotations

import numpy as np
import pytest

from polaris.grid import get_grid
from polaris.ml.besetment import (
    BESET_CONCENTRATION, CONVERGENCE_THRESHOLD_PER_DAY, ESCAPE_SIC,
    PRIOR_STRENGTH, besetment_posterior, beta_prior_from_rate,
    evaluate_criterion, ice_convergence_per_day, spread_inflation_for_lead,
)

GRID = get_grid()


def _field(value: float) -> np.ndarray:
    return np.full(GRID.shape, value, dtype=np.float32)


# --------------------------------------------------------- convergence ---
def test_uniform_flow_has_no_convergence():
    """A spatially constant geographic flow must not manufacture divergence."""
    lat, _ = GRID.lat_lon
    conv = ice_convergence_per_day(np.full_like(lat, 0.1), np.zeros_like(lat))
    finite = conv[np.isfinite(conv)]
    assert finite.size > 1000
    assert np.median(np.abs(finite)) < 1e-4


def test_poleward_flow_converges_and_equatorward_diverges():
    """Sign convention: positive output means ice piling up."""
    lat, _ = GRID.lat_lon
    poleward = ice_convergence_per_day(np.zeros_like(lat), np.full_like(lat, -0.1))
    equatorward = ice_convergence_per_day(np.zeros_like(lat), np.full_like(lat, 0.1))

    assert np.nanmean(poleward) > 0.0
    assert np.nanmean(equatorward) < 0.0
    assert np.nanmean(poleward) == pytest.approx(-np.nanmean(equatorward), rel=1e-6)


def test_convergence_uses_the_projection_frame_not_raw_east_north():
    """The rotation must hold away from the prime meridian.

    Grid axes only align with east/north along one meridian on a polar
    stereographic grid. Differencing geographic components directly would
    give a longitude-dependent error, so a rotationally symmetric forcing
    must produce a rotationally symmetric answer.
    """
    lat, lon = GRID.lat_lon
    # Purely meridional (poleward) flow is symmetric in longitude, so its
    # convergence must not depend on longitude at fixed latitude.
    conv = ice_convergence_per_day(np.zeros_like(lat), np.full_like(lat, -0.1))

    band = np.isfinite(conv) & (np.abs(lat + 65.0) < 0.5)
    assert band.sum() > 50
    vals = conv[band]
    # Spread across the band must be tiny compared with the mean value.
    assert np.std(vals) < 0.05 * abs(np.mean(vals))


def test_convergence_magnitudes_are_physically_plausible():
    lat, lon = GRID.lat_lon
    # A 0.1 m/s shear over ~1000 km is ~1e-7 /s, i.e. ~0.01 /day.
    u = 0.1 * np.sin(np.radians(lat) * 20.0)
    conv = ice_convergence_per_day(u, np.zeros_like(lat))
    finite = np.abs(conv[np.isfinite(conv)])
    assert finite.max() < 5.0, "implausibly large strain rate"


# ----------------------------------------------------------- criterion ---
def test_enclosed_heavy_pack_trips_the_criterion():
    parts = evaluate_criterion(_field(0.92), -66.5, 143.0)
    assert parts.confined and parts.no_exit and parts.tripped


def test_open_water_does_not_trip():
    parts = evaluate_criterion(_field(0.05), -66.5, 143.0)
    assert not parts.confined and not parts.no_exit and not parts.tripped


def test_concentrated_but_with_an_exit_does_not_trip():
    """Confinement alone is not besetment: there has to be no way out."""
    sic = _field(0.95)
    r, c = (int(v) for v in GRID.lonlat_to_rowcol(143.0, -66.5))
    sic[r - 2:r + 3, c - 2:c + 3] = 0.10        # a lead right through it
    parts = evaluate_criterion(sic, -66.5, 143.0)
    assert parts.open_fraction > 0.5
    assert not parts.tripped


def test_escape_threshold_is_vessel_specific():
    """The same ice field traps one hull and not another."""
    sic = _field(0.75)
    light = evaluate_criterion(sic, -66.5, 143.0, escape_sic=0.55)
    breaker = evaluate_criterion(sic, -66.5, 143.0, escape_sic=0.85)

    assert light.tripped, "0.75 cover should trap a light-ice hull"
    assert not breaker.tripped, "an icebreaker rated to 0.85 should get out"
    assert light.escape_sic == 0.55 and breaker.escape_sic == 0.85


def test_criterion_reports_unknown_convergence_as_none_not_zero():
    """Absent convergence must not be reported as a measured zero."""
    parts = evaluate_criterion(_field(0.92), -66.5, 143.0, convergence=None)
    assert parts.convergence_per_day is None
    assert parts.closing is False

    nan_field = np.full(GRID.shape, np.nan, dtype=np.float32)
    parts2 = evaluate_criterion(_field(0.92), -66.5, 143.0, convergence=nan_field)
    assert parts2.convergence_per_day is None


def test_closing_flag_follows_the_convergence_threshold():
    strong = np.full(GRID.shape, CONVERGENCE_THRESHOLD_PER_DAY * 2.0, dtype=np.float32)
    weak = np.full(GRID.shape, CONVERGENCE_THRESHOLD_PER_DAY * 0.1, dtype=np.float32)
    assert evaluate_criterion(_field(0.92), -66.5, 143.0, strong).closing
    assert not evaluate_criterion(_field(0.92), -66.5, 143.0, weak).closing


# ----------------------------------------------------------- posterior ---
def test_posterior_is_never_zero_or_one():
    """Three agreeing members must not produce certainty.

    This is the whole reason for the Beta prior: with n = 3 a raw vote count
    can only return 0, 1/3, 2/3 or 1, and 0 or 1 is not a defensible thing to
    say from three correlated seeds.
    """
    none_trip = besetment_posterior(np.stack([_field(0.05)] * 3), -66.5, 143.0, 0.05)
    all_trip = besetment_posterior(np.stack([_field(0.95)] * 3), -66.5, 143.0, 0.05)

    assert 0.0 < none_trip.mean < 0.10
    assert 0.40 < all_trip.mean < 1.0
    assert none_trip.n_tripped == 0 and all_trip.n_tripped == 3


def test_posterior_is_monotone_in_the_member_vote():
    means = []
    for k in range(4):
        members = np.stack([_field(0.95)] * k + [_field(0.05)] * (3 - k))
        means.append(besetment_posterior(members, -66.5, 143.0, 0.05).mean)
    assert means == sorted(means)
    assert means[-1] > means[0] * 5


def test_credible_interval_is_wide_at_three_members():
    """Honest uncertainty: a 3-member vote cannot pin the probability down."""
    post = besetment_posterior(np.stack([_field(0.95)] * 3), -66.5, 143.0, 0.05)
    lo, hi = post.interval(0.90)
    assert lo < post.mean < hi
    assert hi - lo > 0.35, "interval implausibly tight for n=3"


def test_prior_pulls_toward_the_measured_base_rate():
    """A rarer climatology must give a lower posterior for the same votes."""
    members = np.stack([_field(0.95), _field(0.05), _field(0.05)])
    rare = besetment_posterior(members, -66.5, 143.0, base_rate=0.01).mean
    common = besetment_posterior(members, -66.5, 143.0, base_rate=0.40).mean
    assert rare < common


def test_beta_prior_matches_its_requested_rate_and_strength():
    for rate in (0.01, 0.11, 0.5):
        a, b = beta_prior_from_rate(rate, strength=PRIOR_STRENGTH)
        assert a / (a + b) == pytest.approx(rate, rel=1e-6)
        assert a + b == pytest.approx(PRIOR_STRENGTH, rel=1e-6)


def test_beta_prior_is_safe_at_degenerate_rates():
    for rate in (0.0, 1.0, -0.5, 2.0):
        a, b = beta_prior_from_rate(rate)
        assert a > 0 and b > 0 and np.isfinite(a) and np.isfinite(b)


# --------------------------------------------------- spread inflation ---
def test_spread_inflation_reflects_measured_under_dispersion():
    """The 3-seed ensemble is ~9x under-dispersed; the factor must say so."""
    for lead in range(1, 8):
        k = spread_inflation_for_lead(lead)
        assert 5.0 < k < 15.0, f"lead {lead} inflation {k}"


def test_inflation_widens_the_member_disagreement():
    """Inflating deviations must be able to change the vote.

    Members that all sit just below the confinement threshold should start
    disagreeing once their spread is scaled to the measured forecast error.
    """
    base = BESET_CONCENTRATION - 0.02
    members = np.stack([_field(base - 0.01), _field(base), _field(base + 0.01)])

    tight = besetment_posterior(members, -66.5, 143.0, 0.05, spread_inflation=1.0)
    wide = besetment_posterior(members, -66.5, 143.0, 0.05, spread_inflation=9.0)

    assert tight.n_tripped == 0
    assert wide.n_tripped >= 1, "inflation should surface the near-threshold risk"
    assert wide.mean > tight.mean


def test_inflation_preserves_the_ensemble_mean():
    """Scaling deviations must not move the central estimate."""
    members = np.stack([_field(0.60), _field(0.70), _field(0.80)])
    post = besetment_posterior(members, -66.5, 143.0, 0.05, spread_inflation=5.0)
    # The reported criterion is evaluated on the unscaled mean, 0.70.
    assert post.parts.local_mean == pytest.approx(0.70, abs=1e-5)


# ------------------------------------------------------------ contract ---
def test_response_states_what_it_is_not_a_claim_about():
    """The output must never be readable as a ship-outcome probability."""
    d = besetment_posterior(np.stack([_field(0.95)] * 3), -66.5, 143.0, 0.05).as_dict()
    assert d["quantity"] == "P(besetment conditions)"
    assert "not" in d["not_a_claim_about"].lower() or "beset" in d["not_a_claim_about"]
    assert d["prior"]["source"].startswith("climatological")
    assert 0.0 <= d["probability"] <= 1.0
    assert d["credible_interval_90"][0] <= d["probability"] <= d["credible_interval_90"][1]


def test_single_member_falls_back_without_crashing():
    post = besetment_posterior(_field(0.95)[None, ...], -66.5, 143.0, 0.05)
    assert post.n_members == 1
    assert 0.0 < post.mean < 1.0


# ------------------------------------------------- wind-driven compaction ---
def test_compaction_is_suppressed_in_open_water():
    """The strength factor is what stops this being a 'windy day' detector.

    At the Shokalskiy the open-ocean control sat 8 orders of magnitude below
    the incident, entirely because of exp(-C(1-A)).
    """
    from polaris.ml.besetment import compaction_potential

    wind_u = np.full(GRID.shape, 12.0)
    wind_v = np.zeros(GRID.shape)
    packed = compaction_potential(wind_u, wind_v, _field(0.95))
    open_sea = compaction_potential(wind_u, wind_v, _field(0.02))

    assert packed.mean() > 1e4 * open_sea.mean()


def test_compaction_scales_with_the_square_of_wind_speed():
    from polaris.ml.besetment import compaction_potential

    a = compaction_potential(np.full(GRID.shape, 5.0), np.zeros(GRID.shape), _field(0.9))
    b = compaction_potential(np.full(GRID.shape, 10.0), np.zeros(GRID.shape), _field(0.9))
    assert float(b.mean() / a.mean()) == pytest.approx(4.0, rel=1e-4)


def test_compaction_rises_steeply_with_concentration():
    """Hibler hardening: the same wind compacts dense pack far harder."""
    from polaris.ml.besetment import compaction_potential

    w = np.full(GRID.shape, 10.0)
    vals = [float(compaction_potential(w, np.zeros(GRID.shape), _field(a)).mean())
            for a in (0.3, 0.5, 0.7, 0.9)]
    assert vals == sorted(vals)
    assert vals[-1] > 100 * vals[0]


def test_wind_driven_convergence_has_the_southern_hemisphere_turning_sense():
    """Ice deflects LEFT of the wind in the SH. Getting this backwards would
    put convergence on the wrong side of every low."""
    from polaris.ml.besetment import (
        ICE_WIND_FACTOR, ICE_WIND_TURNING_DEG, wind_driven_ice_convergence,
    )

    # A pure eastward wind must give an ice vector rotated counter-clockwise,
    # i.e. with a positive northward component.
    th = np.radians(ICE_WIND_TURNING_DEG)
    u_ice = ICE_WIND_FACTOR * (1.0 * np.cos(th) - 0.0 * np.sin(th))
    v_ice = ICE_WIND_FACTOR * (1.0 * np.sin(th) + 0.0 * np.cos(th))
    assert v_ice > 0 and u_ice > 0
    # And the operator must still run and stay finite on a real-shaped field.
    out = wind_driven_ice_convergence(np.full(GRID.shape, 8.0),
                                      np.full(GRID.shape, -3.0))
    assert np.isfinite(out[np.isfinite(out)]).all()


def test_compaction_reported_separately_from_the_probability():
    """The two answer different questions and must not be conflated."""
    from polaris.ml.besetment import compaction_potential

    comp = compaction_potential(np.full(GRID.shape, 12.0),
                                np.zeros(GRID.shape), _field(0.95))
    post = besetment_posterior(np.stack([_field(0.95)] * 3), -66.5, 143.0, 0.05,
                               compaction=comp, compaction_threshold=1e-3)
    d = post.as_dict()
    assert d["compaction"] is not None
    assert d["compaction"]["exceeds_climatology"] is True
    assert d["compaction"]["ratio_to_p90"] > 1.0
    # Probability and compaction are separate fields, not merged.
    assert "probability" in d and d["compaction"]["value"] != d["probability"]


def test_compaction_absent_reports_none_not_zero():
    post = besetment_posterior(np.stack([_field(0.95)] * 3), -66.5, 143.0, 0.05)
    assert post.as_dict()["compaction"] is None
