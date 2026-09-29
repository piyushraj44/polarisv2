"""Bayesian grounding-state inference.

The properties that matter: the emission must handle the atom at exactly zero
that the BYU/NIC product creates, the forward pass must be causal, regimes
must be persistent enough that one odd step does not flip the state, and
Baum-Welch must recover parameters it was not given.

The zero-inflation tests are regression tests for a real failure. A plain
Rayleigh emission drove the grounded scale to 7e-06 m/s chasing the 51% of
samples that are exactly zero, and returned 5-day regime runs for bergs that
stay aground for years.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from polaris.ml.drift.grounding import (
    FREE, GROUNDED, GroundingHMM, fit_grounding_hmm,
    speed_sequences_from_tracks,
)


def _hmm(**kw) -> GroundingHMM:
    base = dict(
        sigma_grounded_ms=0.026, sigma_free_ms=0.110,
        zero_prob=np.array([0.83, 0.24]),
        trans=np.array([[0.988, 0.012], [0.019, 0.981]]),
        prior=np.array([0.5, 0.5]), fitted=True,
    )
    base.update(kw)
    return GroundingHMM(**base)


def _simulate(hmm: GroundingHMM, n: int, seed: int = 0):
    """Draw a state path and matching speeds from the model itself."""
    rng = np.random.default_rng(seed)
    states, speeds = [], []
    s = int(rng.random() > hmm.prior[GROUNDED])
    for _ in range(n):
        states.append(s)
        if rng.random() < hmm.zero_prob[s]:
            speeds.append(0.0)
        else:
            sigma = hmm.sigma_grounded_ms if s == GROUNDED else hmm.sigma_free_ms
            speeds.append(float(sigma * np.sqrt(-2.0 * np.log(rng.random()))))
        s = int(rng.random() > hmm.trans[s, GROUNDED])
    return np.array(states), np.array(speeds)


# ------------------------------------------------------------- emission ---
def test_exact_zero_is_modelled_as_an_atom_not_a_density():
    """A Rayleigh density is 0 at v=0. The zero-inflated emission must not be.

    Without this the grounded state collapses onto sigma ~ 1e-06 chasing the
    51% of samples that are exactly zero.
    """
    hmm = _hmm()
    lp = hmm._rayleigh_logpdf(np.array([0.0]))
    assert np.all(np.isfinite(lp))
    # An exact zero must favour GROUNDED, which has the higher zero mass.
    assert lp[0, GROUNDED] > lp[0, FREE]
    assert lp[0, GROUNDED] == pytest.approx(np.log(0.83), abs=1e-6)
    assert lp[0, FREE] == pytest.approx(np.log(0.24), abs=1e-6)


def test_fast_step_favours_the_free_state():
    hmm = _hmm()
    lp = hmm._rayleigh_logpdf(np.array([0.30]))
    assert lp[0, FREE] > lp[0, GROUNDED]


def test_emission_is_finite_across_the_whole_speed_range():
    hmm = _hmm()
    lp = hmm._rayleigh_logpdf(np.array([0.0, 1e-12, 1e-6, 0.01, 0.5, 5.0]))
    assert np.all(np.isfinite(lp))


# ------------------------------------------------------------- causality ---
def test_filter_is_causal():
    """P(free) at step t must not change when later observations change.

    This is what keeps the gate usable operationally and out of the leakage
    category.
    """
    hmm = _hmm()
    a = np.array([0.0, 0.0, 0.0, 0.12, 0.15, 0.18])
    b = np.array([0.0, 0.0, 0.0, 0.12, 0.00, 0.00])   # differs only after idx 3

    fa, fb = hmm.filter_p_free(a), hmm.filter_p_free(b)
    assert np.allclose(fa[:4], fb[:4])
    assert not np.isclose(fa[-1], fb[-1])


def test_empty_history_returns_the_prior():
    hmm = _hmm(prior=np.array([0.7, 0.3]))
    assert hmm.p_free_now([]) == pytest.approx(0.3)
    assert hmm.filter_p_free([]).size == 0


def test_p_free_now_matches_the_last_filtered_value():
    hmm = _hmm()
    v = [0.0, 0.05, 0.0, 0.2, 0.1]
    assert hmm.p_free_now(v) == pytest.approx(hmm.filter_p_free(v)[-1])


# ------------------------------------------------------------- behaviour ---
def test_a_long_still_history_is_inferred_grounded():
    assert _hmm().p_free_now([0.0] * 14) < 0.05


def test_a_long_drifting_history_is_inferred_free():
    assert _hmm().p_free_now([0.12] * 14) > 0.95


def test_small_blips_are_absorbed_but_real_motion_is_believed():
    """The response to one anomalous step must be graded, not a threshold.

    Measured on the fitted model: a 0.9 km/day twitch leaves a grounded berg
    grounded, ~4 km/day barely moves the needle, ~7 km/day makes it genuinely
    uncertain, and 10 km/day frees it. A berg that covers 21 km in a day is
    not aground, so flipping there is correct rather than brittle.
    """
    hmm = _hmm()
    base = [0.0] * 20
    still = hmm.p_free_now(base)
    assert still < 0.05

    # Jitter of the order of a fix error must be absorbed.
    assert hmm.p_free_now(base + [0.010]) < 0.05
    assert hmm.p_free_now(base + [0.030]) < 0.05
    assert hmm.p_free_now(base + [0.050]) < 0.10

    # Unambiguous motion must be believed on the spot.
    assert hmm.p_free_now(base + [0.250]) > 0.95

    # And the response in between must be monotone, not a step change.
    curve = [hmm.p_free_now(base + [v])
             for v in (0.01, 0.03, 0.05, 0.08, 0.12, 0.25)]
    assert curve == sorted(curve)
    assert 0.1 < hmm.p_free_now(base + [0.08]) < 0.9, "no uncertain middle"


def test_sustained_motion_does_eventually_free_a_grounded_berg():
    """Persistence must not become stubbornness: a real breakout is detected."""
    hmm = _hmm()
    history = [0.0] * 20
    assert hmm.p_free_now(history) < 0.05
    assert hmm.p_free_now(history + [0.15] * 8) > 0.9


# --------------------------------------------------------------- fitting ---
def test_baum_welch_recovers_parameters_from_simulated_tracks():
    truth = _hmm()
    seqs = [_simulate(truth, 900, seed=s)[1] for s in range(12)]
    fitted = fit_grounding_hmm(seqs)

    assert fitted.fitted
    assert fitted.zero_prob[GROUNDED] == pytest.approx(0.83, abs=0.12)
    assert fitted.zero_prob[FREE] == pytest.approx(0.24, abs=0.12)
    assert fitted.sigma_free_ms == pytest.approx(0.110, rel=0.30)
    # Regimes must come out persistent, not flapping every few days.
    assert fitted.trans[GROUNDED, FREE] < 0.15
    assert fitted.trans[FREE, GROUNDED] < 0.15


def test_grounded_is_always_the_stiller_state():
    """State labels must not swap between EM runs."""
    for seed in (0, 1, 2):
        seqs = [_simulate(_hmm(), 400, seed=seed + 10 * k)[1] for k in range(6)]
        fitted = fit_grounding_hmm(seqs)
        assert fitted.zero_prob[GROUNDED] > fitted.zero_prob[FREE]


def test_fitting_does_not_collapse_on_mostly_zero_data():
    """The original failure mode: half the samples are exactly zero.

    A plain Rayleigh emission drove sigma_grounded to ~7e-06 m/s here.
    """
    rng = np.random.default_rng(5)
    seqs = []
    for k in range(8):
        v = np.where(rng.random(500) < 0.5, 0.0,
                     0.09 * np.sqrt(-2.0 * np.log(rng.random(500))))
        seqs.append(v)
    fitted = fit_grounding_hmm(seqs)
    assert fitted.sigma_grounded_ms > 1e-4, "grounded scale collapsed again"
    assert np.isfinite(fitted.log_likelihood)


def test_fitting_rejects_sequences_that_are_too_short():
    with pytest.raises(ValueError):
        fit_grounding_hmm([np.array([0.1, 0.2])])


# ---------------------------------------------------------- track parsing ---
def _track(berg, days, lats, lons, interp=None):
    return pd.DataFrame({
        "iceberg_id": [berg] * len(days), "date": days,
        "lat": lats, "lon": lons,
        "is_interpolated": interp if interp is not None else [False] * len(days),
    })


def test_speed_sequences_skip_non_consecutive_days():
    """A 5-day gap must not be read as one enormous daily step."""
    d0 = date(2022, 1, 1)
    days = [d0, d0 + timedelta(days=1), d0 + timedelta(days=6),
            d0 + timedelta(days=7), d0 + timedelta(days=8)]
    df = _track("A1", days, [-65.0, -65.1, -66.0, -66.1, -66.2], [0.0] * 5)
    seqs = speed_sequences_from_tracks(df)
    assert len(seqs) == 1
    assert len(seqs[0]) == 3          # 4 consecutive pairs minus the gap
    assert np.all(seqs[0] < 0.5)      # no spurious multi-day jump


def test_interpolated_fixes_are_excluded_by_default():
    """Interpolation manufactures uniform motion that is not evidence."""
    d0 = date(2022, 1, 1)
    days = [d0 + timedelta(days=i) for i in range(8)]
    lats = [-65.0 - 0.1 * i for i in range(8)]
    interp = [False, False, True, True, True, False, False, False]
    df = _track("A1", days, lats, [0.0] * 8, interp=interp)

    kept = speed_sequences_from_tracks(df, exclude_interpolated=True)
    allrows = speed_sequences_from_tracks(df, exclude_interpolated=False)
    assert sum(len(s) for s in kept) < sum(len(s) for s in allrows)


def test_speed_sequences_drop_bergs_with_too_little_history():
    d0 = date(2022, 1, 1)
    df = _track("A1", [d0, d0 + timedelta(days=1)], [-65.0, -65.1], [0.0, 0.0])
    assert speed_sequences_from_tracks(df) == []


# ------------------------------------------------------------ round trip ---
def test_save_and_load_round_trip(tmp_path):
    hmm = _hmm(n_tracks=64, n_observations=17964, log_likelihood=-123.4)
    hmm.save(tmp_path)
    back = GroundingHMM.load(tmp_path)

    assert back is not None
    assert back.sigma_grounded_ms == pytest.approx(hmm.sigma_grounded_ms)
    assert np.allclose(back.zero_prob, hmm.zero_prob)
    assert np.allclose(back.trans, hmm.trans)
    assert back.n_observations == 17964
    # Behaviour must survive the round trip, not just the fields.
    v = [0.0] * 10 + [0.2]
    assert back.p_free_now(v) == pytest.approx(hmm.p_free_now(v), abs=1e-9)


def test_load_returns_none_when_absent(tmp_path):
    assert GroundingHMM.load(tmp_path) is None


def test_reported_run_lengths_match_the_transition_matrix():
    hmm = _hmm(trans=np.array([[0.99, 0.01], [0.02, 0.98]]))
    d = hmm.as_dict()
    assert d["expected_grounded_run_days"] == pytest.approx(100.0, rel=1e-3)
    assert d["expected_free_run_days"] == pytest.approx(50.0, rel=1e-3)
