"""Model, loss, baseline, physics and data-split behaviour."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
import torch

from polaris.ml.drift.physics import (
    BergGeometry, climatological_current, physics_velocity,
)
from polaris.ml.seaice.baselines import (
    ICE_THRESHOLD, MetricAccumulator, climatology_forecast,
    damped_persistence_forecast, evaluate_forecast, persistence_forecast,
    skill_score,
)
from polaris.ml.seaice.model import MaskedIceLoss, SeaIceConvLSTM, build_model


# ------------------------------------------------------------------- model ---
def test_model_shape_and_range():
    model = build_model(horizon=7, hidden_dims=[8, 16])
    x = torch.randn(2, 7, 5, 32, 32)
    out = model.predict(x)
    assert out.shape == (2, 7, 32, 32)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_model_is_fully_convolutional():
    """Train on patches, infer on the full grid: the sizes must be free."""
    model = build_model(horizon=7, hidden_dims=[8, 16]).eval()
    with torch.no_grad():
        small = model.predict(torch.randn(1, 7, 5, 32, 32))
        large = model.predict(torch.randn(1, 7, 5, 64, 48))
    assert small.shape[-2:] == (32, 32)
    assert large.shape[-2:] == (64, 48)


def test_model_rejects_wrong_rank():
    model = build_model(horizon=7, hidden_dims=[8, 16])
    with pytest.raises(ValueError, match=r"\[B,T,C,H,W\]"):
        model(torch.randn(2, 5, 32, 32))


def test_absolute_mode_starts_near_the_climatological_mean():
    """A zero-bias init would start at 0.5, which is a bad prior for SIC."""
    model = build_model(horizon=7, hidden_dims=[8, 16],
                        predict_delta=False).eval()
    with torch.no_grad():
        out = model.predict(torch.zeros(1, 7, 5, 16, 16))
    assert float(out.mean()) == pytest.approx(0.165, abs=0.05)


def test_delta_mode_starts_at_persistence():
    """An untrained delta model must reproduce the last observed field.

    This is the whole point of the parameterisation: persistence is the
    model's starting point, so training can only improve on it.
    """
    mean, std = 0.165, 0.325
    model = build_model(horizon=7, hidden_dims=[8, 16], predict_delta=True,
                        sic_mean=mean, sic_std=std).eval()
    x = torch.rand(2, 7, 5, 16, 16)
    last = (x[:, -1, 0] * std + mean).clamp(0, 1).unsqueeze(1).expand(-1, 7, -1, -1)
    with torch.no_grad():
        out = model.predict(x)
    assert float((out - last).abs().max()) < 0.05


def test_delta_head_is_not_zero_initialised():
    """A zeroed final conv would starve every upstream layer of gradient."""
    model = build_model(horizon=3, hidden_dims=[8, 16], predict_delta=True,
                        sic_mean=0.165, sic_std=0.325)
    loss_fn = MaskedIceLoss()
    pred = model(torch.rand(2, 4, 5, 16, 16))
    loss, _ = loss_fn(pred, torch.rand(2, 3, 16, 16), torch.ones(2, 1, 16, 16))
    loss.backward()
    starved = [n for n, p in model.named_parameters()
               if p.requires_grad and (p.grad is None or torch.all(p.grad == 0))]
    assert not starved, f"no gradient reached: {starved}"


def test_delta_output_stays_in_range():
    model = build_model(horizon=7, hidden_dims=[8, 16], predict_delta=True,
                        sic_mean=0.165, sic_std=0.325).eval()
    with torch.no_grad():
        out = model.predict(torch.randn(1, 7, 5, 16, 16) * 5.0)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_model_is_deterministic_in_eval():
    model = build_model(horizon=7, hidden_dims=[8, 16]).eval()
    x = torch.randn(1, 7, 5, 24, 24)
    with torch.no_grad():
        assert torch.allclose(model.predict(x), model.predict(x))


def test_gradients_reach_every_parameter():
    model = build_model(horizon=3, hidden_dims=[8, 16])
    loss_fn = MaskedIceLoss()
    pred = model(torch.randn(2, 4, 5, 16, 16))
    loss, _ = loss_fn(pred, torch.rand(2, 3, 16, 16), torch.ones(2, 1, 16, 16))
    loss.backward()
    missing = [n for n, p in model.named_parameters()
               if p.requires_grad and (p.grad is None or torch.all(p.grad == 0))]
    assert not missing, f"parameters received no gradient: {missing}"


# -------------------------------------------------------------------- loss ---
def test_loss_ignores_masked_cells():
    """Land must not contribute; a wrong prediction there costs nothing."""
    loss_fn = MaskedIceLoss(edge_weight=0.0)
    target = torch.zeros(1, 2, 8, 8)
    pred = torch.zeros(1, 2, 8, 8)               # matches target exactly

    all_valid = torch.ones(1, 1, 8, 8)
    good, _ = loss_fn(pred, target, all_valid)

    wrong = pred.clone()
    wrong[:, :, 0, 0] = 1.0                       # badly wrong
    masked = torch.ones(1, 1, 8, 8)
    masked[:, :, 0, 0] = 0.0                      # but that cell is masked out
    same, _ = loss_fn(wrong, target, masked)
    assert float(same) == pytest.approx(float(good), abs=1e-9)


def test_loss_is_zero_for_a_perfect_prediction():
    loss_fn = MaskedIceLoss(edge_weight=0.25)
    target = torch.full((1, 2, 8, 8), 0.3)
    loss, parts = loss_fn(target.clone(), target, torch.ones(1, 1, 8, 8))
    assert parts["mse"] == pytest.approx(0.0, abs=1e-9)
    assert parts["edge_l1"] == pytest.approx(0.0, abs=1e-9)


def test_edge_term_penalises_marginal_ice_zone_errors():
    """Two predictions with equal MSE, but one errs on the ice edge."""
    loss_fn = MaskedIceLoss(edge_weight=1.0)
    valid = torch.ones(1, 1, 4, 4)

    edge_target = torch.full((1, 1, 4, 4), 0.20)     # inside the 0.05-0.50 band
    pack_target = torch.full((1, 1, 4, 4), 0.90)     # outside it
    delta = 0.1
    edge_loss, _ = loss_fn(edge_target + delta, edge_target, valid)
    pack_loss, _ = loss_fn(pack_target - delta, pack_target, valid)
    assert float(edge_loss) > float(pack_loss)


# --------------------------------------------------------------- baselines ---
def test_persistence_holds_the_field_constant():
    field = np.random.default_rng(0).random((10, 10)).astype(np.float32)
    out = persistence_forecast(field, 7)
    assert out.shape == (7, 10, 10)
    for lead in range(7):
        np.testing.assert_array_equal(out[lead], field)


def test_climatology_selects_the_right_day_of_year():
    clim = np.zeros((366, 4, 4), dtype=np.float32)
    for doy in range(366):
        clim[doy] = doy / 366.0
    out = climatology_forecast(clim, [10, 20, 30])
    assert out[0][0, 0] == pytest.approx(9 / 366.0)
    assert out[2][0, 0] == pytest.approx(29 / 366.0)


def test_damped_persistence_relaxes_toward_climatology():
    last = np.ones((4, 4), dtype=np.float32)
    clim_cube = np.zeros((7, 4, 4), dtype=np.float32)     # one plane per lead day
    out = damped_persistence_forecast(last, clim_cube, list(range(1, 8)),
                                      e_folding_days=3.0)
    # Monotonically decaying from persistence toward the climatological zero.
    values = [float(out[lead].mean()) for lead in range(7)]
    assert values == sorted(values, reverse=True)
    assert values[0] < 1.0 and values[-1] < values[0]


def test_damped_persistence_rejects_a_packed_climatology():
    """Regression guard.

    The climatology is stored packed as uint8 on a 1/250 scale. Passing that
    array straight in silently produced concentrations of 250 and an RMSE of
    106 for a field that can only lie in [0, 1]. The function now refuses it.
    """
    last = np.ones((4, 4), dtype=np.float32)
    packed = np.full((7, 4, 4), 250.0, dtype=np.float32)
    with pytest.raises(ValueError, match="packed"):
        damped_persistence_forecast(last, packed, list(range(1, 8)))


def test_damped_persistence_rejects_a_mismatched_horizon():
    last = np.ones((4, 4), dtype=np.float32)
    clim_cube = np.zeros((3, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="lead days"):
        damped_persistence_forecast(last, clim_cube, list(range(1, 8)))


def test_store_climatology_cube_is_decoded(store):
    """The accessor must return concentration, never raw packed counts."""
    cube = store.climatology_cube([1, 100, 200, 300])
    assert cube.shape == (4, *store.valid_mask.shape)
    assert 0.0 <= float(cube.min()) and float(cube.max()) <= 1.0


def test_perfect_forecast_scores_perfectly():
    truth = np.random.default_rng(1).random((3, 8, 8)).astype(np.float32)
    valid = np.ones((8, 8), dtype=bool)
    scores = evaluate_forecast(truth.copy(), truth, valid)
    assert scores["rmse"] == pytest.approx(0.0, abs=1e-7)
    assert scores["mae"] == pytest.approx(0.0, abs=1e-7)
    assert scores["edge_f1"] == pytest.approx(1.0)
    assert scores["iiee_km2"] == pytest.approx(0.0)


def test_iiee_counts_disagreement_area():
    """One disagreeing cell at 25 km is one 625 km2 cell of error."""
    truth = np.zeros((1, 4, 4), dtype=np.float32)
    pred = np.zeros((1, 4, 4), dtype=np.float32)
    pred[0, 0, 0] = 1.0                     # a false-positive ice cell
    scores = evaluate_forecast(pred, truth, np.ones((4, 4), dtype=bool))
    assert scores["iiee_km2"] == pytest.approx(625.0)


def test_skill_score_signs():
    assert skill_score(0.5, 1.0) == pytest.approx(0.5)     # half the error: good
    assert skill_score(1.0, 1.0) == pytest.approx(0.0)     # no better
    assert skill_score(2.0, 1.0) == pytest.approx(-1.0)    # twice as bad


def test_accumulator_matches_the_direct_computation():
    rng = np.random.default_rng(7)
    valid = rng.random((6, 6)) > 0.3
    acc = MetricAccumulator(2)
    preds, truths = [], []
    for _ in range(4):
        pred = rng.random((2, 6, 6)).astype(np.float32)
        truth = rng.random((2, 6, 6)).astype(np.float32)
        acc.update(pred, truth, valid)
        preds.append(pred)
        truths.append(truth)

    direct = evaluate_forecast(np.concatenate(preds), np.concatenate(truths), valid)
    streamed = acc.overall(4)
    assert streamed["rmse"] == pytest.approx(direct["rmse"], rel=1e-6)
    assert streamed["mae"] == pytest.approx(direct["mae"], rel=1e-6)
    assert streamed["edge_f1"] == pytest.approx(direct["edge_f1"], rel=1e-6)


# ----------------------------------------------------------------- physics ---
def test_wind_factor_is_about_one_percent_for_a_tabular_berg():
    """Antarctic tabular bergs follow the current, not the Arctic 2% wind rule."""
    berg = BergGeometry.from_size(80.0, 60.0, draft_m=350.0)
    assert 0.005 < berg.wind_factor < 0.03


def test_deeper_keel_means_less_wind_influence():
    shallow = BergGeometry(length_km=20, width_km=12, draft_m=50, freeboard_m=30)
    deep = BergGeometry(length_km=20, width_km=12, draft_m=400, freeboard_m=30)
    assert shallow.wind_factor > deep.wind_factor


def test_wind_factor_is_size_invariant_for_similar_bergs():
    """Sail and keel both scale with plan length, so alpha cancels."""
    small = BergGeometry.from_size(5.0, 3.0)
    large = BergGeometry.from_size(80.0, 50.0)
    assert small.alpha == pytest.approx(large.alpha, rel=1e-9)


def test_drift_lies_between_current_and_wind():
    berg = BergGeometry.from_size(40.0, 25.0)
    u, v = physics_velocity(15.0, 0.0, 0.1, 0.0, berg)
    assert 0.1 < float(u) < 15.0
    assert float(u) < 1.0            # nowhere near wind speed
    assert float(v) == pytest.approx(0.0, abs=1e-9)


def test_drift_equals_the_current_with_no_wind():
    berg = BergGeometry.from_size(40.0, 25.0)
    u, v = physics_velocity(0.0, 0.0, 0.2, -0.05, berg)
    # With zero wind the berg is dragged to alpha/(1+alpha) short of the current.
    assert float(u) == pytest.approx(0.2 / (1 + berg.alpha), rel=1e-6)
    assert float(v) == pytest.approx(-0.05 / (1 + berg.alpha), rel=1e-6)


def test_current_climatology_has_the_right_structure():
    """Eastward ACC in the open ocean, westward coastal current at the margin."""
    acc_u, _ = climatological_current(-55.0, 0.0)
    coastal_u, _ = climatological_current(-66.5, 0.0)
    assert float(acc_u) > 0.05        # ACC flows east
    assert float(coastal_u) < 0.0     # East Wind Drift flows west


def test_physics_velocity_is_vectorised():
    berg = BergGeometry.from_size(30.0, 20.0)
    u, v = physics_velocity(np.array([5.0, 10.0]), np.array([0.0, 1.0]),
                            0.1, 0.0, berg)
    assert u.shape == (2,)
    assert float(u[1]) > float(u[0])


# ------------------------------------------------------------------ splits ---
def test_splits_are_chronological_and_disjoint(settings):
    assert settings.train_end < settings.val_start
    assert settings.val_end < settings.test_start
    assert not settings.validate_runtime() or all(
        "Chronological" not in p for p in settings.validate_runtime())


@pytest.mark.parametrize("history,horizon", [(7, 7), (5, 3)])
def test_valid_windows_never_bridge_a_gap(store, history, horizon):
    """A window must be built from calendar-consecutive days only."""
    from polaris.ml.datasets import valid_windows

    indices = store.split_indices()["test"]
    windows = valid_windows(store, indices, history, horizon)
    span = history + horizon
    for t in windows[:50]:
        dates = [store.dates[i] for i in range(t, t + span)]
        for a, b in zip(dates[:-1], dates[1:]):
            assert (b - a) == timedelta(days=1)


def test_windows_stay_inside_their_split(store, settings):
    """No test window may consume a day from the validation period."""
    from polaris.ml.datasets import valid_windows

    indices = store.split_indices()["test"]
    windows = valid_windows(store, indices, settings.history_len, settings.horizon_len)
    span = settings.history_len + settings.horizon_len
    for t in windows:
        for i in range(t, t + span):
            assert store.dates[i] >= settings.test_start
