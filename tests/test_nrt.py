"""The near-real-time ingest path, tested without a network.

The build is run on the archive's own raw files into a temporary store: if
the path is right, a forecast from that store is exactly the forecast the
archive gives for the same day, because the inputs are the same days of the
same data. The fetch half is tested against stand-ins for the NSIDC and CDS
clients, for what it asks them for.
"""

from __future__ import annotations

import sys
import types
from datetime import date

import numpy as np
import pytest

from polaris.data import nrt


def test_the_window_waits_for_the_slower_stream():
    start, last_sic, last_era5 = nrt.window(date(2026, 9, 28), days=45)
    assert start == date(2026, 8, 14)
    assert last_sic == date(2026, 9, 27)          # NSIDC-0081, about a day behind
    assert last_era5 == date(2026, 9, 23)         # ERA5T, five days behind


def test_era5_is_asked_for_exactly_the_days_that_exist(tmp_path, monkeypatch):
    from polaris.data.sources import era5

    asked = []

    class Client:
        def retrieve(self, dataset, request, target):
            asked.append((dataset, request))
            open(target, "wb").write(b"x")

    monkeypatch.setattr(era5, "_client", lambda: Client())
    files = nrt.fetch_era5(date(2026, 8, 20), date(2026, 9, 23), tmp_path)
    assert [f.name for f in files] == ["era5_sh_202608.nc", "era5_sh_202609.nc"]
    assert asked[0][1]["day"] == [f"{d:02d}" for d in range(20, 32)]
    assert asked[1][1]["day"] == [f"{d:02d}" for d in range(1, 24)]
    assert all(d == era5.DATASET for d, _ in asked)
    assert not list(tmp_path.glob("*.part"))       # written whole, then renamed


def test_the_sea_ice_comes_from_the_near_real_time_collection(tmp_path, monkeypatch):
    from polaris.config import settings
    from polaris.data.sources import nsidc

    searched = []
    fake = types.ModuleType("earthaccess")
    fake.login = lambda strategy, persist: types.SimpleNamespace(authenticated=True)
    fake.search_data = lambda short_name, temporal, bounding_box: searched.append(short_name) or []
    fake.download = lambda granules, out: []
    monkeypatch.setitem(sys.modules, "earthaccess", fake)
    monkeypatch.setattr(settings, "earthdata_username", "u")
    monkeypatch.setattr(settings, "earthdata_password", "p")
    with pytest.raises(nsidc.NSIDCUnavailable, match="NSIDC-0081"):
        nsidc.download(date(2026, 9, 1), date(2026, 9, 27), out_dir=tmp_path,
                       short_names=nrt.NRT_SHORT_NAMES)
    assert searched == ["NSIDC-0081"]


def test_a_store_built_by_the_path_forecasts_exactly_as_the_archive_does(tmp_path, store):
    import torch

    from polaris.config import settings
    from polaris.data.preprocess import MasterStore
    from polaris.ml.seaice.evaluate import load_ensemble

    main_dir = settings.processed_dir
    info = nrt.build(date(2023, 12, 10), date(2023, 12, 22),
                     settings.raw_dir / "nsidc", settings.raw_dir / "era5",
                     out_dir=tmp_path, main_dir=main_dir, from_archive=True)
    assert info["forecast_from"] == "2023-12-22"
    assert "standing in for NSIDC-0081" in info["sea_ice"]
    assert "sic_climatology.npy" in info["auxiliary_from_main_store"]
    live = MasterStore(tmp_path)
    assert np.array_equal(np.load(tmp_path / "sic_climatology.npy"),
                          np.load(main_dir / "sic_climatology.npy"))
    assert nrt.read_manifest(tmp_path)["mode"] == "near-real-time"

    models, norm, _, _ = load_ensemble()
    h = settings.history_len

    def forecast(s: MasterStore, day: date) -> np.ndarray:
        i = s.nearest_index(day)
        assert s.dates[i] == day
        window = s.patch(i - h + 1, i + 1, 0, s.valid_mask.shape[0], 0, s.valid_mask.shape[1])
        x = torch.from_numpy(norm.apply(window)).unsqueeze(0)
        with torch.no_grad():
            return np.stack([m.predict(x).squeeze(0).numpy() for m in models]).mean(axis=0)

    day = date(2023, 12, 22)
    assert np.array_equal(live.sic(live.nearest_index(day)), store.sic(store.nearest_index(day)))
    assert np.allclose(forecast(live, day), forecast(store, day), atol=1e-6)
