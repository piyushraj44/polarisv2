# Data

This folder ships the **trained models** (`artifacts/`). The datasets are not
bundled: they are public, large, and rebuilt exactly by the scripts below.

## What the running system reads

| File or folder | Used by | Bundled | How to get it |
|---|---|---|---|
| `artifacts/seaice_convlstm/`, `artifacts/drift_hybrid/` | API: sea-ice forecast, iceberg drift, calibrated radii, grounding gate, ice-above-limit calibration | yes | included (`LATEST` names the version served) |
| `processed/` (about 1.1 GB: `sic.npy`, `u10.npy`, `v10.npy`, `t2m.npy`, `msl.npy`, `sic_climatology.npy`, `static.npz`, `oras5_currents.npz`, `oras5_seaice.npz`, `meop_*`, `manifest.json`) | API: every forecast, route and voyage check | no | `download_data`, `fetch_oras5`, `fetch_oras5_seaice`, `build_dataset` |
| `polaris.db` (SQLite: 74 icebergs, 38,242 observed fixes, vessels, seal profiles) | API: berg catalogue, drift history, ship registry | no | `seed_db` |
| `processed_replay/` (Nov 2013 to Jan 2014) | API: the Akademik Shokalskiy replay endpoint only | no | `download_data --replay`, `build_dataset --replay` |
| `cache/` | API: precomputed berg forecasts and particle clouds, speed only | no | `python -m scripts.warm_demo` (optional) |
| `../frontend/data/presentation.json` | Website: every number and chart on the landing page | yes | regenerated with `python -m scripts.export_presentation` |

Nothing is replaced by synthetic data at run time. If the processed store is
missing, the API says so and the console opens in its labelled offline mode.

## Build it

Put credentials in `.env` (copy `.env.example`):

- **NASA Earthdata** (`EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`) for NSIDC sea ice.
- **Copernicus CDS** (`CDS_API_URL`, `CDS_API_KEY`) for ERA5 and ORAS5.

Then, from the project root:

```bash
python -m scripts.download_data        # NSIDC-0051, ERA5, BYU/NIC icebergs (15 to 40 min)
python -m scripts.fetch_oras5          # ORAS5 ocean currents
python -m scripts.fetch_oras5_seaice   # ORAS5 sea-ice drift and thickness
python -m scripts.build_dataset        # packed memory-mapped store (about 1 min)
python -m scripts.seed_db              # iceberg, vessel and profile database (about 1 min)
python -m scripts.warm_demo            # optional: precompute the demonstration days
```

For the historical replay: `python -m scripts.download_data --replay` then
`python -m scripts.build_dataset --replay`.

For a near-real-time store (NSIDC-0081 and ERA5T): `python -m scripts.ingest_nrt`,
then serve with `PROCESSED_SUBDIR=processed_live python -m scripts.serve`.

## Sources

| Dataset | Kind | Used for | Access |
|---|---|---|---|
| NSIDC-0051 v2 | Passive microwave sea-ice concentration, 25 km, daily | Forecast target and routing ice | NASA Earthdata |
| ERA5 | Reanalysis: 10 m wind, 2 m temperature, sea-level pressure | Forecast inputs, drift forcing | Copernicus CDS |
| ORAS5 | Ocean reanalysis: currents, sea-ice drift | Iceberg drift, pack convergence | Copernicus CDS |
| BYU/NIC Antarctic Iceberg Tracking Database v8.0 | Satellite-derived iceberg tracks | Berg catalogue and drift training | Public download |
| MEOP-CTD | Seal-borne ocean profiles | Minor ocean-temperature correction | meop.net (11.8 GB archive; a labelled stand-in is used by default) |
| Natural Earth 1:110m | Coastlines | Maps only | Bundled in `frontend/data/` |

The 11.8 GB MEOP research archive and all training-only intermediates are not
needed to run the system and are not included.
