# POLARIS

https://github.com/user-attachments/assets/104037cb-1dc6-40d1-b461-dc32756a6a83

[Polaris walkthrough](polaris-walkthrough.mp4)

**Antarctic sea-ice, iceberg and navigation decision support.**
Smart India Hackathon 2026, Problem Statement 59 (MoES / NCPOR). Working prototype.

POLARIS forecasts Antarctic sea-ice concentration for seven days, predicts
iceberg drift with calibrated uncertainty, plans ice-aware routes for a specific
vessel, and monitors a voyage as it sails: when a berg's forecast drift crosses
the route ahead, it proposes a diversion and waits for the navigator's decision.
It runs on real satellite and reanalysis data (NSIDC, ERA5, ORAS5, BYU/NIC
iceberg tracks) and says plainly which parts are real and which are stand-ins.

## Live demo

**[huggingface.co/spaces/srijan734/polaris](https://huggingface.co/spaces/srijan734/polaris)**
(direct link: [srijan734-polaris.static.hf.space](https://srijan734-polaris.static.hf.space/index.html))

The full system (FastAPI engine, PyTorch models and a ~1.1 GB data store) is too
large for free hosting, so the hosted version is a demo:

| Page | What it shows |
|---|---|
| Landing page | The problem, the results and the charts, from real model outputs |
| Shokalskiy case study | The 2013 *Akademik Shokalskiy* besetment, replayed on real NSIDC sea ice |
| Console | A guided run of one real passage, Rothera to Port Louis (PC5, 13 Dec 2023), played back from a recorded run of the real engine: route planning, an iceberg diversion, radar to arrival, route comparison and assessment |

To plan any other passage, run the full system locally (below).

Originally developed in [piyushraj44/polarisv2](https://github.com/piyushraj44/polarisv2).

## What is in this package

| Part | Where | Runs on |
|---|---|---|
| Landing page (the product story, results, charts) | `frontend/index.html` | Vercel or any static host. Reads the bundled snapshot `frontend/data/presentation.json` |
| Operations console (planning, voyage monitor, SIH Guide Tour Mode) | `frontend/console.html` | Static host for the page; needs the POLARIS API for planning |
| POLARIS API (FastAPI: forecasting, routing, voyage engine) | `polaris/` | Python 3.11+, locally or in Docker |
| Trained models | `data/artifacts/` | Loaded by the API |
| Dataset download and build scripts | `scripts/` | See [`data/README.md`](data/README.md) |
| Report and technical case study | `docs/report/`, `docs/casestudy/` | PDF |

The datasets are not bundled. The API needs a processed data store (about
1.1 GB) that the scripts in `scripts/` download and build from the public
sources. Without it, the landing page still works in full and the console opens in
a clearly labelled "Route engine offline" mode.

## Run it locally (full system)

Python 3.11 or newer.

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

Build the data store (credentials for NASA Earthdata and Copernicus CDS go in
`.env`; see [`data/README.md`](data/README.md)):

```bash
python -m scripts.download_data
python -m scripts.fetch_oras5
python -m scripts.fetch_oras5_seaice
python -m scripts.build_dataset
python -m scripts.seed_db
```

Serve:

```bash
python -m scripts.serve
```

| URL | What it is |
|---|---|
| http://127.0.0.1:8000/ | Landing page |
| http://127.0.0.1:8000/console.html | Operations console |
| http://127.0.0.1:8000/docs | Interactive API reference |

The trained models are included, so no training is needed. To retrain from
scratch: `python -m scripts.train_all` (about 50 minutes on 4 CPU threads).
Optional: `python -m scripts.warm_demo` precomputes the demonstration days so
the guided tour plays back without pauses.

## Deploy the website on Vercel

The repository root is ready to import into Vercel as-is: `vercel.json` serves
`frontend/` as a static site with no build step (framework preset: Other).

- **Landing page:** works fully on Vercel with no backend.
- **Console:** needs the API. The API cannot run as a Vercel function, because it
  reads a 1.1 GB memory-mapped data store and loads PyTorch models. Deploy it with
  the included `Dockerfile` on any container host (for example Render, Fly.io or
  a VM). Mount the built `data/` directory, then point Vercel at the API by adding
  this block to `vercel.json`:

```json
"rewrites": [
  { "source": "/api/v1/:path*", "destination": "https://YOUR-API-HOST/api/v1/:path*" },
  { "source": "/docs", "destination": "https://YOUR-API-HOST/docs" },
  { "source": "/openapi.json", "destination": "https://YOUR-API-HOST/openapi.json" }
]
```

The console calls `/api/v1` on its own origin, so with the rewrite in place it
works on the Vercel URL unchanged. Without it, the console shows "Route engine
offline" and the cached observed ice from the snapshot, and says so.

Docker, for the API:

```bash
docker compose up --build
```

## Environment variables

Names only; copy `.env.example` to `.env` and fill in values.

| Needed for | Variables |
|---|---|
| Data download | `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`, `CDS_API_URL`, `CDS_API_KEY` |
| API security | `SECRET_KEY`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `BOOTSTRAP_ADMIN_EMAIL`, `BOOTSTRAP_ADMIN_PASSWORD` |
| API runtime | `ENVIRONMENT`, `LOG_LEVEL`, `CORS_ORIGINS`, `DATABASE_URL` (optional), `DATA_DIR` (optional) |
| Optional LLM wording of advisories (off by default) | `ENABLE_LLM_BRIEFING`, `GROQ_API_KEY`, `GROQ_MODEL` |
| Pipeline options | `ALLOW_NETWORK_DOWNLOADS`, `ALLOW_SYNTHETIC_FALLBACK`, training window and hyperparameter variables listed in `.env.example` |

The website on Vercel needs no environment variables.

## The console in two minutes

Open the console and press **SIH Guide Tour Mode**. In five automatic steps it:

1. Plans Rothera to Port Louis for a PC5 resupply vessel leaving 13 December 2023.
2. Sails, and at T+24 h the voyage monitor finds iceberg D30B crossing inside its
   safety zone on that day's re-issued forecast. It takes the proposed diversion
   (+56 km, +1.2 t fuel, +3.8 t CO₂).
3. Plays the passage on radar to arrival.
4. Compares the Safest, Balanced and Fastest routes on ETA, fuel saved and CO₂ saved.
5. Shows the selected route's assessment: Polar Code RIO, the way back to open
   sea, the chance of ice above the hull's limit, and the berg stress test.

## Results (held-out data, July to December 2023)

| Measure | Result |
|---|---|
| Sea-ice forecast, 171 test windows | RMSE 0.063 against persistence 0.065 (better); MAE 0.027 against 0.022 (persistence wins) |
| Fuel study, 180 station legs | median 9.6% fuel saved in moderate pack against a route planned on the seasonal average |
| Decision backtest, 71 passages sailed | ice above the hull's limit: 14 of 14 alerted, median 37 h ahead, 4 false alarms |
| | bergs within the standoff: 3 of 3 alerted, median 93 h ahead, 42 precautionary alerts |
| | way back to open sea lost: 3 of 3 alerted, median 98 h ahead, 0 false alarms |
| Calibrated chance of ice above the limit | Brier skill 26% to 39% over a yes/no reading of the forecast; stated chances within 6 points |

Along planned routes the chance of ice above the limit ran low: 2,098 km
expected, 3,784 km observed. Full method and every figure's source are in
[`docs/report/POLARIS_Report.pdf`](docs/report/POLARIS_Report.pdf) and
[`docs/ML_MODELS.md`](docs/ML_MODELS.md).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/
```

604 tests. Those that need the processed data store skip with a message until
it is built; everything else runs from this package alone.

## Project structure

```
POLARIS/
├── frontend/       # Website: landing page, console, assets, data snapshot
├── polaris/        # API and engine: forecasting, drift, routing, voyage monitor
├── data/           # Trained model artifacts and dataset instructions
├── scripts/        # Dataset download/build, server, studies and exports
├── tests/          # Automated tests
├── exports/        # Study results behind the published figures
├── docs/           # Report, technical case study, model cards, diagrams
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── vercel.json
└── README.md
```

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).

Not an NCPOR or MoES publication and not an operational endorsement. Demo
vessels are modelled class profiles. Data credits: NSIDC (NASA Earthdata),
Copernicus Climate Change Service (ERA5, ORAS5), BYU Center for Remote Sensing
and the US National Ice Center (iceberg database), and the MEOP consortium.
