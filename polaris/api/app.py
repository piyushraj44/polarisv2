"""FastAPI application factory.

Run:
    uvicorn polaris.api.app:app --reload
    python -m scripts.serve

Interactive docs at /docs, the OpenAPI schema at /openapi.json. A frontend
developer should be able to work entirely from /docs; every endpoint carries
a description, and the response models in `schemas.py` are the contract.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from polaris.api.routers import (
    advisories, auth, health, icebergs, places, routes, seaice, seals, ships,
    voyages,
)
from polaris.config import REPO_ROOT, settings
from polaris.db.base import init_db
from polaris.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

DESCRIPTION = """
**AI-enabled Antarctic sea-ice and navigation decision support.**

Three models behind the API:

* **Sea-ice forecast** - a ConvLSTM encoder-decoder trained on real NSIDC-0051
  daily concentration and ERA5 surface forcing, with a 3-seed ensemble for
  uncertainty. Always reported against persistence and climatology baselines.
* **Iceberg drift** - a hybrid: a steady-state air/water drag force balance
  plus a gradient-boosted residual, fitted on real BYU/NIC iceberg tracks.
* **MEOP bias correction** - sparse seal-borne CTD observations interpolated
  into an ocean-temperature correction field.

Routing is deterministic A* over an ice-cost grid, and advisories are
rule-generated with traceable evidence.

### Conventions

* Coordinates are WGS-84 decimal degrees, `[lon, lat]` order in arrays.
* Distances km, durations hours, fuel tonnes, speeds knots, concentration a
  fraction in `[0, 1]`. CO2 is tonnes, fuel times 3.206 (the IMO factor for
  gas oil).
* **Every response carries a `meta` object.** Check `meta.synthetic`: when it
  is `true` the numbers come from generated stand-in data and must be labelled
  as such in the UI. `meta.data_source` distinguishes `observed`, `model`,
  `baseline` and `synthetic`.

### Honest limitations

Fuel and risk figures are parametric estimates, not certified naval
architecture. The forecast is a days-scale prototype and is not comparable to
ANTSIC-UNet's published multi-month skill. Bathymetric grounding checks are
not implemented. This is decision support for a human navigator, never
autonomous navigation.

### Authentication

Most read endpoints are open so the map loads without a login. `POST
/auth/register` then `POST /auth/login` returns a JWT; send it as
`Authorization: Bearer <token>`. Authenticated calls are attributed in the
prediction audit log.
"""

TAGS_METADATA = [
    {"name": "system", "description": "Health, grid definition, model registry."},
    {"name": "auth", "description": "Registration, login, current user."},
    {"name": "sea-ice", "description": "Observed and forecast concentration fields."},
    {"name": "icebergs", "description": "Registry and hybrid drift forecasts."},
    {"name": "ships", "description": "Vessel registry and the ice-performance model."},
    {"name": "routes", "description": "Route optimisation, scoring, and rerouting."},
    {"name": "advisories", "description": "Rule-based advisories and the LLM briefing."},
    {"name": "seals", "description": "MEOP seal-CTD profiles and ocean bias correction."},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level)
    log.info("Starting %s v%s (%s)", settings.app_name, settings.app_version,
             settings.environment)

    problems = settings.validate_runtime()
    for problem in problems:
        log.warning("Configuration: %s", problem)
    if settings.environment == "prod" and problems:
        raise RuntimeError("Refusing to start in prod with configuration problems: "
                           + "; ".join(problems))

    init_db()
    log.info("Database ready at %s", settings.database_url)

    # Warm the store so the first real request is not the one that pays for it.
    try:
        from polaris.services.inference import get_inference_service

        status_info = get_inference_service().status()
        log.info("Store: %s | sea-ice model: %s | drift model: %s",
                 status_info["store"].get("days", "not built"),
                 status_info["seaice_model"]["version"] or "none",
                 status_info["drift_model"]["version"] or "none")
    except Exception as exc:
        log.warning("Startup warm-up failed (the API will still serve): %s", exc)

    # Precompute the two genuinely expensive things on a background thread.
    #
    # A route request is cheap once the forecast and the iceberg hazard field
    # for its day are in the service cache, and expensive when it is the
    # request that builds them. Doing that work here means the first click in
    # the console does not pay for it. It runs off the event loop and every
    # failure is swallowed: a warm cache is an optimisation, never a
    # precondition for serving.
    if settings.warm_forecast_on_start:
        import threading

        def _warm() -> None:
            try:
                from datetime import timedelta as _td

                from polaris.routing.conflicts import load_forecast_memo
                from polaris.services import day_cache
                from polaris.services.inference import get_inference_service
                from polaris.voyage.forecast import issued_forecast

                svc = get_inference_service()
                days = day_cache.parse_days(settings.warm_forecast_dates, svc.store)
                if settings.warm_forecast_latest and svc.store.dates[-1] not in days:
                    days.append(svc.store.dates[-1])
                # Pin the demonstration days (and the day after each, which
                # the router plans on) so nothing a voyage does evicts them,
                # and make concurrent requests for a cold day share one
                # computation.
                day_cache.install(svc, day_cache.demo_days(days))
                # Berg forecasts precomputed by scripts.warm_demo, if present.
                loaded = load_forecast_memo(svc)
                if loaded:
                    log.info("Loaded %d precomputed berg forecasts.", loaded)

                # First what a click on Plan needs, for every demo day: the
                # forecast, the positions the router plans against (lead 1,
                # so the next day), the probability field for that same day,
                # and the departure-day catalogue the conflict check and the
                # voyage engine screen.
                for when in days:
                    t0 = time.perf_counter()
                    result = svc.forecast(init_date=when)
                    router_day = result.lead_date(1)
                    svc.iceberg_positions_on(when, horizon_days=10)
                    svc.iceberg_positions_on(router_day)
                    if settings.warm_hazard_field:
                        try:
                            svc.iceberg_hazard_field(router_day)
                        except Exception as exc:
                            log.warning("Hazard warm-up skipped for %s: %s",
                                        router_day, exc)
                    log.info("Warmed forecast, iceberg positions and hazard "
                             "field for a %s departure in %.1fs",
                             when, time.perf_counter() - t0)

                # Then what playing a voyage back needs: the forecast re-issued
                # on each voyage day. Without this the ship waits at every day
                # boundary while the next forecast is computed.
                last = svc.store.dates[-1]
                for when in days:
                    t0 = time.perf_counter()
                    issued_forecast(svc, when)
                    for k in range(1, settings.warm_voyage_days + 1):
                        day = when + _td(days=k)
                        if day > last:
                            break
                        issued_forecast(svc, when, issue_date=day)
                    log.info("Warmed voyage re-issues for a %s departure in %.1fs",
                             when, time.perf_counter() - t0)
            except Exception as exc:
                log.warning("Background warm-up skipped: %s", exc)

        threading.Thread(target=_warm, name="polaris-warm", daemon=True).start()

    yield
    log.info("Shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="POLARIS API",
        description=DESCRIPTION,
        version=settings.app_version,
        openapi_tags=TAGS_METADATA,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        contact={"name": "POLARIS", "url": "https://github.com/"},
        license_info={"name": "MIT"},
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Process-Time-Ms"],
    )

    @app.middleware("http")
    async def add_timing(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.1f}"
        if elapsed > 3000:
            log.warning("Slow request %s %s took %.0f ms",
                        request.method, request.url.path, elapsed)
        return response

    # ------------------------------------------------------ error handling
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        """Normalise every HTTP error into the documented envelope."""
        detail = exc.detail
        if isinstance(detail, dict) and "error" in detail:
            payload = detail
        else:
            payload = {"error": _code_for(exc.status_code), "message": str(detail)}
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "VALIDATION_ERROR",
                "message": "The request body or query parameters are invalid.",
                "detail": {"errors": _clean_errors(exc.errors())},
            },
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        """Never leak a stack trace to the client; always log it server-side."""
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "INTERNAL_ERROR",
                     "message": "An unexpected error occurred. Check the server logs.",
                     "detail": {"type": type(exc).__name__}},
        )

    # ------------------------------------------------------------- routers
    prefix = settings.api_v1_prefix
    for module in (health, auth, seaice, icebergs, ships, routes,
                   advisories, seals, places, voyages):
        app.include_router(module.router, prefix=prefix)

    @app.get("/api", include_in_schema=False)
    def api_root() -> dict:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "openapi": "/openapi.json",
            "health": f"{prefix}/health",
        }

    # ------------------------------------------------- presentation frontend
    # Mounted LAST and at the root, so every API route, /docs and
    # /openapi.json are matched first and only unclaimed paths fall through to
    # static files. If the frontend has not been built the API still serves
    # normally and "/" returns the JSON index.
    frontend = REPO_ROOT / "frontend"
    if (frontend / "index.html").exists():
        class _RevalidatingStatics(StaticFiles):
            """Serve the frontend with must-revalidate on scripts and styles.

            The pages cache-bust their entry points with a ?v= query, but an
            ES module's own `import './charts.js'` carries no version, so a
            browser will happily keep serving a months-old copy of an imported
            module alongside a freshly versioned entry point. The result is a
            page that is half updated, which is worse than one that is not
            updated at all: it looks current and behaves otherwise.

            StaticFiles still sends ETag and Last-Modified, so revalidation is
            a 304 in the normal case and costs a round trip, not a download.
            """

            def file_response(self, *args, **kwargs):
                response = super().file_response(*args, **kwargs)
                path = str(args[0]) if args else ""
                if path.endswith((".js", ".css", ".html")):
                    response.headers["Cache-Control"] = "no-cache, must-revalidate"
                return response

        app.mount("/", _RevalidatingStatics(directory=str(frontend), html=True),
                  name="frontend")
        log.info("Serving the presentation frontend from %s", frontend)
    else:
        @app.get("/", include_in_schema=False)
        def root() -> dict:
            return api_root()

        log.info("No frontend/index.html; serving the API only.")

    return app


def _code_for(status_code: int) -> str:
    return {
        400: "BAD_REQUEST", 401: "NOT_AUTHENTICATED", 403: "FORBIDDEN",
        404: "NOT_FOUND", 409: "CONFLICT", 422: "VALIDATION_ERROR",
        429: "RATE_LIMITED", 503: "SERVICE_UNAVAILABLE",
    }.get(status_code, "ERROR")


def _clean_errors(errors: list[dict]) -> list[dict]:
    """Strip non-serialisable context from pydantic validation errors."""
    out = []
    for err in errors:
        out.append({
            "field": ".".join(str(p) for p in err.get("loc", [])),
            "message": err.get("msg", ""),
            "type": err.get("type", ""),
        })
    return out


app = create_app()
