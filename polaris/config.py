"""Central configuration for POLARIS.

Every tunable lives here and is overridable through environment variables or a
`.env` file. Nothing in the codebase reads `os.environ` directly.
"""

from __future__ import annotations

import functools
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings, loaded from the environment then `.env`."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------------------------------------------------------- app ---
    app_name: str = "POLARIS"
    app_version: str = "1.0.0"
    api_v1_prefix: str = "/api/v1"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173"

    # ----------------------------------------------------------- security ---
    # MUST be overridden in production. The API refuses to boot with the
    # default value when environment == "prod" (see `validate_runtime`).
    secret_key: str = "dev-only-insecure-change-me"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 720
    bootstrap_admin_email: str = "admin@polaris.local"
    bootstrap_admin_password: str = "polaris-admin"

    # ---------------------------------------------------------------- paths ---
    data_dir: Path = REPO_ROOT / "data"
    export_dir: Path = REPO_ROOT / "exports"

    # ------------------------------------------------------------ database ---
    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'polaris.db').as_posix()}"

    # ------------------------------------------------------ data / ingest ---
    # Chronological window used for the whole project. Small on purpose: this
    # is a demonstrator, not an operational reanalysis pipeline.
    train_start: date = date(2021, 1, 1)
    train_end: date = date(2022, 12, 31)
    val_start: date = date(2023, 1, 1)
    val_end: date = date(2023, 6, 30)
    test_start: date = date(2023, 7, 1)
    test_end: date = date(2023, 12, 31)

    # Credentials. Never hardcoded: see `.env.example`.
    earthdata_username: str | None = None
    earthdata_password: str | None = None
    cds_api_url: str = "https://cds.climate.copernicus.eu/api"
    cds_api_key: str | None = None
    groq_api_key: str | None = None

    # Feature flags
    allow_network_downloads: bool = True
    allow_synthetic_fallback: bool = True
    enable_llm_briefing: bool = False
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = 20.0

    # --------------------------------------------------------------- model ---
    history_len: int = 7          # input timesteps
    horizon_len: int = 7          # forecast lead days
    patch_size: int = 64          # training crop, model is fully convolutional
    convlstm_hidden: str = "16,32"
    batch_size: int = 8
    epochs: int = 12
    learning_rate: float = 1.5e-3
    edge_loss_weight: float = 0.25
    ensemble_seeds: str = "13,29,47"
    num_workers: int = 0          # Windows-safe default

    # ------------------------------------------------------------- routing ---
    # Precompute the forecast and iceberg hazard field for one day at
    # startup, on a background thread. Costs nothing at request time and makes
    # the first route in a demo as fast as the second. Off under pytest, where
    # it would just slow every run down.
    warm_forecast_on_start: bool = True
    # Days to precompute and keep warm. The console opens on 15 September
    # 2023, heavy winter pack where the ice classes separate; 15 December 2023
    # is the navigation-season demonstration (every port-to-station leg for
    # most hulls); 13 December 2023 is the guided tour's departure (Rothera
    # to Port Louis). All are pinned in memory for the life of the process,
    # and their voyage re-issues are warmed so playback does not pause.
    # Set WARM_FORECAST_DATES to override (comma-separated ISO dates).
    warm_forecast_dates: str = "2023-09-15,2023-12-13,2023-12-15"
    # The newest day in the archive is not a demonstration day; warming it
    # only competed with the two that are for the same small caches.
    warm_forecast_latest: bool = False
    # The posterior hazard field runs a particle filter per iceberg, so it is
    # the one call worth precomputing even though it adds to startup time.
    warm_hazard_field: bool = True
    # Voyage days after each demonstration departure whose re-issued forecast
    # is warmed at startup, so playback does not wait at day boundaries.
    warm_voyage_days: int = 24
    # Keep each berg's particle cloud under data/cache/clouds once computed,
    # so the stress test and the berg circles never run the same filter
    # twice (`polaris.routing.stress.berg_cloud`).
    cloud_cache_on_disk: bool = True

    max_astar_expansions: int = 4_000_000
    # Geometric fallback, used only when no Bayesian posterior is supplied.
    iceberg_penalty_radius_km: float = 60.0
    # With a posterior available the exclusion zone stops being a radius and
    # becomes a stated risk tolerance: block any cell the berg has at least
    # this probability of physically occupying. Unlike a radius this is
    # comparable across bergs, lead times and observation ages.
    iceberg_block_probability: float = 0.05

    # The standoff a navigator wants around a berg, ON TOP of the berg's own
    # footprint and the 90% credible radius of its forecast position. The two
    # calibrated quantities say where the ice probably is; this says how much
    # sea a bridge team wants between their hull and it, and it is the knob to
    # turn when the warnings feel too tight or too loose. It widens the
    # warning ring only: what counts as DANGER stays tied to the 50% radius,
    # which is a measured quantity and not a preference.
    iceberg_safety_buffer_km: float = 30.0

    # Which processed store to serve, under DATA_DIR. "processed" is the
    # 2021-2023 archive; "processed_live" the near-real-time store that
    # `python -m scripts.ingest_nrt` builds.
    processed_subdir: str = "processed"

    # -------------------------------------------------------------- derived ---
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        # PROCESSED_SUBDIR=processed_live serves the near-real-time store
        # (polaris.data.nrt); the default is the 2021-2023 archive.
        return self.data_dir / self.processed_subdir

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def convlstm_hidden_dims(self) -> list[int]:
        return [int(x) for x in self.convlstm_hidden.split(",") if x.strip()]

    @property
    def ensemble_seed_list(self) -> list[int]:
        return [int(x) for x in self.ensemble_seeds.split(",") if x.strip()]

    @field_validator("data_dir", "export_dir", mode="after")
    @classmethod
    def _resolve(cls, v: Path) -> Path:
        return v if v.is_absolute() else (REPO_ROOT / v).resolve()

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.raw_dir, self.processed_dir,
                  self.artifact_dir, self.export_dir):
            p.mkdir(parents=True, exist_ok=True)

    def validate_runtime(self) -> list[str]:
        """Return a list of configuration problems. Empty means healthy."""
        problems: list[str] = []
        if self.environment == "prod":
            if self.secret_key == "dev-only-insecure-change-me":
                problems.append("SECRET_KEY must be overridden outside dev.")
            if self.bootstrap_admin_password == "polaris-admin":
                problems.append("BOOTSTRAP_ADMIN_PASSWORD must be overridden outside dev.")
        if not (self.train_end < self.val_start < self.val_end < self.test_start):
            problems.append("Chronological split is misordered; leakage risk.")
        if self.enable_llm_briefing and not self.groq_api_key:
            problems.append("ENABLE_LLM_BRIEFING=true but GROQ_API_KEY is unset.")
        return problems


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


settings = get_settings()
