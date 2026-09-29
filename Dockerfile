# POLARIS API container.
#
# The image ships code and the presentation frontend. Data and trained models
# are mounted at runtime,
# because a three-year gridded store is about 1 GB and model artifacts should
# be versioned separately from the application. See docker-compose.yml.
#
#   docker build -t polaris:1.0 .
#   docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data:/app/data" polaris:1.0

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# netCDF4/pyproj need these; build-essential is dropped again after the install.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl libgeos-dev libproj-dev proj-bin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first: the default wheel pulls ~2.5 GB of CUDA we never use.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 \
    && pip install -r requirements.txt \
    && apt-get purge -y build-essential && apt-get autoremove -y

COPY polaris/ ./polaris/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY frontend/ ./frontend/
COPY pyproject.toml .env.example ./

# Run unprivileged.
RUN useradd --create-home --uid 10001 polaris \
    && mkdir -p /app/data /app/exports \
    && chown -R polaris:polaris /app
USER polaris

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "polaris.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
