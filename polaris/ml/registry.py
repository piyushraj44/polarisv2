"""Model artifact registry: save, describe, and load trained models.

Artifacts live on disk under `data/artifacts/<kind>/<version>/` and are also
recorded in the `model_artifacts` table, so the API can report exactly which
model version produced a prediction and when it was trained. Filesystem is the
source of truth for the weights; the database is the index.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from polaris.config import settings
from polaris.logging_conf import get_logger

log = get_logger(__name__)

METADATA_FILE = "metadata.json"


@dataclass
class ArtifactMeta:
    kind: str
    version: str
    trained_at: str
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    train_rows: int = 0
    data_source: str = "unknown"
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "version": self.version, "trained_at": self.trained_at,
            "hyperparameters": self.hyperparameters, "metrics": self.metrics,
            "train_rows": self.train_rows, "data_source": self.data_source,
            "notes": self.notes,
        }


def artifact_dir(kind: str, version: str) -> Path:
    return settings.artifact_dir / kind / version


def new_version(prefix: str = "v") -> str:
    return f"{prefix}{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


def save_artifact(
    kind: str,
    version: str,
    files: dict[str, Path],
    meta: ArtifactMeta,
    make_latest: bool = True,
) -> Path:
    """Copy `files` into the artifact directory and write its metadata.

    `files` maps a destination filename to an existing source path.
    """
    target = artifact_dir(kind, version)
    target.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        src = Path(src)
        if src.resolve() != (target / name).resolve():
            shutil.copy2(src, target / name)
    (target / METADATA_FILE).write_text(
        json.dumps(meta.to_dict(), indent=2), encoding="utf-8")

    if make_latest:
        pointer = settings.artifact_dir / kind / "LATEST"
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(version, encoding="utf-8")
    log.info("Saved artifact %s/%s -> %s", kind, version, target)
    return target


def latest_version(kind: str) -> str | None:
    pointer = settings.artifact_dir / kind / "LATEST"
    if pointer.exists():
        version = pointer.read_text(encoding="utf-8").strip()
        if artifact_dir(kind, version).exists():
            return version
    root = settings.artifact_dir / kind
    if not root.exists():
        return None
    versions = sorted(
        (p.name for p in root.iterdir() if p.is_dir() and (p / METADATA_FILE).exists()),
        reverse=True,
    )
    return versions[0] if versions else None


def load_metadata(kind: str, version: str | None = None) -> ArtifactMeta | None:
    version = version or latest_version(kind)
    if version is None:
        return None
    path = artifact_dir(kind, version) / METADATA_FILE
    if not path.exists():
        return None
    return ArtifactMeta(**json.loads(path.read_text(encoding="utf-8")))


def resolve(kind: str, version: str | None = None) -> tuple[Path, ArtifactMeta] | None:
    """Directory and metadata for a model version, or None if not trained yet."""
    version = version or latest_version(kind)
    if version is None:
        return None
    directory = artifact_dir(kind, version)
    meta = load_metadata(kind, version)
    if meta is None or not directory.exists():
        return None
    return directory, meta


def list_artifacts() -> list[dict]:
    """Every registered artifact on disk, newest first."""
    out: list[dict] = []
    if not settings.artifact_dir.exists():
        return out
    for kind_dir in sorted(settings.artifact_dir.iterdir()):
        if not kind_dir.is_dir():
            continue
        latest = latest_version(kind_dir.name)
        for version_dir in sorted(kind_dir.iterdir(), reverse=True):
            meta_path = version_dir / METADATA_FILE
            if not version_dir.is_dir() or not meta_path.exists():
                continue
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            data["is_active"] = data.get("version") == latest
            data["path"] = str(version_dir)
            out.append(data)
    return out


def sync_to_database() -> int:
    """Mirror the on-disk registry into `model_artifacts`. Returns rows written."""
    from sqlalchemy import select

    from polaris.db.base import session_scope
    from polaris.db.models import ModelArtifact

    written = 0
    with session_scope() as db:
        for item in list_artifacts():
            existing = db.scalar(
                select(ModelArtifact).where(
                    ModelArtifact.kind == item["kind"],
                    ModelArtifact.version == item["version"],
                )
            )
            if existing is None:
                existing = ModelArtifact(kind=item["kind"], version=item["version"])
                db.add(existing)
                written += 1
            existing.path = item["path"]
            existing.is_active = bool(item.get("is_active"))
            existing.hyperparameters = item.get("hyperparameters", {})
            existing.metrics = item.get("metrics", {})
            existing.train_rows = int(item.get("train_rows", 0))
            existing.notes = item.get("notes", "")
            try:
                existing.trained_at = datetime.fromisoformat(item["trained_at"])
            except (KeyError, ValueError):
                pass
    return written
