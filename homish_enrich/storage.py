"""Upload finished images and build their permanent public URLs (public-read bucket, decision D4)."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import Config
from .gcp import with_retries

log = logging.getLogger("homish_enrich.storage")

CACHE_CONTROL = "public, max-age=31536000, immutable"


def object_name(cfg: Config, project_id: str, slug: str, sha8: str) -> str:
    prefix = cfg.gcp["object_prefix"].strip("/")
    return f"{prefix}/{project_id}/floorplans/{slug}_{sha8}.png"


class GCSUploader:
    def __init__(self, cfg: Config):
        from google.cloud import storage  # lazy: not needed for --dry-run / --local

        self.cfg = cfg
        self.client = storage.Client(project=cfg.gcp["project_id"])
        self.bucket = self.client.bucket(cfg.gcp["bucket"])

    def public_url(self, name: str) -> str:
        return f"{self.cfg.gcp['public_base_url'].rstrip('/')}/{name}"

    def upload(self, data: bytes, name: str, content_type: str = "image/png") -> str:
        blob = self.bucket.blob(name)
        blob.cache_control = CACHE_CONTROL
        # object names contain a content hash, so an existing object is identical - skip re-upload
        if not with_retries(blob.exists, f"exists {name}"):
            with_retries(lambda: blob.upload_from_string(data, content_type=content_type), f"upload {name}")
            log.info("Uploaded gs://%s/%s", self.bucket.name, name)
        return self.public_url(name)

    def delete(self, name: str):
        self.bucket.blob(name).delete()


class LocalUploader:
    """--local: write to output/<slug>/homish_media/<object name> instead of GCS (for trying the pipeline)."""

    def __init__(self, root: Path):
        self.root = root

    def upload(self, data: bytes, name: str, content_type: str = "image/png") -> str:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path.resolve().as_uri()
