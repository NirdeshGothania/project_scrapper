"""
output/<slug>/enrich_manifest.json - one entry per generated asset.

Makes reruns idempotent: an image is paid for once per (source hash, prompt version, model).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def floorplan_key(plan_id: str, source_sha256: str) -> str:
    return f"fp:{plan_id}:{source_sha256[:16]}"


def spec_key(source_sha256: str) -> str:
    return f"spec:{source_sha256[:16]}"


def description_key(facts_sha256: str) -> str:
    return f"desc:{facts_sha256[:16]}"


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            self.entries = json.loads(path.read_text(encoding="utf-8"))

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self.entries.get(key)

    def cached(self, key: str, *, prompt_version: str, model: str, statuses=("published",)) -> dict | None:
        """Entry for this key if it was produced with the same prompt + model and has an accepted status."""
        e = self.get(key)
        if e and e.get("prompt_version") == prompt_version and e.get("model") == model and e.get("status") in statuses:
            return e
        return None

    def by_source_url(self, url: str, prefix: str = "fp:") -> list[dict]:
        """Entries for this source URL, newest first. Used by --dry-run (it has no image hash)."""
        with self._lock:
            found = [e for k, e in self.entries.items() if k.startswith(prefix) and e.get("source_url") == url]
        return sorted(found, key=lambda e: e.get("updated_at") or "", reverse=True)

    def put(self, key: str, entry: dict):
        with self._lock:
            self.entries[key] = {**entry, "updated_at": now_iso()}
            self._save_locked()

    def _save_locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.entries, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)     # atomic: a crash never leaves a half-written manifest
