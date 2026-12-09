"""
Vertex AI (google-genai) client. GCP is used for ONE thing: rewriting the project description
with the text model ([models] text_model). Floor plans are redrawn locally (OpenCV) and every file
goes into the upload bundle - nothing is stored on Google Cloud.

Auth: Application Default Credentials (`gcloud auth application-default login` on a laptop,
the attached service account on Cloud Run / a VM). No key files.
Calls are paced by a shared per-minute rate limiter.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from typing import Any

from .config import Config

log = logging.getLogger("homish_enrich.gcp")

RETRY_CODES = {408, 429, 500, 502, 503, 504}
ACCESS_CODES = {401, 403, 404}


class GenerationError(RuntimeError):
    """The model answered but returned nothing usable (blocked or empty)."""


class AccessError(RuntimeError):
    """Project-level problem (billing / permission / model not enabled). Retrying cannot help."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def _code(e: Exception) -> int | None:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def access_hint(msg: str, code: int | None = None) -> str:
    m = msg.lower()
    if "billing" in m:
        return ("Google is refusing Gemini calls for this billing account (Free Trial / unverified accounts get "
                "this for every model). Console -> Billing -> Overview: click 'Verify account', then 'Free trial "
                "account' -> Upgrade (PLAN_vertex_enrichment.md §2.2)")
    if code == 404 or "not found" in m or "does not have access" in m:
        return "the model id is wrong or not enabled for this project/location (Model Garden, §2.4)"
    if "has not been used" in m or "is disabled" in m or "service_disabled" in m:
        return "the Vertex AI API is not enabled: gcloud services enable aiplatform.googleapis.com (§2.3)"
    return "the signed-in account lacks permission on the project (§2.1 / §2.7)"


class RateLimiter:
    """Spaces calls evenly at `rpm` per minute across all threads (0 = unlimited)."""

    def __init__(self, rpm: float | int | None):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> float:
        if not self.interval:
            return 0.0
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)
        return delay


def with_retries(fn, what: str, attempts: int = 8):
    """Retry transient Vertex errors with exponential backoff + jitter.

    429 (quota) waits longer than 5xx: short waits just burn more requests. 401/403/404 become AccessError (not retried)."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            code = _code(e)
            if code in ACCESS_CODES and type(e).__module__.startswith("google"):
                raise AccessError(f"{what}: HTTP {code} - {str(e)[:300]}\n  -> {access_hint(str(e), code)}",
                                  code=code) from e
            transient = code in RETRY_CODES or isinstance(e, (ConnectionError, TimeoutError))
            if not transient or i == attempts - 1:
                raise
            base = 10 * (2 ** i) if code == 429 else 2 ** (i + 1)
            wait = min(90.0, base) + random.uniform(0, 3)
            log.warning("%s: HTTP %s - retrying in %.0fs (%d/%d)", what, code, wait, i + 1, attempts - 1)
            time.sleep(wait)


class VertexClient:
    """Thin wrapper over google-genai for the calls the pipeline needs. Thread-safe; share one per run."""

    def __init__(self, cfg: Config):
        from google import genai  # imported lazily so --dry-run works without credentials

        self.cfg = cfg
        self.client = genai.Client(vertexai=True, project=cfg.gcp["project_id"], location=cfg.gcp["location"])
        rl = cfg.get("rate_limits", {})
        self._text_rl = RateLimiter(rl.get("text_rpm"))
        self.calls: dict[str, Any] = {"text": 0}
        self._lock = threading.Lock()

    def _count(self, kind: str):
        with self._lock:
            self.calls[kind] += 1

    # ------------------------------------------------------------------ structured text
    def generate_json(self, contents: list, schema, system: str | None = None,
                      temperature: float = 0.2) -> dict:
        from google.genai import types

        parts = []
        for c in contents:
            if isinstance(c, tuple):            # (bytes, mime_type)
                parts.append(types.Part.from_bytes(data=c[0], mime_type=c[1]))
            else:
                parts.append(c)
        config = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                             response_mime_type="application/json", response_schema=schema)

        def call():
            self._text_rl.wait()
            self._count("text")
            return self.client.models.generate_content(model=self.cfg.models["text_model"],
                                                       contents=parts, config=config)

        resp = with_retries(call, "text generation")
        if getattr(resp, "parsed", None) is not None:
            parsed = resp.parsed
            return parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        if not resp.text:
            raise GenerationError("empty JSON response")
        return json.loads(resp.text)

    def ping(self) -> str:
        from google.genai import types

        resp = with_retries(lambda: self.client.models.generate_content(
            model=self.cfg.models["text_model"], contents="Reply with exactly: OK",
            config=types.GenerateContentConfig(temperature=0)), "ping")
        return (resp.text or "").strip()

