"""
Vertex AI (google-genai) and Cloud Storage clients.

Auth: Application Default Credentials (`gcloud auth application-default login` on a laptop,
the attached service account on Cloud Run / a VM). No key files.

Work is split between models:
  image models  ([models] image_models, tried in order) - redraw the plan
  text model    ([models] text_model)                   - read the plan spec, QA review, description
A model the project cannot use (403 paid-account-only, 404 not enabled) is skipped for the rest
of the run and the next image model is used. Calls are paced by a shared per-minute rate limiter.
"""

from __future__ import annotations

import io
import json
import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Any

from .config import Config

log = logging.getLogger("homish_enrich.gcp")

RETRY_CODES = {408, 429, 500, 502, 503, 504}
ACCESS_CODES = {401, 403, 404}
# aspect ratios accepted by Gemini image models
ASPECT_RATIOS = {"1:1": 1.0, "2:3": 2 / 3, "3:2": 1.5, "3:4": 0.75, "4:3": 4 / 3, "4:5": 0.8,
                 "5:4": 1.25, "9:16": 9 / 16, "16:9": 16 / 9, "21:9": 21 / 9}


class GenerationError(RuntimeError):
    """The model answered but returned nothing usable (blocked, empty, no image)."""


class AccessError(RuntimeError):
    """Project-level problem (billing / permission / model not enabled). Retrying cannot help."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


@dataclass
class ImageResult:
    data: bytes
    model: str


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


def nearest_aspect_ratio(width: int, height: int) -> str:
    r = width / height
    return min(ASPECT_RATIOS, key=lambda k: abs(ASPECT_RATIOS[k] - r))


def with_retries(fn, what: str, attempts: int = 8):
    """Retry transient Vertex / GCS errors with exponential backoff + jitter.

    429 (quota) waits longer than 5xx: per-minute quotas for image models on a new project are
    small, so short waits just burn more requests. 401/403/404 become AccessError (not retried)."""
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
        self.image_models: list[str] = list(cfg.models["image_models"])
        self.unavailable: dict[str, str] = {}          # model -> why it was skipped this run
        rl = cfg.get("rate_limits", {})
        self._image_rl = RateLimiter(rl.get("image_rpm"))
        self._text_rl = RateLimiter(rl.get("text_rpm"))
        self.calls: dict[str, Any] = {"image": 0, "text": 0, "image_by_model": {}}
        self._lock = threading.Lock()

    def _count(self, kind: str, model: str | None = None):
        with self._lock:
            self.calls[kind] += 1
            if model:
                self.calls["image_by_model"][model] = self.calls["image_by_model"].get(model, 0) + 1

    def available_image_models(self) -> list[str]:
        with self._lock:
            return [m for m in self.image_models if m not in self.unavailable]

    def _mark_unavailable(self, model: str, err: AccessError):
        with self._lock:
            if model in self.unavailable:
                return
            self.unavailable[model] = str(err).splitlines()[0]
        rest = self.available_image_models()
        log.warning("image model %s is not usable on this project (HTTP %s) - %s",
                    model, err.code, f"switching to {rest[0]}" if rest else "no image model left")

    # ------------------------------------------------------------------ image
    def edit_image(self, image_bytes: bytes, mime_type: str, prompt: str, aspect_ratio: str | None,
                   references: list | None = None) -> ImageResult:
        """Redraw `image_bytes`. `references` = [(label, bytes, mime), ...] shown before the plan."""
        last: AccessError | None = None
        for model in self.available_image_models():
            try:
                return ImageResult(self._edit_with(model, image_bytes, mime_type, prompt, aspect_ratio, references),
                                   model)
            except AccessError as e:
                self._mark_unavailable(model, e)
                last = e
        tried = ", ".join(f"{m} ({why[:80]})" for m, why in self.unavailable.items())
        raise AccessError(f"no usable image model - tried: {tried}" + (f"\n  -> {str(last).splitlines()[-1].strip()}"
                                                                       if last else ""),
                          code=last.code if last else None)

    def _edit_with(self, model, image_bytes, mime_type, prompt, aspect_ratio, references) -> bytes:
        from google.genai import types

        fp = self.cfg.floorplans
        kwargs: dict[str, Any] = {"response_modalities": list(fp["response_modalities"]),
                                  "temperature": fp["temperature"]}
        if aspect_ratio:
            kwargs["image_config"] = types.ImageConfig(aspect_ratio=aspect_ratio)
        config = types.GenerateContentConfig(**kwargs)
        contents: list[Any] = []
        for label, data, mime in references or []:
            contents += [label, types.Part.from_bytes(data=data, mime_type=mime)]
        contents += ["PLAN TO REDRAW:" if references else "", types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                     prompt]
        contents = [c for c in contents if c != ""]

        def call():
            self._image_rl.wait()
            self._count("image", model)
            return self.client.models.generate_content(model=model, contents=contents, config=config)

        resp = with_retries(call, f"image generation ({model})")
        for cand in resp.candidates or []:
            for part in (cand.content.parts if cand.content else []) or []:
                if part.inline_data and part.inline_data.data:
                    return part.inline_data.data
        reason = getattr((resp.candidates or [None])[0], "finish_reason", None) if resp.candidates else None
        feedback = getattr(resp, "prompt_feedback", None)
        raise GenerationError(f"no image returned (finish_reason={reason}, feedback={feedback}, text={resp.text!r:.200})")

    # ------------------------------------------------------------------ structured text / vision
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


def image_mime(data: bytes) -> str:
    from PIL import Image

    fmt = (Image.open(io.BytesIO(data)).format or "PNG").upper()
    return {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif"}.get(fmt, "image/png")
