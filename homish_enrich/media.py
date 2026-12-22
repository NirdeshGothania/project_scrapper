"""Downloading source files (gallery photos, logos, floor plans, brochure) and naming them."""

from __future__ import annotations

import io
import re
import time

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36")
EXT = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif", "application/pdf": "pdf"}


def download(url: str, retries: int = 3, timeout: int = 30, max_bytes: int | None = None) -> bytes:
    """GET a public file the way the portal page loads it (browser UA + Referer)."""
    import requests

    last: Exception | None = None
    for i in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT, "Referer": "https://www.99acres.com/"},
                             timeout=timeout)
            if r.status_code == 200 and r.content:
                if max_bytes and len(r.content) > max_bytes:
                    raise ValueError(f"{len(r.content):,} bytes is over the {max_bytes:,} byte limit")
                return r.content
            last = RuntimeError(f"HTTP {r.status_code}")
        except ValueError:
            raise
        except requests.RequestException as e:
            last = e
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"download failed for {url}: {last}")


def image_mime(data: bytes) -> str:
    from PIL import Image

    fmt = (Image.open(io.BytesIO(data)).format or "PNG").upper()
    return {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif"}.get(fmt, "image/png")


def sniff_mime(data: bytes) -> str | None:
    """Mime type from the first bytes, or None when it is not an image / PDF we accept."""
    if data[:4] == b"%PDF":
        return "application/pdf"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"glTF":
        return "model/gltf-binary"
    return None


def slug(text: str | None, limit: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:limit].strip("-") or "file"
