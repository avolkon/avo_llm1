"""Загрузка фото по URL с кэшем и статистикой покрытия."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

IMAGE_DOWNLOAD_TIMEOUT = 12
IMAGE_MAX_BYTES = 8_000_000


def photo_url_nonempty(value: object) -> bool:
    """Доля карточек с непустым photo_url."""
    return bool(str(value or "").strip())


def photo_coverage_frame(frame: pd.DataFrame) -> dict[str, float | int]:
    """Доля карточек с непустым photo_url."""
    n = len(frame)
    if n == 0:
        return {"rows": 0, "with_photo": 0, "share": 0.0}
    filled = int(frame["photo_url"].map(photo_url_nonempty).sum())
    return {
        "rows": n,
        "with_photo": filled,
        "share": round(filled / n, 4),
    }


def _cache_path(cache_dir: Path, url: str) -> Path:
    """Путь кэша изображения по URL."""
    digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.jpg"


def fetch_image_cached(
    url: str,
    cache_dir: Path,
    *,
    timeout: float = IMAGE_DOWNLOAD_TIMEOUT,
) -> Path | None:
    """Скачивает изображение в кэш или возвращает существующий путь."""
    text = str(url or "").strip()
    if not text:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = _cache_path(cache_dir, text)
    if target.is_file() and target.stat().st_size > 0:
        return target
    try:
        resp = requests.get(text, timeout=timeout, stream=True)
        resp.raise_for_status()
        data = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            data.extend(chunk)
            if len(data) > IMAGE_MAX_BYTES:
                raise ValueError("слишком большой файл")
        if not data:
            return None
        target.write_bytes(bytes(data))
        with Image.open(target) as img:
            img.convert("RGB").save(target, format="JPEG", quality=92)
        return target
    except (OSError, ValueError, requests.RequestException) as exc:
        if target.is_file():
            target.unlink(missing_ok=True)
        print(f"image_fetch_failed: {text[:80]} ({exc})", flush=True)
        return None


def load_rgb_image(path: Path | None) -> Image.Image | None:
    """Открывает RGB-картинку или None при ошибке."""
    if path is None or not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except OSError as exc:
        print(f"image_open_failed: {path} ({exc})", flush=True)
        return None


def resize_for_vlm(
    image: Image.Image,
    *,
    max_edge: int,
    scale: float = 1.0,
) -> Image.Image:
    """Уменьшает изображение с сохранением пропорций."""
    if scale <= 0 or scale > 1.0:
        scale = 1.0
    width, height = image.size
    long_side = max(width, height)
    target = int(min(max_edge, long_side) * scale)
    target = max(target, 64)
    if long_side <= target and scale >= 1.0:
        return image
    ratio = target / long_side
    new_size = (
        max(1, int(width * ratio)),
        max(1, int(height * ratio)),
    )
    return image.resize(new_size, Image.Resampling.BICUBIC)


def prefetch_images(
    cards: pd.DataFrame,
    cache_dir: Path,
    *,
    progress_every: int = 50,
) -> dict[str, Path | None]:
    """Предзагрузка фото для набора карточек: id -> путь или None."""
    mapping: dict[str, Path | None] = {}
    rows = list(cards.iterrows())
    for idx, (_, row) in enumerate(rows):
        cid = str(row["id"])
        url = str(row.get("photo_url", ""))
        mapping[cid] = fetch_image_cached(url, cache_dir)
        if (idx + 1) % progress_every == 0 or idx + 1 == len(rows):
            print(
                f"image_prefetch {idx + 1}/{len(rows)}",
                flush=True,
            )
        time.sleep(0)
    return mapping
