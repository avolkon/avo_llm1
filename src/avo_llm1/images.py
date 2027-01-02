"""Загрузка фото по URL с кэшем и статистикой покрытия."""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from avo_llm1.reporting import format_cards
from PIL import Image

IMAGE_DOWNLOAD_TIMEOUT = 12
IMAGE_MAX_BYTES = 8_000_000

# Статистика текущей ячейки (сбрасывается через reset_image_fetch_stats).
_CURRENT_STATS: ImagePrefetchStats | None = None


@dataclass
class ImagePrefetchStats:
    """Сводка загрузки фото за один проход prefetch."""

    cards_total: int = 0
    url_nonempty: int = 0
    url_empty: int = 0
    loaded_ok: int = 0
    failed: int = 0
    error_counts: Counter[str] = field(default_factory=Counter)
    example_failures: list[tuple[str, str]] = field(default_factory=list)
    text_only_cards: int = 0

    def record_failure(self, url: str, kind: str) -> None:
        """Учитывает сбой загрузки."""
        self.failed += 1
        self.error_counts[kind] += 1
        if len(self.example_failures) < 3:
            self.example_failures.append((url[:120], kind))

    def finish_card(self, had_url: bool, path: Path | None) -> None:
        """Завершает учёт карточки."""
        self.cards_total += 1
        if not had_url:
            self.url_empty += 1
            self.text_only_cards += 1
            return
        self.url_nonempty += 1
        if path is not None:
            self.loaded_ok += 1
        else:
            self.text_only_cards += 1


def reset_image_fetch_stats() -> ImagePrefetchStats:
    """Сбрасывает счётчики перед новой ячейкой с загрузкой фото."""
    global _CURRENT_STATS
    _CURRENT_STATS = ImagePrefetchStats()
    return _CURRENT_STATS


def _classify_fetch_error(
    exc: BaseException,
    response: requests.Response | None,
) -> str:
    """Классифицирует ошибку HTTP/SSL/формата."""
    if type(exc).__name__ == "SSLError":
        return "ssl"
    if isinstance(exc, requests.HTTPError) and response is not None:
        code = response.status_code
        if code == 404:
            return "http_404"
        if code == 403:
            return "http_403"
        if code == 424:
            return "http_424"
        return f"http_{code}"
    if isinstance(exc, requests.HTTPError):
        return "http_other"
    if isinstance(exc, ValueError):
        text = str(exc).lower()
        if "изображен" in text or "image" in text or "слишком большой" in text:
            return "not_image"
        return "other"
    if isinstance(exc, requests.RequestException):
        return "network"
    return "other"


def print_image_fetch_summary(
    label: str,
    *,
    vlm_text_only_note: bool = True,
) -> None:
    """Печатает сводку загрузки фото в конце ячейки."""
    stats = _CURRENT_STATS
    if stats is None:
        print(f"{label}: image_fetch_stats не инициализированы", flush=True)
        return
    err_parts = [
        f"{k}={v}" for k, v in sorted(stats.error_counts.items())
    ]
    err_str = ", ".join(err_parts) if err_parts else "нет"
    print(
        f"{label}: cards={stats.cards_total}, "
        f"url_nonempty={stats.url_nonempty}, url_empty={stats.url_empty}, "
        f"photo_loaded={stats.loaded_ok}, photo_failed={stats.failed}, "
        f"errors_by_type: {err_str}",
        flush=True,
    )
    if vlm_text_only_note:
        print(
            f"{label}: без фото, только по тексту: "
            f"{format_cards(stats.text_only_cards)}",
            flush=True,
        )
    for url, kind in stats.example_failures:
        try:
            host = urlparse(url).netloc or url[:60]
        except ValueError:
            host = url[:60]
        print(f"{label}: пример сбоя ({kind}): {host}", flush=True)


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
    response: requests.Response | None = None
    try:
        resp = requests.get(text, timeout=timeout, stream=True)
        response = resp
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
        resp = response
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            resp = exc.response
        kind = _classify_fetch_error(exc, resp)
        if _CURRENT_STATS is not None:
            _CURRENT_STATS.record_failure(text, kind)
        return None


def load_rgb_image(path: Path | None) -> Image.Image | None:
    """Открывает RGB-картинку или None при ошибке."""
    if path is None or not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except OSError:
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
    stats = _CURRENT_STATS
    if stats is None:
        stats = reset_image_fetch_stats()
    mapping: dict[str, Path | None] = {}
    rows = list(cards.iterrows())
    for idx, (_, row) in enumerate(rows):
        cid = str(row["id"])
        url = str(row.get("photo_url", ""))
        had_url = photo_url_nonempty(url)
        path = fetch_image_cached(url, cache_dir)
        mapping[cid] = path
        stats.finish_card(had_url, path)
        if (idx + 1) % progress_every == 0 or idx + 1 == len(rows):
            print(
                f"image_prefetch {idx + 1}/{len(rows)}",
                flush=True,
            )
        time.sleep(0)
    return mapping