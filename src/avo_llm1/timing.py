"""Печать длительности этапов конвейера."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def stage_timer(name: str, timings: dict[str, float]) -> Iterator[None]:
    """Замеряет этап и печатает длительность в секундах."""
    started = time.perf_counter()
    yield
    elapsed = time.perf_counter() - started
    timings[name] = elapsed
    print(f"этап {name}: {elapsed:.1f} с", flush=True)
