"""Выбор GPU для текстовой LLM и VLM."""

from __future__ import annotations

import gc

import torch


def cuda_count() -> int:
    """Число GPU CUDA."""
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


def pick_llm_device() -> str:
    """Текстовая LLM — на первом GPU."""
    if cuda_count() >= 1:
        return "cuda:0"
    return "cpu"


def pick_vlm_device() -> str:
    """VLM — на втором GPU при наличии, иначе на первом."""
    if cuda_count() >= 2:
        return "cuda:1"
    if cuda_count() >= 1:
        return "cuda:0"
    return "cpu"


def release_cuda_memory() -> None:
    """Освобождает память CUDA."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_mem_mib(device: str | None = None) -> str:
    """Свободная и полная память CUDA в МиБ."""
    if not torch.cuda.is_available():
        return "cpu"
    idx = 0
    if device and device.startswith("cuda:"):
        idx = int(device.split(":")[1])
    free, total = torch.cuda.mem_get_info(idx)
    free_mib = free / (1 << 20)
    total_mib = total / (1 << 20)
    return f"cuda:{idx} free {free_mib:.0f} MiB / {total_mib:.0f} MiB"
