"""Подготовка изображений и устройств для VLM."""

from PIL import Image

from avo_llm1.devices import pick_llm_device, pick_vlm_device
from avo_llm1.images import resize_for_vlm


def test_resize_for_vlm_reduces_large_image():
    image = Image.new("RGB", (2000, 1500), color=(1, 2, 3))
    out = resize_for_vlm(image, max_edge=768, scale=1.0)
    assert max(out.size) <= 768


def test_pick_devices_strings():
    assert pick_llm_device() in {"cpu", "cuda:0"}
    assert pick_vlm_device() in {"cpu", "cuda:0", "cuda:1"}