"""Recognising graphics cards, and noticing when the game runs on the slower of two."""

from __future__ import annotations

import sys

import pytest

from starbound_remastered.core import gpu
from starbound_remastered.gfx import texpack


@pytest.mark.parametrize("renderer, version, name, driver, rtx", [
    ("NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2", "3.3.0 NVIDIA 572.47", "NVIDIA GeForce RTX 4060 Laptop GPU",
     "572.47", True),
    ("NVIDIA GeForce RTX 2070 SUPER/PCIe/SSE2", "4.6.0 NVIDIA 620.70.10", "NVIDIA GeForce RTX 2070 SUPER",
     "620.70.10", True),
    ("Quadro RTX 4000/PCIe/SSE2", "3.3.0 NVIDIA 552.22", "Quadro RTX 4000", "552.22", True),
    ("NVIDIA GeForce GTX 1660 Ti/PCIe/SSE2", "3.3.0 NVIDIA 560.94", "NVIDIA GeForce GTX 1660 Ti", "560.94", False),
])
def test_nvidia_cards(renderer: str, version: str, name: str, driver: str, rtx: bool) -> None:
    card = gpu.identify(renderer, "NVIDIA Corporation", version, 8188)
    assert (card.name, card.vendor, card.driver, card.rtx) == (name, "nvidia", driver, rtx)
    assert not card.integrated and card.summary() == f"{name}, 8 GB, driver {driver}"


@pytest.mark.parametrize("renderer, vendor, integrated", [
    ("Intel(R) UHD Graphics 770", "intel", True), ("Intel(R) Arc(TM) Graphics", "intel", True),
    ("Intel(R) Arc(TM) 140V GPU (16GB)", "intel", True), ("Intel(R) Arc(TM) A770 Graphics", "intel", False),
    ("Intel(R) Arc(TM) B580 Graphics", "intel", False), ("AMD Radeon(TM) Graphics", "amd", True),
    ("AMD Radeon 780M Graphics", "amd", True), ("AMD Radeon(TM) 890M Graphics", "amd", True),
    ("AMD Radeon(TM) Vega 8 Graphics", "amd", True), ("Radeon RX Vega", "amd", False),
    ("AMD Radeon RX 7600M XT", "amd", False), ("AMD Radeon RX 9070 XT", "amd", False),
    ("Microsoft Basic Render Driver", "software", True), ("GDI Generic", "software", True),
    ("llvmpipe (LLVM 23.1.8, 256 bits)", "software", True),
])
def test_other_gpus(renderer: str, vendor: str, integrated: bool) -> None:
    card = gpu.identify(renderer)
    assert (card.vendor, card.integrated, card.rtx) == (vendor, integrated, False)


def test_the_faster_card_is_noticed_when_the_game_is_not_on_it() -> None:
    intel = gpu.identify("Intel(R) UHD Graphics", vram_mb=128)
    rtx = gpu.identify("NVIDIA GeForce RTX 4060 Laptop GPU", vram_mb=8188)
    basic = gpu.identify("Microsoft Basic Render Driver")
    assert gpu.better_adapter(intel, [intel, rtx, basic]) is rtx
    assert gpu.better_adapter(rtx, [intel, rtx, basic]) is None
    assert gpu.better_adapter(intel, [intel, basic]) is None


def test_the_pack_fits_the_cards_memory() -> None:
    def sizes(vram: int) -> tuple[int, int, int]:
        return tuple(f("ultra", False, vram) for f in (texpack.detail_size, texpack.globe_size, texpack.ground_size))

    assert sizes(0) == sizes(8188) == (8192, 4096, 4096)  # unknown, and 8 GB
    assert sizes(6144) == sizes(4096) == (4096, 4096, 4096)
    assert sizes(2048) == (2048, 2048, 2048)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows")
def test_windows_lists_its_adapters() -> None:
    found = gpu.windows_adapters()
    assert found and all(a.name for a in found)


def test_the_title_screen_warns_about_the_slower_gpu(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.scenes.title import TitleScene

    monkeypatch.setattr(gpu, "windows_adapters", lambda: [gpu.identify("NVIDIA GeForce RTX 4060 Laptop GPU")])
    app = App(Config(), tmp_path, save_config_on_exit=False, sound=False, headless=True)
    app.init()
    try:
        app._check_gpu(gpu.identify("NVIDIA GeForce RTX 4060 Laptop GPU"))
        assert app.gpu_notice == ""
        app._check_gpu(gpu.identify("Intel(R) UHD Graphics"))
        assert "RTX 4060" in app.gpu_notice and "High performance" in app.gpu_notice
        app.start(TitleScene(app))
        app.frame(1 / 60)
    finally:
        app.shutdown()
