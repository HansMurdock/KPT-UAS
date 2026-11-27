"""Unified Compute Kernel Dispatcher, Tile Grid Generator, and Numba JIT Warm-up."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.common.models import EngineType
from src.kernel.fractal import render_mandelbrot_tile, render_mandelbulb_tile
from src.kernel.raytracer import render_raytrace_tile


def generate_tile_grid(
    width: int,
    height: int,
    tile_size: int,
    order: str = "spiral",
) -> list[dict[str, int]]:
    """Partition a (width x height) pixel matrix into independent (x, y, w, h) tiles.

    For 4096 x 4096 with tile_size = 128, this produces exactly 32 x 32 = 1,024 tiles.
    Supports:
    - 'scanline': top-to-bottom, left-to-right
    - 'spiral': center-outward (visually dramatic for live demo + puts heavy center tiles first
                for LPT-style dynamic load balancing!)
    """
    tiles: list[dict[str, int]] = []
    tid = 0
    for y in range(0, height, tile_size):
        h = min(tile_size, height - y)
        for x in range(0, width, tile_size):
            w = min(tile_size, width - x)
            tiles.append({"tile_id": tid, "x": x, "y": y, "w": w, "h": h})
            tid += 1

    if order == "spiral":
        cx = width * 0.5
        cy = height * 0.5
        tiles.sort(
            key=lambda t: (
                (t["x"] + t["w"] * 0.5 - cx) ** 2 + (t["y"] + t["h"] * 0.5 - cy) ** 2
            )
        )
        # Re-index sequentially after sorting for clean task IDs
        for idx, tile in enumerate(tiles):
            tile["tile_id"] = idx

    return tiles


def render_tile(
    scene_cfg: dict[str, Any],
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """Dispatch tile computation to the configured engine kernel."""
    engine = scene_cfg.get("engine", EngineType.RAYTRACING_3D.value)
    if engine == EngineType.RAYTRACING_3D.value:
        return render_raytrace_tile(scene_cfg, tile_x, tile_y, tile_w, tile_h, full_w, full_h)
    if engine == EngineType.MANDELBULB_3D.value:
        return render_mandelbulb_tile(scene_cfg, tile_x, tile_y, tile_w, tile_h, full_w, full_h)
    if engine == EngineType.MANDELBROT_CONVOLUTION.value:
        return render_mandelbrot_tile(scene_cfg, tile_x, tile_y, tile_w, tile_h, full_w, full_h)
    raise ValueError(f"Unsupported engine type: {engine}")


def warmup_kernel(scene_cfg: dict[str, Any]) -> None:
    """Compile and cache Numba LLVM machine code on a tiny 8x8 tile before benchmarking."""
    render_tile(scene_cfg, 0, 0, 8, 8, 64, 64)
