"""Shared Storage Layer: Scene JSON loading, Tile Checkpointing, and 4K Image Assembly.

Represents Component #4 (Shared / Distributed Storage: Docker Volume / NFS) in the UAS architecture.
Completed tile buffers are persisted to shared storage so that worker failures never lose completed
tiles, and final 4096x4096 images can be deterministically assembled and integrity-checked.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.common.config import CHECKPOINTS_DIR, OUTPUTS_DIR, SCENES_DIR, ensure_directories


class SharedStorageManager:
    """Manages scenes, tile checkpoints, and final assembled PNG outputs on shared storage."""

    def __init__(
        self,
        scenes_dir: Path | None = None,
        checkpoints_dir: Path | None = None,
        outputs_dir: Path | None = None,
    ) -> None:
        ensure_directories()
        self.scenes_dir = Path(scenes_dir or SCENES_DIR)
        self.checkpoints_dir = Path(checkpoints_dir or CHECKPOINTS_DIR)
        self.outputs_dir = Path(outputs_dir or OUTPUTS_DIR)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Scene definitions
    # ------------------------------------------------------------------
    def list_scenes(self) -> list[dict[str, Any]]:
        """List all available scene JSON descriptors."""
        scenes: list[dict[str, Any]] = []
        for path in sorted(self.scenes_dir.glob("*.json")):
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            scenes.append(
                {
                    "id": path.stem,
                    "name": data.get("name", path.stem),
                    "engine": data.get("engine", "raytracing_3d"),
                    "description": data.get("description", ""),
                    "default_spp": data.get("samples_per_pixel", 2),
                    "default_max_bounces": data.get("max_bounces", 4),
                    "file": str(path.name),
                }
            )
        return scenes

    def load_scene(self, scene_id: str) -> dict[str, Any]:
        """Load a scene configuration JSON by its stem ID."""
        path = self.scenes_dir / f"{scene_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Scene '{scene_id}' not found at {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["id"] = scene_id
        return data

    # ------------------------------------------------------------------
    # Tile checkpoints
    # ------------------------------------------------------------------
    def job_checkpoint_dir(self, job_id: str) -> Path:
        job_dir = self.checkpoints_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def save_tile_checkpoint(
        self,
        job_id: str,
        tile_id: int,
        x: int,
        y: int,
        rgb: np.ndarray,
    ) -> Path:
        """Persist a single rendered tile (H, W, 3 uint8) to shared checkpoint storage."""
        job_dir = self.job_checkpoint_dir(job_id)
        tile_path = job_dir / f"tile_{tile_id:05d}_{x}_{y}.npy"
        # Write atomically via temp file + replace to survive crashes mid-write
        tmp_path = job_dir / f".tmp_tile_{tile_id:05d}.npy"
        with tmp_path.open("wb") as fh:
            np.save(fh, rgb.astype(np.uint8, copy=False))
        tmp_path.replace(tile_path)
        return tile_path

    def load_tile_checkpoint(self, path: Path) -> np.ndarray:
        return np.load(path)

    # ------------------------------------------------------------------
    # Full image assembly & pixel integrity verification
    # ------------------------------------------------------------------
    def assemble_from_tiles(
        self,
        job_id: str,
        width: int,
        height: int,
        tiles: list[tuple[int, int, int, int, np.ndarray]],
        output_name: str | None = None,
    ) -> dict[str, Any]:
        """Assemble full RGB canvas from tile arrays and verify 100% pixel coverage."""
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        coverage = np.zeros((height, width), dtype=np.uint8)

        for x, y, w, h, rgb in tiles:
            canvas[y : y + h, x : x + w, :] = rgb[:h, :w, :]
            coverage[y : y + h, x : x + w] = 1

        covered_pixels = int(coverage.sum())
        total_pixels = int(width * height)
        integrity_pct = (covered_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        filename = output_name or f"{job_id}_{width}x{height}.png"
        out_path = self.outputs_dir / filename
        Image.fromarray(canvas, mode="RGB").save(out_path, format="PNG", compress_level=4)

        # Also save a fast 1024px preview for web/report viewing
        preview_name = f"{Path(filename).stem}_preview.png"
        preview_path = self.outputs_dir / preview_name
        preview_img = Image.fromarray(canvas, mode="RGB")
        if max(width, height) > 1024:
            preview_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        preview_img.save(preview_path, format="PNG")

        sha256 = hashlib.sha256(canvas.tobytes()).hexdigest()
        return {
            "output_path": str(out_path),
            "output_filename": filename,
            "preview_path": str(preview_path),
            "preview_filename": preview_name,
            "width": width,
            "height": height,
            "total_pixels": total_pixels,
            "covered_pixels": covered_pixels,
            "integrity_pct": round(integrity_pct, 4),
            "sha256": sha256,
        }

    def save_canvas_png(
        self,
        canvas: np.ndarray,
        filename: str,
        save_preview: bool = True,
    ) -> dict[str, Any]:
        """Save an already-assembled (H, W, 3) uint8 numpy array to shared outputs."""
        height, width = int(canvas.shape[0]), int(canvas.shape[1])
        out_path = self.outputs_dir / filename
        Image.fromarray(canvas, mode="RGB").save(out_path, format="PNG", compress_level=4)

        preview_name = f"{Path(filename).stem}_preview.png"
        preview_path = self.outputs_dir / preview_name
        if save_preview:
            preview_img = Image.fromarray(canvas, mode="RGB")
            if max(width, height) > 1024:
                preview_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            preview_img.save(preview_path, format="PNG")

        sha256 = hashlib.sha256(canvas.tobytes()).hexdigest()
        return {
            "output_path": str(out_path),
            "output_filename": filename,
            "preview_path": str(preview_path) if save_preview else None,
            "preview_filename": preview_name if save_preview else None,
            "width": width,
            "height": height,
            "total_pixels": width * height,
            "integrity_pct": 100.0,
            "sha256": sha256,
        }
