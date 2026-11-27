"""Data schemas for Master-Worker orchestration, scenes, tiles, and telemetry."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class EngineType(str, Enum):
    RAYTRACING_3D = "raytracing_3d"
    MANDELBULB_3D = "mandelbulb_3d"
    MANDELBROT_CONVOLUTION = "mandelbrot_convolution"


class TileStatus(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class WorkerStatus(str, Enum):
    ALIVE = "ALIVE"
    DEAD = "DEAD"


class JobStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class RenderJobRequest(BaseModel):
    scene_id: str = Field(default="raytrace_studio", description="Scene JSON stem name")
    width: int = Field(default=4096, ge=128, le=8192)
    height: int = Field(default=4096, ge=128, le=8192)
    tile_size: int = Field(default=128, ge=32, le=1024)
    samples_per_pixel: Optional[int] = Field(default=None, ge=1, le=16)
    max_bounces: Optional[int] = Field(default=None, ge=1, le=10)
    scheduling_mode: str = Field(default="dynamic", pattern="^(dynamic|static)$")
    allowed_workers: Optional[list[str]] = Field(
        default=None,
        description="Optional subset of worker IDs allowed to pull tasks for this job",
    )
    tag: str = Field(default="primary", description="Job tag (e.g. primary, compare_1, compare_n)")


class CompareJobRequest(BaseModel):
    scene_id: str = Field(default="raytrace_studio")
    width: int = Field(default=2048, ge=256, le=4096)
    height: int = Field(default=2048, ge=256, le=4096)
    tile_size: int = Field(default=128, ge=32, le=512)
    samples_per_pixel: Optional[int] = Field(default=None, ge=1, le=8)


class WorkerRegisterRequest(BaseModel):
    worker_id: str
    hostname: str = "localhost"
    pid: Optional[int] = None
    cpu_cores: int = 1
    threads: int = 1
    control_url: Optional[str] = None


class WorkerHeartbeatRequest(BaseModel):
    worker_id: str
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    active_tile_id: Optional[int] = None
    timestamp: float = 0.0


class TileSubmitRequest(BaseModel):
    job_id: str
    tile_id: int
    worker_id: str
    x: int
    y: int
    w: int
    h: int
    compute_ms: float
    assigned_timestamp: float
    worker_send_timestamp: float
    rgb_png_b64: str
    checkpoint_path: Optional[str] = None


class TileTaskResponse(BaseModel):
    has_task: bool
    job_id: Optional[str] = None
    tile_id: Optional[int] = None
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    width: int = 4096
    height: int = 4096
    scene_id: Optional[str] = None
    scene_config: Optional[dict[str, Any]] = None
    assigned_timestamp: float = 0.0
    retry_count: int = 0


class ChaosKillResponse(BaseModel):
    worker_id: str
    status: str
    method: str
    message: str
