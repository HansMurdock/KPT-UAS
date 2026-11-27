"""Mode 2 — Master / Coordinator Node (FastAPI + REST + WebSocket + Fault Detection + Prometheus).

Implements:
- Component #1: Master / Coordinator Node (Dynamic Tile Queue, Task Leasing, Heartbeat Monitor,
  Auto Re-queuing on node failure, 4K Canvas Assembly & Integrity Verification)
- Component #3: Communication Layer (REST Task/Heartbeat API + Real-Time WebSocket Broadcast)
- Component #5: Monitoring Module (Prometheus `/metrics` exporter + live telemetry stream)
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import signal
import subprocess
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.common.config import (
    HEARTBEAT_CHECK_PERIOD_SEC,
    HEARTBEAT_TIMEOUT_SEC,
    MASTER_HOST,
    MASTER_PORT,
    OUTPUTS_DIR,
    WEB_DIR,
    WORKER_COLORS,
    ensure_directories,
)
from src.common.models import (
    ChaosKillResponse,
    CompareJobRequest,
    JobStatus,
    RenderJobRequest,
    TileStatus,
    TileSubmitRequest,
    TileTaskResponse,
    WorkerHeartbeatRequest,
    WorkerRegisterRequest,
    WorkerStatus,
)
from src.common.storage import SharedStorageManager
from src.kernel.dispatcher import generate_tile_grid

# ---------------------------------------------------------------------------
# Prometheus Metrics (Component #5 — Bonus +5%)
# ---------------------------------------------------------------------------
PROM_WORKERS_ACTIVE = Gauge(
    "renderfarm_workers_active", "Number of currently ALIVE worker nodes"
)
PROM_WORKERS_DEAD = Counter(
    "renderfarm_workers_dead_total", "Total number of worker node failure detections"
)
PROM_TILES_COMPLETED = Counter(
    "renderfarm_tiles_completed_total",
    "Total rendered tiles completed",
    ["worker_id", "scene_id"],
)
PROM_TILES_REQUEUED = Counter(
    "renderfarm_tiles_requeued_total",
    "Total tiles automatically re-queued due to worker failure",
)
PROM_TILE_COMPUTE_SEC = Histogram(
    "renderfarm_tile_compute_seconds",
    "Pure compute duration per tile on worker nodes",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PROM_TILE_NET_LATENCY_MS = Histogram(
    "renderfarm_tile_network_latency_ms",
    "Communication overhead latency per tile (roundtrip minus compute) in ms",
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0),
)
PROM_THROUGHPUT_TPS = Gauge(
    "renderfarm_throughput_tiles_per_sec", "Current live tile completion throughput (tiles/sec)"
)
PROM_WORKER_CPU = Gauge(
    "renderfarm_worker_cpu_percent", "Live CPU utilization reported by worker", ["worker_id"]
)
PROM_WORKER_MEM = Gauge(
    "renderfarm_worker_memory_mb", "Live RSS memory (MB) reported by worker", ["worker_id"]
)
PROM_FAULT_RECOVERY_SEC = Histogram(
    "renderfarm_fault_recovery_seconds",
    "Time from worker death detection until failed tile is reassigned/recovered",
    buckets=(0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0),
)


# ---------------------------------------------------------------------------
# Internal Coordinator State Structures
# ---------------------------------------------------------------------------
@dataclass
class WorkerRecord:
    worker_id: str
    hostname: str
    color: str
    pid: int | None = None
    cpu_cores: int = 1
    threads: int = 1
    control_url: str | None = None
    status: WorkerStatus = WorkerStatus.ALIVE
    registered_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    tiles_completed: int = 0
    total_compute_ms: float = 0.0
    active_job_id: str | None = None
    active_tile_id: int | None = None
    kill_triggered_at: float | None = None
    dead_detected_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "hostname": self.hostname,
            "color": self.color,
            "pid": self.pid,
            "cpu_cores": self.cpu_cores,
            "threads": self.threads,
            "status": self.status.value,
            "cpu_percent": round(self.cpu_percent, 1),
            "memory_mb": round(self.memory_mb, 1),
            "tiles_completed": self.tiles_completed,
            "avg_compute_ms": round(
                self.total_compute_ms / self.tiles_completed, 2
            )
            if self.tiles_completed > 0
            else 0.0,
            "active_job_id": self.active_job_id,
            "active_tile_id": self.active_tile_id,
            "last_heartbeat_ago_sec": round(max(0.0, time.time() - self.last_heartbeat), 2),
        }


@dataclass
class TileRecord:
    tile_id: int
    x: int
    y: int
    w: int
    h: int
    status: TileStatus = TileStatus.PENDING
    worker_id: str | None = None
    assigned_at: float = 0.0
    completed_at: float = 0.0
    compute_ms: float = 0.0
    network_latency_ms: float = 0.0
    retry_count: int = 0
    failed_at: float = 0.0
    checkpoint_path: str | None = None


@dataclass
class RenderJobState:
    job_id: str
    tag: str
    scene_id: str
    scene_config: dict[str, Any]
    width: int
    height: int
    tile_size: int
    scheduling_mode: str
    allowed_workers: set[str] | None
    tiles: dict[int, TileRecord]
    pending_queue: deque[int]
    canvas: np.ndarray
    coverage: np.ndarray
    status: JobStatus = JobStatus.RUNNING
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    completed_tiles: int = 0
    requeued_tiles: int = 0
    worker_tile_counts: dict[str, int] = field(default_factory=dict)
    worker_compute_ms: dict[str, float] = field(default_factory=dict)
    compute_ms_list: list[float] = field(default_factory=list)
    net_latency_ms_list: list[float] = field(default_factory=list)
    fault_events: list[dict[str, Any]] = field(default_factory=list)
    output_info: dict[str, Any] | None = None
    assembling: bool = False
    # Static pre-assignment map if scheduling_mode == 'static'
    static_queues: dict[str, deque[int]] = field(default_factory=dict)

    @property
    def total_tiles(self) -> int:
        return len(self.tiles)

    @property
    def elapsed_sec(self) -> float:
        end = self.completed_at if self.completed_at is not None else time.time()
        return max(0.001, end - self.started_at)

    def summary(self) -> dict[str, Any]:
        elapsed = self.elapsed_sec
        avg_compute = float(np.mean(self.compute_ms_list)) if self.compute_ms_list else 0.0
        avg_lat = float(np.mean(self.net_latency_ms_list)) if self.net_latency_ms_list else 0.0
        p95_lat = (
            float(np.percentile(self.net_latency_ms_list, 95))
            if self.net_latency_ms_list
            else 0.0
        )
        progress = (self.completed_tiles / self.total_tiles * 100.0) if self.total_tiles else 0.0
        return {
            "job_id": self.job_id,
            "tag": self.tag,
            "scene_id": self.scene_id,
            "scene_name": self.scene_config.get("name", self.scene_id),
            "engine": self.scene_config.get("engine", "raytracing_3d"),
            "width": self.width,
            "height": self.height,
            "tile_size": self.tile_size,
            "samples_per_pixel": self.scene_config.get("samples_per_pixel", 1),
            "scheduling_mode": self.scheduling_mode,
            "allowed_workers": sorted(self.allowed_workers) if self.allowed_workers else None,
            "status": self.status.value,
            "total_tiles": self.total_tiles,
            "completed_tiles": self.completed_tiles,
            "requeued_tiles": self.requeued_tiles,
            "progress_pct": round(progress, 2),
            "elapsed_sec": round(elapsed, 3),
            "throughput_tps": round(self.completed_tiles / elapsed, 2),
            "throughput_mpix_s": round(
                (self.completed_tiles * self.tile_size * self.tile_size / 1e6) / elapsed, 3
            ),
            "avg_compute_ms": round(avg_compute, 2),
            "avg_network_latency_ms": round(avg_lat, 2),
            "p95_network_latency_ms": round(p95_lat, 2),
            "worker_tile_counts": dict(self.worker_tile_counts),
            "fault_events": list(self.fault_events),
            "output_info": self.output_info,
        }


class ConnectionManager:
    """Manages active WebSocket dashboard subscribers."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


class MasterCoordinator:
    """Core orchestrator holding cluster workers, jobs, fault monitor, and telemetry."""

    def __init__(self, heartbeat_timeout_sec: float = HEARTBEAT_TIMEOUT_SEC) -> None:
        ensure_directories()
        self.storage = SharedStorageManager()
        self.ws_manager = ConnectionManager()
        self.heartbeat_timeout_sec = heartbeat_timeout_sec

        self.workers: dict[str, WorkerRecord] = {}
        self.jobs: dict[str, RenderJobState] = {}
        self.job_order: list[str] = []
        self._color_counter = 0
        self._lock = asyncio.Lock()

        # Rolling window of completion timestamps for real-time tiles/sec chart
        self._recent_completions: deque[float] = deque(maxlen=4000)
        self._recent_latencies: deque[float] = deque(maxlen=200)
        self.telemetry_history: deque[dict[str, Any]] = deque(maxlen=120)

        # Locally spawned worker processes (when spawned via /api/chaos/spawn)
        self._spawned_procs: list[subprocess.Popen[Any]] = []
        self._spawn_counter = 100

    def _next_color(self, worker_id: str) -> str:
        # Deterministic color if worker_id ends with an integer index (e.g., worker-1)
        digits = "".join(ch for ch in worker_id if ch.isdigit())
        if digits:
            idx = (int(digits) - 1) % len(WORKER_COLORS)
            return WORKER_COLORS[idx]
        col = WORKER_COLORS[self._color_counter % len(WORKER_COLORS)]
        self._color_counter += 1
        return col

    def alive_workers(self) -> list[WorkerRecord]:
        return [w for w in self.workers.values() if w.status == WorkerStatus.ALIVE]

    # ------------------------------------------------------------------
    # Worker Registration & Heartbeat
    # ------------------------------------------------------------------
    async def register_worker(self, req: WorkerRegisterRequest) -> WorkerRecord:
        async with self._lock:
            existing = self.workers.get(req.worker_id)
            color = existing.color if existing else self._next_color(req.worker_id)
            rec = WorkerRecord(
                worker_id=req.worker_id,
                hostname=req.hostname,
                color=color,
                pid=req.pid,
                cpu_cores=req.cpu_cores,
                threads=req.threads,
                control_url=req.control_url,
                status=WorkerStatus.ALIVE,
                last_heartbeat=time.time(),
            )
            self.workers[req.worker_id] = rec
            PROM_WORKERS_ACTIVE.set(len(self.alive_workers()))

        await self.ws_manager.broadcast(
            {"type": "worker_registered", "worker": rec.to_dict()}
        )
        return rec

    async def record_heartbeat(self, req: WorkerHeartbeatRequest) -> dict[str, Any]:
        async with self._lock:
            rec = self.workers.get(req.worker_id)
            if rec is None:
                rec = WorkerRecord(
                    worker_id=req.worker_id,
                    hostname="unknown",
                    color=self._next_color(req.worker_id),
                )
                self.workers[req.worker_id] = rec

            was_dead = rec.status == WorkerStatus.DEAD
            rec.status = WorkerStatus.ALIVE
            rec.last_heartbeat = time.time()
            rec.cpu_percent = req.cpu_percent
            rec.memory_mb = req.memory_mb
            PROM_WORKER_CPU.labels(worker_id=req.worker_id).set(req.cpu_percent)
            PROM_WORKER_MEM.labels(worker_id=req.worker_id).set(req.memory_mb)
            PROM_WORKERS_ACTIVE.set(len(self.alive_workers()))

        if was_dead:
            await self.ws_manager.broadcast(
                {"type": "worker_registered", "worker": rec.to_dict()}
            )
        return {"ok": True, "server_time": time.time()}

    # ------------------------------------------------------------------
    # Job Lifecycle
    # ------------------------------------------------------------------
    async def start_job(self, req: RenderJobRequest) -> RenderJobState:
        scene_cfg = self.storage.load_scene(req.scene_id)
        if req.samples_per_pixel is not None:
            scene_cfg["samples_per_pixel"] = req.samples_per_pixel
        if req.max_bounces is not None:
            scene_cfg["max_bounces"] = req.max_bounces

        order = "scanline" if req.scheduling_mode == "static" else "spiral"
        raw_tiles = generate_tile_grid(req.width, req.height, req.tile_size, order=order)
        tile_map: dict[int, TileRecord] = {}
        pending: deque[int] = deque()
        for t in raw_tiles:
            tid = t["tile_id"]
            tile_map[tid] = TileRecord(
                tile_id=tid, x=t["x"], y=t["y"], w=t["w"], h=t["h"]
            )
            pending.append(tid)

        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        allowed = set(req.allowed_workers) if req.allowed_workers else None

        static_queues: dict[str, deque[int]] = {}
        if req.scheduling_mode == "static":
            elig = [
                w.worker_id
                for w in sorted(self.alive_workers(), key=lambda x: x.worker_id)
                if allowed is None or w.worker_id in allowed
            ]
            if elig:
                all_ids = list(pending)
                pending.clear()
                n_w = len(elig)
                base = len(all_ids) // n_w
                rem = len(all_ids) % n_w
                offset = 0
                for idx, wid in enumerate(elig):
                    cnt = base + (1 if idx < rem else 0)
                    static_queues[wid] = deque(all_ids[offset : offset + cnt])
                    offset += cnt

        job = RenderJobState(
            job_id=job_id,
            tag=req.tag,
            scene_id=req.scene_id,
            scene_config=scene_cfg,
            width=req.width,
            height=req.height,
            tile_size=req.tile_size,
            scheduling_mode=req.scheduling_mode,
            allowed_workers=allowed,
            tiles=tile_map,
            pending_queue=pending,
            canvas=np.zeros((req.height, req.width, 3), dtype=np.uint8),
            coverage=np.zeros((req.height, req.width), dtype=np.uint8),
            static_queues=static_queues,
        )

        async with self._lock:
            # Cancel any previous running job with the same tag
            for prev in self.jobs.values():
                if prev.tag == req.tag and prev.status == JobStatus.RUNNING:
                    prev.status = JobStatus.CANCELLED
                    prev.completed_at = time.time()
            self.jobs[job_id] = job
            self.job_order.append(job_id)

        await self.ws_manager.broadcast({"type": "job_started", "job": job.summary()})
        return job

    async def start_comparison_jobs(self, req: CompareJobRequest) -> dict[str, Any]:
        """Start Side-by-Side Comparison: 1 dedicated node vs N-1 parallel nodes simultaneously."""
        alive = sorted(self.alive_workers(), key=lambda w: w.worker_id)
        if len(alive) < 2:
            raise HTTPException(
                status_code=400,
                detail="Mode Komparasi Side-by-Side membutuhkan minimal 2 worker ALIVE.",
            )
        single_worker = [alive[0].worker_id]
        parallel_workers = [w.worker_id for w in alive[1:]]

        job_single = await self.start_job(
            RenderJobRequest(
                scene_id=req.scene_id,
                width=req.width,
                height=req.height,
                tile_size=req.tile_size,
                samples_per_pixel=req.samples_per_pixel,
                scheduling_mode="dynamic",
                allowed_workers=single_worker,
                tag="compare_1",
            )
        )
        job_parallel = await self.start_job(
            RenderJobRequest(
                scene_id=req.scene_id,
                width=req.width,
                height=req.height,
                tile_size=req.tile_size,
                samples_per_pixel=req.samples_per_pixel,
                scheduling_mode="dynamic",
                allowed_workers=parallel_workers,
                tag="compare_n",
            )
        )
        return {
            "single_job": job_single.summary(),
            "parallel_job": job_parallel.summary(),
            "single_workers": single_worker,
            "parallel_workers": parallel_workers,
        }

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        async with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
            if job.status == JobStatus.RUNNING:
                job.status = JobStatus.CANCELLED
                job.completed_at = time.time()
                summary = job.summary()
            else:
                summary = job.summary()
        await self.ws_manager.broadcast({"type": "job_cancelled", "job": summary})
        return summary

    # ------------------------------------------------------------------
    # Dynamic Task Pulling & Tile Submission (Task Leasing)
    # ------------------------------------------------------------------
    async def pull_task(self, worker_id: str) -> TileTaskResponse:
        assigned_event: dict[str, Any] | None = None
        recovered_event: dict[str, Any] | None = None

        async with self._lock:
            worker = self.workers.get(worker_id)
            if worker is None or worker.status != WorkerStatus.ALIVE:
                return TileTaskResponse(has_task=False)

            worker.last_heartbeat = time.time()

            # Find a running job that allows this worker and has pending tiles
            target_job: RenderJobState | None = None
            tile_id: int | None = None

            for jid in reversed(self.job_order):
                job = self.jobs[jid]
                if job.status != JobStatus.RUNNING:
                    continue
                if job.allowed_workers is not None and worker_id not in job.allowed_workers:
                    continue

                if job.scheduling_mode == "static" and worker_id in job.static_queues:
                    q = job.static_queues[worker_id]
                    if q:
                        tile_id = q.popleft()
                        target_job = job
                        break
                elif job.pending_queue:
                    tile_id = job.pending_queue.popleft()
                    target_job = job
                    break

            if target_job is None or tile_id is None:
                worker.active_job_id = None
                worker.active_tile_id = None
                return TileTaskResponse(has_task=False)

            tile = target_job.tiles[tile_id]
            now = time.time()
            tile.status = TileStatus.IN_PROGRESS
            tile.worker_id = worker_id
            tile.assigned_at = now

            worker.active_job_id = target_job.job_id
            worker.active_tile_id = tile_id

            # Measure recovery latency if this was a re-queued tile from a dead worker
            if tile.retry_count > 0 and tile.failed_at > 0:
                rec_sec = max(0.0, now - tile.failed_at)
                PROM_FAULT_RECOVERY_SEC.observe(rec_sec)
                ev = {
                    "event": "tile_recovered",
                    "tile_id": tile_id,
                    "new_worker_id": worker_id,
                    "retry_count": tile.retry_count,
                    "recovery_from_detection_sec": round(rec_sec, 3),
                    "timestamp": now,
                }
                target_job.fault_events.append(ev)
                recovered_event = {
                    "type": "tile_recovered",
                    "job_id": target_job.job_id,
                    "tag": target_job.tag,
                    "tile_id": tile_id,
                    "x": tile.x,
                    "y": tile.y,
                    "w": tile.w,
                    "h": tile.h,
                    "worker_id": worker_id,
                    "color": worker.color,
                    "recovery_sec": round(rec_sec, 3),
                }

            assigned_event = {
                "type": "tile_assigned",
                "job_id": target_job.job_id,
                "tag": target_job.tag,
                "tile_id": tile_id,
                "x": tile.x,
                "y": tile.y,
                "w": tile.w,
                "h": tile.h,
                "worker_id": worker_id,
                "color": worker.color,
                "retry_count": tile.retry_count,
            }

            resp = TileTaskResponse(
                has_task=True,
                job_id=target_job.job_id,
                tile_id=tile_id,
                x=tile.x,
                y=tile.y,
                w=tile.w,
                h=tile.h,
                width=target_job.width,
                height=target_job.height,
                scene_id=target_job.scene_id,
                scene_config=target_job.scene_config,
                assigned_timestamp=now,
                retry_count=tile.retry_count,
            )

        if recovered_event:
            await self.ws_manager.broadcast(recovered_event)
        if assigned_event:
            await self.ws_manager.broadcast(assigned_event)
        return resp

    async def submit_tile(self, req: TileSubmitRequest) -> dict[str, Any]:
        recv_ts = time.time()

        # Decode PNG bytes outside lock
        raw_png = base64.b64decode(req.rgb_png_b64)
        img = Image.open(io.BytesIO(raw_png)).convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)

        job_completed_summary: dict[str, Any] | None = None
        tile_event: dict[str, Any] | None = None

        async with self._lock:
            job = self.jobs.get(req.job_id)
            if job is None or job.status != JobStatus.RUNNING:
                return {"accepted": False, "reason": "job_not_running"}

            tile = job.tiles.get(req.tile_id)
            if tile is None:
                return {"accepted": False, "reason": "unknown_tile"}

            # Guard against duplicate late submissions from a zombie/restarted worker
            if tile.status == TileStatus.COMPLETED:
                return {"accepted": False, "reason": "already_completed"}

            roundtrip_ms = max(0.0, (recv_ts - req.assigned_timestamp) * 1000.0)
            net_latency_ms = max(0.0, roundtrip_ms - req.compute_ms)

            tile.status = TileStatus.COMPLETED
            tile.worker_id = req.worker_id
            tile.completed_at = recv_ts
            tile.compute_ms = req.compute_ms
            tile.network_latency_ms = net_latency_ms
            tile.checkpoint_path = req.checkpoint_path

            job.canvas[req.y : req.y + req.h, req.x : req.x + req.w, :] = rgb[: req.h, : req.w, :]
            job.coverage[req.y : req.y + req.h, req.x : req.x + req.w] = 1
            job.completed_tiles += 1
            job.compute_ms_list.append(req.compute_ms)
            job.net_latency_ms_list.append(net_latency_ms)
            job.worker_tile_counts[req.worker_id] = (
                job.worker_tile_counts.get(req.worker_id, 0) + 1
            )
            job.worker_compute_ms[req.worker_id] = (
                job.worker_compute_ms.get(req.worker_id, 0.0) + req.compute_ms
            )

            worker = self.workers.get(req.worker_id)
            color = "#38bdf8"
            if worker is not None:
                worker.tiles_completed += 1
                worker.total_compute_ms += req.compute_ms
                worker.last_heartbeat = recv_ts
                worker.active_tile_id = None
                worker.active_job_id = None
                color = worker.color

            # Update Prometheus metrics
            PROM_TILES_COMPLETED.labels(worker_id=req.worker_id, scene_id=job.scene_id).inc()
            PROM_TILE_COMPUTE_SEC.observe(req.compute_ms / 1000.0)
            PROM_TILE_NET_LATENCY_MS.observe(net_latency_ms)
            self._recent_completions.append(recv_ts)
            self._recent_latencies.append(net_latency_ms)

            progress_pct = (job.completed_tiles / job.total_tiles) * 100.0
            elapsed = job.elapsed_sec
            tile_event = {
                "type": "tile_completed",
                "job_id": job.job_id,
                "tag": job.tag,
                "tile_id": req.tile_id,
                "x": req.x,
                "y": req.y,
                "w": req.w,
                "h": req.h,
                "worker_id": req.worker_id,
                "color": color,
                "compute_ms": round(req.compute_ms, 2),
                "network_latency_ms": round(net_latency_ms, 2),
                "rgb_png_b64": req.rgb_png_b64,
                "completed_tiles": job.completed_tiles,
                "total_tiles": job.total_tiles,
                "progress_pct": round(progress_pct, 2),
                "elapsed_sec": round(elapsed, 3),
                "throughput_tps": round(job.completed_tiles / elapsed, 2),
                "requeued_tiles": job.requeued_tiles,
            }

            is_finished = (job.completed_tiles >= job.total_tiles) and (not job.assembling)
            if is_finished:
                job.assembling = True
                job.completed_at = recv_ts
                canvas_copy = job.canvas.copy()
                coverage_sum = int(job.coverage.sum())
                total_pix = job.width * job.height
                integrity_pct = round((coverage_sum / total_pix) * 100.0, 4)

        if tile_event:
            await self.ws_manager.broadcast(tile_event)

        # Persist final assembled 4K PNG outside lock so other requests don't stall
        if is_finished:
            fname = f"cluster_{job.scene_id}_{job.width}x{job.height}_{job.job_id[-6:]}.png"
            out_info = await asyncio.to_thread(
                self.storage.save_canvas_png, canvas_copy, fname, True
            )
            out_info["integrity_pct"] = integrity_pct
            out_info["output_url"] = f"/outputs/{out_info['output_filename']}"
            if out_info.get("preview_filename"):
                out_info["preview_url"] = f"/outputs/{out_info['preview_filename']}"
            async with self._lock:
                job.output_info = out_info
                job.status = JobStatus.COMPLETED
                job_completed_summary = job.summary()

            await self.ws_manager.broadcast(
                {"type": "job_completed", "job": job_completed_summary}
            )

        return {"accepted": True, "network_latency_ms": round(net_latency_ms, 3)}

    # ------------------------------------------------------------------
    # Heartbeat & Fault Recovery Monitor Loop
    # ------------------------------------------------------------------
    async def heartbeat_monitor_loop(self) -> None:
        """Continuously detect timed-out workers and re-queue their IN_PROGRESS tiles."""
        while True:
            await asyncio.sleep(HEARTBEAT_CHECK_PERIOD_SEC)
            now = time.time()
            dead_events: list[dict[str, Any]] = []

            async with self._lock:
                for w in self.workers.values():
                    if w.status != WorkerStatus.ALIVE:
                        continue
                    if (now - w.last_heartbeat) > self.heartbeat_timeout_sec:
                        w.status = WorkerStatus.DEAD
                        w.dead_detected_at = now
                        w.cpu_percent = 0.0
                        w.active_tile_id = None
                        w.active_job_id = None

                        PROM_WORKERS_DEAD.inc()
                        PROM_WORKER_CPU.labels(worker_id=w.worker_id).set(0.0)

                        detection_latency = (
                            round(now - w.kill_triggered_at, 3)
                            if w.kill_triggered_at is not None
                            else round(now - w.last_heartbeat, 3)
                        )

                        requeued_by_job: list[dict[str, Any]] = []
                        for job in self.jobs.values():
                            if job.status != JobStatus.RUNNING:
                                continue
                            # Re-queue all IN_PROGRESS tiles owned by the dead worker
                            requeued_tiles_info: list[dict[str, Any]] = []
                            for tile in job.tiles.values():
                                if (
                                    tile.status == TileStatus.IN_PROGRESS
                                    and tile.worker_id == w.worker_id
                                ):
                                    tile.status = TileStatus.PENDING
                                    tile.worker_id = None
                                    tile.retry_count += 1
                                    tile.failed_at = now
                                    # High-priority re-queue at front of pending queue
                                    job.pending_queue.appendleft(tile.tile_id)
                                    job.requeued_tiles += 1
                                    PROM_TILES_REQUEUED.inc()
                                    requeued_tiles_info.append(
                                        {
                                            "tile_id": tile.tile_id,
                                            "x": tile.x,
                                            "y": tile.y,
                                            "w": tile.w,
                                            "h": tile.h,
                                        }
                                    )

                            # Also rescue static queue items if static mode was used
                            if w.worker_id in job.static_queues and job.static_queues[w.worker_id]:
                                while job.static_queues[w.worker_id]:
                                    tid = job.static_queues[w.worker_id].popleft()
                                    job.pending_queue.appendleft(tid)

                            if requeued_tiles_info:
                                ev = {
                                    "event": "worker_dead",
                                    "worker_id": w.worker_id,
                                    "detection_sec": detection_latency,
                                    "requeued_count": len(requeued_tiles_info),
                                    "progress_pct_at_failure": round(
                                        (job.completed_tiles / job.total_tiles) * 100.0, 2
                                    ),
                                    "timestamp": now,
                                }
                                job.fault_events.append(ev)
                                requeued_by_job.append(
                                    {
                                        "job_id": job.job_id,
                                        "tag": job.tag,
                                        "tiles": requeued_tiles_info,
                                    }
                                )

                        dead_events.append(
                            {
                                "type": "worker_dead",
                                "worker_id": w.worker_id,
                                "detection_sec": detection_latency,
                                "requeued_by_job": requeued_by_job,
                                "worker": w.to_dict(),
                            }
                        )

                PROM_WORKERS_ACTIVE.set(len(self.alive_workers()))

            for ev in dead_events:
                await self.ws_manager.broadcast(ev)

    async def telemetry_loop(self) -> None:
        """Broadcast live 1-second telemetry snapshots to dashboard charts & Prometheus."""
        while True:
            await asyncio.sleep(1.0)
            now = time.time()
            # Compute rolling 2-second throughput (tiles/sec)
            while self._recent_completions and (now - self._recent_completions[0]) > 2.0:
                self._recent_completions.popleft()
            tps = len(self._recent_completions) / 2.0
            PROM_THROUGHPUT_TPS.set(tps)

            avg_lat = (
                float(np.mean(self._recent_latencies)) if self._recent_latencies else 0.0
            )
            async with self._lock:
                workers_snap = [w.to_dict() for w in sorted(self.workers.values(), key=lambda x: x.worker_id)]
                alive_cnt = sum(1 for w in self.workers.values() if w.status == WorkerStatus.ALIVE)
                avg_cpu = (
                    float(
                        np.mean(
                            [w.cpu_percent for w in self.workers.values() if w.status == WorkerStatus.ALIVE]
                        )
                    )
                    if alive_cnt > 0
                    else 0.0
                )

            point = {
                "ts": time.strftime("%H:%M:%S"),
                "epoch": now,
                "throughput_tps": round(tps, 2),
                "avg_latency_ms": round(avg_lat, 2),
                "alive_workers": alive_cnt,
                "avg_cpu_percent": round(avg_cpu, 1),
                "workers": workers_snap,
            }
            self.telemetry_history.append(point)
            await self.ws_manager.broadcast({"type": "telemetry", "data": point})

    # ------------------------------------------------------------------
    # Chaos Control: Real Kill-Node & Local Worker Spawning
    # ------------------------------------------------------------------
    async def kill_worker(self, worker_id: str) -> ChaosKillResponse:
        """Simulate sudden catastrophic node crash (SIGKILL / os._exit(137))."""
        async with self._lock:
            w = self.workers.get(worker_id)
            if w is None:
                raise HTTPException(status_code=404, detail=f"Worker '{worker_id}' not found")
            w.kill_triggered_at = time.time()
            control_url = w.control_url
            pid = w.pid

        method = "none"
        killed = False

        # Method 1: Trigger hard crash (os._exit(137)) via worker's chaos hook (works in Docker & LAN)
        if control_url:
            try:
                async with httpx.AsyncClient(timeout=1.5) as client:
                    await client.post(f"{control_url.rstrip('/')}/crash")
                killed = True
                method = "remote_sigkill_hook"
            except Exception:
                # Expected: worker calls os._exit(137) immediately, closing the socket!
                killed = True
                method = "remote_sigkill_hook"

        # Method 2: Direct local OS process kill fallback (Windows/Linux local cluster)
        if not killed and pid is not None:
            try:
                proc = psutil.Process(pid)
                proc.kill()
                killed = True
                method = "local_os_kill"
            except psutil.NoSuchProcess:
                killed = True
                method = "already_terminated"
            except Exception:
                try:
                    os.kill(pid, signal.SIGTERM)
                    killed = True
                    method = "os_sigterm"
                except Exception:
                    pass

        await self.ws_manager.broadcast(
            {
                "type": "chaos_kill_triggered",
                "worker_id": worker_id,
                "method": method,
                "timestamp": time.time(),
            }
        )
        return ChaosKillResponse(
            worker_id=worker_id,
            status="kill_signal_sent" if killed else "heartbeat_timeout_pending",
            method=method,
            message=(
                f"Node {worker_id} diputus paksa ({method}). "
                f"Master akan mendeteksi timeout dalam ~{self.heartbeat_timeout_sec:.1f}s dan melakukan re-queue otomatis."
            ),
        )

    async def spawn_local_worker(self, threads: int = 2) -> dict[str, Any]:
        """Spawn a new local worker process (convenience for live Windows demo)."""
        self._spawn_counter += 1
        worker_id = f"worker-{self._spawn_counter}"
        master_url = f"http://127.0.0.1:{MASTER_PORT}"
        env = os.environ.copy()
        env["NUMBA_NUM_THREADS"] = str(threads)
        cmd = [
            sys.executable,
            "-m",
            "src.cluster.worker",
            "--master-url",
            master_url,
            "--worker-id",
            worker_id,
            "--threads",
            str(threads),
        ]
        proc = subprocess.Popen(cmd, env=env)
        self._spawned_procs.append(proc)
        return {"worker_id": worker_id, "pid": proc.pid, "threads": threads}

    def snapshot(self) -> dict[str, Any]:
        recent_jobs = [self.jobs[jid].summary() for jid in reversed(self.job_order[-10:])]
        return {
            "master_port": MASTER_PORT,
            "heartbeat_timeout_sec": self.heartbeat_timeout_sec,
            "scenes": self.storage.list_scenes(),
            "workers": [
                w.to_dict() for w in sorted(self.workers.values(), key=lambda x: x.worker_id)
            ],
            "jobs": recent_jobs,
            "telemetry_history": list(self.telemetry_history)[-40:],
            "prometheus_url": "/metrics",
        }


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------
coordinator = MasterCoordinator()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_directories()
    hb_task = asyncio.create_task(coordinator.heartbeat_monitor_loop())
    tel_task = asyncio.create_task(coordinator.telemetry_loop())
    try:
        yield
    finally:
        hb_task.cancel()
        tel_task.cancel()
        for proc in coordinator._spawned_procs:
            if proc.poll() is None:
                proc.terminate()


app = FastAPI(
    title="Distributed 3D Ray Tracing & Fractal Render Farm — Master Coordinator",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Static assets & rendered outputs
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
ensure_directories()
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/")
async def serve_dashboard() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "alive_workers": len(coordinator.alive_workers()),
        "total_workers": len(coordinator.workers),
    }


@app.get("/api/scenes")
async def list_scenes() -> list[dict[str, Any]]:
    return coordinator.storage.list_scenes()


@app.get("/api/cluster/status")
async def cluster_status() -> dict[str, Any]:
    return coordinator.snapshot()


@app.post("/api/workers/register")
async def api_register_worker(req: WorkerRegisterRequest) -> dict[str, Any]:
    rec = await coordinator.register_worker(req)
    return {"ok": True, "worker": rec.to_dict()}


@app.post("/api/workers/heartbeat")
async def api_worker_heartbeat(req: WorkerHeartbeatRequest) -> dict[str, Any]:
    return await coordinator.record_heartbeat(req)


@app.post("/api/tasks/pull", response_model=TileTaskResponse)
async def api_pull_task(worker_id: str) -> TileTaskResponse:
    return await coordinator.pull_task(worker_id)


@app.post("/api/tasks/submit")
async def api_submit_tile(req: TileSubmitRequest) -> dict[str, Any]:
    return await coordinator.submit_tile(req)


@app.post("/api/jobs/start")
async def api_start_job(req: RenderJobRequest) -> dict[str, Any]:
    if len(coordinator.alive_workers()) == 0:
        raise HTTPException(
            status_code=400,
            detail="Belum ada Worker Node yang aktif (ALIVE). Jalankan minimal 1 worker terlebih dahulu.",
        )
    job = await coordinator.start_job(req)
    return job.summary()


@app.post("/api/jobs/compare")
async def api_start_compare(req: CompareJobRequest) -> dict[str, Any]:
    return await coordinator.start_comparison_jobs(req)


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel_job(job_id: str) -> dict[str, Any]:
    return await coordinator.cancel_job(job_id)


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str) -> dict[str, Any]:
    job = coordinator.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job.summary()


@app.post("/api/chaos/kill/{worker_id}", response_model=ChaosKillResponse)
async def api_kill_worker(worker_id: str) -> ChaosKillResponse:
    return await coordinator.kill_worker(worker_id)


@app.post("/api/chaos/spawn")
async def api_spawn_worker(threads: int = 2) -> dict[str, Any]:
    return await coordinator.spawn_local_worker(threads=threads)


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await coordinator.ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "snapshot", "data": coordinator.snapshot()})
        while True:
            # Keep connection alive; accept optional client pings
            await ws.receive_text()
    except WebSocketDisconnect:
        coordinator.ws_manager.disconnect(ws)
    except Exception:
        coordinator.ws_manager.disconnect(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.cluster.master:app",
        host=MASTER_HOST,
        port=MASTER_PORT,
        log_level="info",
    )
