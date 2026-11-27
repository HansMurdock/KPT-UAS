"""Mode 1 — Pure HPC MPI Render Farm Benchmark Engine (mpi4py + Numba).

Implements distributed 4096x4096 matrix rendering using MPI:
- Rank 0: Master / Coordinator (Dynamic Tile Queue or Static Block Distribution)
- Ranks 1..P: Parallel Compute Workers (Numba @njit LLVM-compiled Ray Tracing / Fractal)
- Size == 1: Exact Sequential Baseline (T_seq)

Usage examples:
  # Sequential baseline (1 node, 1 thread):
  NUMBA_NUM_THREADS=1 mpiexec -n 1 .venv/Scripts/python.exe -m src.mpi_engine.mpi_render --scene raytrace_studio --width 4096 --height 4096 --tile-size 128

  # Distributed parallel (1 Master + 8 Workers = 9 MPI ranks):
  NUMBA_NUM_THREADS=1 mpiexec -n 9 .venv/Scripts/python.exe -m src.mpi_engine.mpi_render --scene raytrace_studio --width 4096 --height 4096 --tile-size 128 --save-image
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
from mpi4py import MPI

from src.common.storage import SharedStorageManager
from src.kernel.dispatcher import generate_tile_grid, render_tile, warmup_kernel

# MPI message tags
TAG_TASK = 10
TAG_RESULT_META = 20
TAG_RESULT_BUF = 21
TAG_STOP = 99


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HPC MPI Distributed 3D Ray Tracing & Fractal Render Engine"
    )
    parser.add_argument("--scene", type=str, default="raytrace_studio", help="Scene JSON ID")
    parser.add_argument("--width", type=int, default=4096, help="Matrix width in pixels")
    parser.add_argument("--height", type=int, default=4096, help="Matrix height in pixels")
    parser.add_argument("--tile-size", type=int, default=128, help="Tile size (e.g., 32, 128, 512)")
    parser.add_argument("--spp", type=int, default=None, help="Override samples per pixel")
    parser.add_argument("--max-bounces", type=int, default=None, help="Override max bounces")
    parser.add_argument(
        "--scheduling",
        type=str,
        choices=["dynamic", "static"],
        default="dynamic",
        help="Task scheduling algorithm",
    )
    parser.add_argument(
        "--order",
        type=str,
        choices=["spiral", "scanline"],
        default="spiral",
        help="Tile ordering strategy",
    )
    parser.add_argument(
        "--save-image",
        action="store_true",
        help="Assemble and save rendered PNG to shared storage",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Optional PNG filename in storage/outputs/",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default=None,
        help="Optional JSON file path to write benchmark metrics",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress prints (print only final JSON summary)",
    )
    return parser.parse_args()


def run_sequential(
    scene_cfg: dict[str, Any],
    width: int,
    height: int,
    tile_size: int,
    order: str,
    save_image: bool,
    output_name: str | None,
) -> dict[str, Any]:
    """Single-process sequential execution baseline (P = 1)."""
    tiles = generate_tile_grid(width, height, tile_size, order=order)
    canvas = np.empty((height, width, 3), dtype=np.uint8) if save_image else None

    tile_compute_ms: list[float] = []
    t0 = MPI.Wtime()
    for tile in tiles:
        x, y, w, h = tile["x"], tile["y"], tile["w"], tile["h"]
        tc0 = MPI.Wtime()
        rgb = render_tile(scene_cfg, x, y, w, h, width, height)
        tc1 = MPI.Wtime()
        tile_compute_ms.append((tc1 - tc0) * 1000.0)
        if canvas is not None:
            canvas[y : y + h, x : x + w, :] = rgb
    t1 = MPI.Wtime()

    total_sec = t1 - t0
    total_tiles = len(tiles)
    total_pixels = width * height
    total_bytes = total_pixels * 3

    saved_info = None
    if save_image and canvas is not None:
        storage = SharedStorageManager()
        fname = output_name or f"mpi_seq_{scene_cfg['id']}_{width}x{height}.png"
        saved_info = storage.save_canvas_png(canvas, fname)

    return {
        "mode": "mpi_sequential",
        "protocol": "MPI (Sequential Baseline)",
        "scheduling": "sequential",
        "scene_id": scene_cfg["id"],
        "engine": scene_cfg.get("engine"),
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "tile_size": tile_size,
        "total_tiles": total_tiles,
        "samples_per_pixel": scene_cfg.get("samples_per_pixel", 1),
        "mpi_ranks": 1,
        "worker_nodes": 1,
        "numba_threads_per_worker": int(os.getenv("NUMBA_NUM_THREADS", "1")),
        "total_time_sec": round(total_sec, 6),
        "throughput_tiles_per_sec": round(total_tiles / max(total_sec, 1e-9), 4),
        "throughput_mpixels_per_sec": round((total_pixels / 1e6) / max(total_sec, 1e-9), 4),
        "avg_tile_compute_ms": round(float(np.mean(tile_compute_ms)), 4),
        "min_tile_compute_ms": round(float(np.min(tile_compute_ms)), 4),
        "max_tile_compute_ms": round(float(np.max(tile_compute_ms)), 4),
        "std_tile_compute_ms": round(float(np.std(tile_compute_ms)), 4),
        "avg_comm_latency_ms": 0.0,
        "p95_comm_latency_ms": 0.0,
        "total_comm_overhead_sec": 0.0,
        "comm_overhead_pct": 0.0,
        "total_payload_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "load_imbalance_pct": 0.0,
        "worker_stats": {
            "rank_0": {
                "tiles_completed": total_tiles,
                "compute_sec": round(total_sec, 6),
            }
        },
        "saved_image": saved_info,
    }


def run_master_dynamic(
    comm: MPI.Comm,
    scene_cfg: dict[str, Any],
    width: int,
    height: int,
    tile_size: int,
    order: str,
    save_image: bool,
    output_name: str | None,
) -> dict[str, Any]:
    """Rank 0 Coordinator using Dynamic Master-Worker Work Queue."""
    size = comm.Get_size()
    num_workers = size - 1
    tiles = generate_tile_grid(width, height, tile_size, order=order)
    total_tiles = len(tiles)
    canvas = np.empty((height, width, 3), dtype=np.uint8) if save_image else None

    next_idx = 0
    completed = 0
    active_workers = 0

    dispatch_times: dict[int, float] = {}
    tile_compute_ms: list[float] = []
    comm_latencies_ms: list[float] = []
    worker_tiles: dict[int, int] = {r: 0 for r in range(1, size)}
    worker_compute_sec: dict[int, float] = {r: 0.0 for r in range(1, size)}

    comm.Barrier()
    t_start = MPI.Wtime()

    # Initial seed: send 1 tile to each worker
    for worker_rank in range(1, size):
        if next_idx < total_tiles:
            tile = tiles[next_idx]
            dispatch_times[tile["tile_id"]] = MPI.Wtime()
            comm.send(tile, dest=worker_rank, tag=TAG_TASK)
            next_idx += 1
            active_workers += 1
        else:
            comm.send(None, dest=worker_rank, tag=TAG_STOP)

    status = MPI.Status()
    while active_workers > 0:
        meta = comm.recv(source=MPI.ANY_SOURCE, tag=TAG_RESULT_META, status=status)
        src = status.Get_source()
        tid, x, y, w, h, compute_sec = meta

        # Receive contiguous raw uint8 RGB pixel buffer (zero-copy MPI Recv)
        buf = np.empty((h, w, 3), dtype=np.uint8)
        comm.Recv([buf, MPI.UNSIGNED_CHAR], source=src, tag=TAG_RESULT_BUF)
        t_recv = MPI.Wtime()

        if canvas is not None:
            canvas[y : y + h, x : x + w, :] = buf

        roundtrip_sec = t_recv - dispatch_times.pop(tid, t_recv)
        comm_sec = max(0.0, roundtrip_sec - compute_sec)

        tile_compute_ms.append(compute_sec * 1000.0)
        comm_latencies_ms.append(comm_sec * 1000.0)
        worker_tiles[src] += 1
        worker_compute_sec[src] += compute_sec
        completed += 1

        # Immediately dispatch next tile to keep worker busy (dynamic load balancing)
        if next_idx < total_tiles:
            tile = tiles[next_idx]
            dispatch_times[tile["tile_id"]] = MPI.Wtime()
            comm.send(tile, dest=src, tag=TAG_TASK)
            next_idx += 1
        else:
            comm.send(None, dest=src, tag=TAG_STOP)
            active_workers -= 1

    comm.Barrier()
    t_end = MPI.Wtime()
    total_sec = t_end - t_start

    total_pixels = width * height
    total_bytes = total_pixels * 3
    w_times = [worker_compute_sec[r] for r in range(1, size)]
    mean_w_time = float(np.mean(w_times)) if w_times else 0.0
    max_w_time = float(np.max(w_times)) if w_times else 0.0
    load_imbalance_pct = (
        ((max_w_time - mean_w_time) / mean_w_time) * 100.0 if mean_w_time > 1e-9 else 0.0
    )

    avg_comm_ms = float(np.mean(comm_latencies_ms)) if comm_latencies_ms else 0.0
    p95_comm_ms = float(np.percentile(comm_latencies_ms, 95)) if comm_latencies_ms else 0.0
    total_comm_sec = float(np.sum(comm_latencies_ms)) / 1000.0
    sum_compute_sec = float(np.sum(w_times))
    comm_overhead_pct = (
        (total_comm_sec / (sum_compute_sec + total_comm_sec)) * 100.0
        if (sum_compute_sec + total_comm_sec) > 1e-9
        else 0.0
    )

    saved_info = None
    if save_image and canvas is not None:
        storage = SharedStorageManager()
        fname = output_name or f"mpi_p{num_workers}_{scene_cfg['id']}_{width}x{height}.png"
        saved_info = storage.save_canvas_png(canvas, fname)

    return {
        "mode": "mpi_dynamic",
        "protocol": "MPI (mpi4py Point-to-Point)",
        "scheduling": "dynamic",
        "scene_id": scene_cfg["id"],
        "engine": scene_cfg.get("engine"),
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "tile_size": tile_size,
        "total_tiles": total_tiles,
        "samples_per_pixel": scene_cfg.get("samples_per_pixel", 1),
        "mpi_ranks": size,
        "worker_nodes": num_workers,
        "numba_threads_per_worker": int(os.getenv("NUMBA_NUM_THREADS", "1")),
        "total_time_sec": round(total_sec, 6),
        "throughput_tiles_per_sec": round(total_tiles / max(total_sec, 1e-9), 4),
        "throughput_mpixels_per_sec": round((total_pixels / 1e6) / max(total_sec, 1e-9), 4),
        "avg_tile_compute_ms": round(float(np.mean(tile_compute_ms)), 4),
        "min_tile_compute_ms": round(float(np.min(tile_compute_ms)), 4),
        "max_tile_compute_ms": round(float(np.max(tile_compute_ms)), 4),
        "std_tile_compute_ms": round(float(np.std(tile_compute_ms)), 4),
        "avg_comm_latency_ms": round(avg_comm_ms, 4),
        "p95_comm_latency_ms": round(p95_comm_ms, 4),
        "total_comm_overhead_sec": round(total_comm_sec, 6),
        "comm_overhead_pct": round(comm_overhead_pct, 4),
        "total_payload_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "load_imbalance_pct": round(load_imbalance_pct, 4),
        "worker_stats": {
            f"rank_{r}": {
                "tiles_completed": worker_tiles[r],
                "compute_sec": round(worker_compute_sec[r], 6),
            }
            for r in range(1, size)
        },
        "saved_image": saved_info,
    }


def run_master_static(
    comm: MPI.Comm,
    scene_cfg: dict[str, Any],
    width: int,
    height: int,
    tile_size: int,
    save_image: bool,
    output_name: str | None,
) -> dict[str, Any]:
    """Rank 0 Coordinator using Static Contiguous Row-Block Partitioning (for comparison)."""
    size = comm.Get_size()
    num_workers = size - 1
    # Static partitioning uses scanline order so contiguous image strips map to each worker
    tiles = generate_tile_grid(width, height, tile_size, order="scanline")
    total_tiles = len(tiles)
    canvas = np.empty((height, width, 3), dtype=np.uint8) if save_image else None

    # Split contiguous tile chunks across workers
    chunks: list[list[dict[str, int]]] = []
    base = total_tiles // num_workers
    rem = total_tiles % num_workers
    offset = 0
    for i in range(num_workers):
        cnt = base + (1 if i < rem else 0)
        chunks.append(tiles[offset : offset + cnt])
        offset += cnt

    comm.Barrier()
    t_start = MPI.Wtime()

    dispatch_ts = MPI.Wtime()
    for i, worker_rank in enumerate(range(1, size)):
        comm.send(chunks[i], dest=worker_rank, tag=TAG_TASK)

    tile_compute_ms: list[float] = []
    comm_latencies_ms: list[float] = []
    worker_tiles: dict[int, int] = {r: 0 for r in range(1, size)}
    worker_compute_sec: dict[int, float] = {r: 0.0 for r in range(1, size)}

    status = MPI.Status()
    for _ in range(num_workers):
        summary = comm.recv(source=MPI.ANY_SOURCE, tag=TAG_RESULT_META, status=status)
        src = status.Get_source()
        batch_meta, batch_compute_sec, per_tile_ms = summary
        total_buf_bytes = sum(t["w"] * t["h"] * 3 for t in batch_meta)
        flat_buf = np.empty(total_buf_bytes, dtype=np.uint8)
        comm.Recv([flat_buf, MPI.UNSIGNED_CHAR], source=src, tag=TAG_RESULT_BUF)
        t_recv = MPI.Wtime()

        if canvas is not None:
            pos = 0
            for t in batch_meta:
                nbytes = t["w"] * t["h"] * 3
                rgb = flat_buf[pos : pos + nbytes].reshape((t["h"], t["w"], 3))
                canvas[t["y"] : t["y"] + t["h"], t["x"] : t["x"] + t["w"], :] = rgb
                pos += nbytes

        worker_tiles[src] = len(batch_meta)
        worker_compute_sec[src] = batch_compute_sec
        tile_compute_ms.extend(per_tile_ms)
        comm_batch_sec = max(0.0, (t_recv - dispatch_ts) - batch_compute_sec)
        if batch_meta:
            comm_latencies_ms.append((comm_batch_sec / len(batch_meta)) * 1000.0)

    comm.Barrier()
    t_end = MPI.Wtime()
    total_sec = t_end - t_start

    total_pixels = width * height
    total_bytes = total_pixels * 3
    w_times = [worker_compute_sec[r] for r in range(1, size)]
    mean_w_time = float(np.mean(w_times)) if w_times else 0.0
    max_w_time = float(np.max(w_times)) if w_times else 0.0
    load_imbalance_pct = (
        ((max_w_time - mean_w_time) / mean_w_time) * 100.0 if mean_w_time > 1e-9 else 0.0
    )

    saved_info = None
    if save_image and canvas is not None:
        storage = SharedStorageManager()
        fname = output_name or f"mpi_static_p{num_workers}_{scene_cfg['id']}_{width}x{height}.png"
        saved_info = storage.save_canvas_png(canvas, fname)

    return {
        "mode": "mpi_static",
        "protocol": "MPI (mpi4py Static Batch)",
        "scheduling": "static",
        "scene_id": scene_cfg["id"],
        "engine": scene_cfg.get("engine"),
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "tile_size": tile_size,
        "total_tiles": total_tiles,
        "samples_per_pixel": scene_cfg.get("samples_per_pixel", 1),
        "mpi_ranks": size,
        "worker_nodes": num_workers,
        "numba_threads_per_worker": int(os.getenv("NUMBA_NUM_THREADS", "1")),
        "total_time_sec": round(total_sec, 6),
        "throughput_tiles_per_sec": round(total_tiles / max(total_sec, 1e-9), 4),
        "throughput_mpixels_per_sec": round((total_pixels / 1e6) / max(total_sec, 1e-9), 4),
        "avg_tile_compute_ms": round(float(np.mean(tile_compute_ms)), 4),
        "min_tile_compute_ms": round(float(np.min(tile_compute_ms)), 4),
        "max_tile_compute_ms": round(float(np.max(tile_compute_ms)), 4),
        "std_tile_compute_ms": round(float(np.std(tile_compute_ms)), 4),
        "avg_comm_latency_ms": round(float(np.mean(comm_latencies_ms)), 4) if comm_latencies_ms else 0.0,
        "p95_comm_latency_ms": round(float(np.percentile(comm_latencies_ms, 95)), 4) if comm_latencies_ms else 0.0,
        "total_comm_overhead_sec": round(sum(comm_latencies_ms) / 1000.0, 6),
        "comm_overhead_pct": 0.0,
        "total_payload_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "load_imbalance_pct": round(load_imbalance_pct, 4),
        "worker_stats": {
            f"rank_{r}": {
                "tiles_completed": worker_tiles[r],
                "compute_sec": round(worker_compute_sec[r], 6),
            }
            for r in range(1, size)
        },
        "saved_image": saved_info,
    }


def run_worker_dynamic(comm: MPI.Comm, scene_cfg: dict[str, Any], width: int, height: int) -> None:
    """Worker rank loop for Dynamic Master-Worker MPI execution."""
    comm.Barrier()
    status = MPI.Status()
    while True:
        task = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == TAG_STOP or task is None:
            break
        tid = task["tile_id"]
        x, y, w, h = task["x"], task["y"], task["w"], task["h"]
        tc0 = MPI.Wtime()
        rgb = render_tile(scene_cfg, x, y, w, h, width, height)
        tc1 = MPI.Wtime()

        rgb_contig = np.ascontiguousarray(rgb, dtype=np.uint8)
        comm.send((tid, x, y, w, h, tc1 - tc0), dest=0, tag=TAG_RESULT_META)
        comm.Send([rgb_contig, MPI.UNSIGNED_CHAR], dest=0, tag=TAG_RESULT_BUF)
    comm.Barrier()


def run_worker_static(comm: MPI.Comm, scene_cfg: dict[str, Any], width: int, height: int) -> None:
    """Worker rank loop for Static Contiguous Batch MPI execution."""
    comm.Barrier()
    chunk: list[dict[str, int]] = comm.recv(source=0, tag=TAG_TASK)
    t0 = MPI.Wtime()
    buffers: list[np.ndarray] = []
    per_tile_ms: list[float] = []
    for tile in chunk:
        tc0 = MPI.Wtime()
        rgb = render_tile(scene_cfg, tile["x"], tile["y"], tile["w"], tile["h"], width, height)
        tc1 = MPI.Wtime()
        buffers.append(np.ascontiguousarray(rgb, dtype=np.uint8).ravel())
        per_tile_ms.append((tc1 - tc0) * 1000.0)
    t1 = MPI.Wtime()

    flat = np.concatenate(buffers) if buffers else np.empty(0, dtype=np.uint8)
    comm.send((chunk, t1 - t0, per_tile_ms), dest=0, tag=TAG_RESULT_META)
    comm.Send([flat, MPI.UNSIGNED_CHAR], dest=0, tag=TAG_RESULT_BUF)
    comm.Barrier()


def main() -> None:
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    scene_cfg: dict[str, Any] | None = None
    if rank == 0:
        storage = SharedStorageManager()
        scene_cfg = storage.load_scene(args.scene)
        if args.spp is not None:
            scene_cfg["samples_per_pixel"] = args.spp
        if args.max_bounces is not None:
            scene_cfg["max_bounces"] = args.max_bounces

    # Broadcast scene definition to all MPI ranks
    scene_cfg = comm.bcast(scene_cfg, root=0)
    assert scene_cfg is not None

    # Warm up Numba JIT on all worker ranks before timed barrier
    if size == 1 or rank > 0:
        warmup_kernel(scene_cfg)

    if size == 1:
        metrics = run_sequential(
            scene_cfg,
            args.width,
            args.height,
            args.tile_size,
            args.order,
            args.save_image,
            args.output_name,
        )
    elif rank == 0:
        if args.scheduling == "dynamic":
            metrics = run_master_dynamic(
                comm,
                scene_cfg,
                args.width,
                args.height,
                args.tile_size,
                args.order,
                args.save_image,
                args.output_name,
            )
        else:
            metrics = run_master_static(
                comm,
                scene_cfg,
                args.width,
                args.height,
                args.tile_size,
                args.save_image,
                args.output_name,
            )
    else:
        if args.scheduling == "dynamic":
            run_worker_dynamic(comm, scene_cfg, args.width, args.height)
        else:
            run_worker_static(comm, scene_cfg, args.width, args.height)
        return

    metrics["host"] = socket.gethostname()
    metrics["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    if args.metrics_out:
        out_path = Path(args.metrics_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

    if not args.quiet:
        print(
            f"[MPI {metrics['scheduling'].upper()}] scene={metrics['scene_id']} "
            f"{metrics['width']}x{metrics['height']} tile={metrics['tile_size']} "
            f"workers={metrics['worker_nodes']} time={metrics['total_time_sec']:.3f}s "
            f"throughput={metrics['throughput_tiles_per_sec']:.1f} tiles/s "
            f"avg_comm={metrics['avg_comm_latency_ms']:.3f}ms "
            f"imbalance={metrics['load_imbalance_pct']:.2f}%"
        )
    else:
        print(json.dumps(metrics))


if __name__ == "__main__":
    main()
