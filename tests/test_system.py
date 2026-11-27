"""Automated Unit & Integration Tests for the Distributed 3D Ray Tracing & Fractal Render Farm."""

from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.cluster.master import MasterCoordinator
from src.common.models import (
    RenderJobRequest,
    TileStatus,
    TileSubmitRequest,
    WorkerRegisterRequest,
    WorkerStatus,
)
from src.common.storage import SharedStorageManager
from src.kernel.dispatcher import generate_tile_grid, render_tile
from src.kernel.math4x4 import build_camera_matrices, mat4_mul, mat4_mul_dir, vec3_cross, vec3_dot


def test_math4x4_operations() -> None:
    assert abs(vec3_dot(1.0, 2.0, 3.0, 4.0, 5.0, 6.0) - 32.0) < 1e-9
    cx, cy, cz = vec3_cross(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert (cx, cy, cz) == (0.0, 0.0, 1.0)

    ident = np.eye(4, dtype=np.float64)
    a = np.arange(16, dtype=np.float64).reshape((4, 4))
    assert np.allclose(mat4_mul(a, ident), a)

    c2w, ray_m = build_camera_matrices([0, 0, 5], [0, 0, 0], [0, 1, 0], 60.0, 1.0)
    assert c2w.shape == (4, 4) and ray_m.shape == (4, 4)
    # Center ray (ndc=0,0) must point straight along -Z
    dx, dy, dz = mat4_mul_dir(ray_m, 0.0, 0.0, 1.0)
    assert abs(dx) < 1e-9 and abs(dy) < 1e-9 and dz < 0.0


def test_tile_grid_4096_exact_coverage() -> None:
    tiles = generate_tile_grid(4096, 4096, 128, order="spiral")
    assert len(tiles) == 1024
    total_area = sum(t["w"] * t["h"] for t in tiles)
    assert total_area == 4096 * 4096


def test_raytrace_tile_matches_full_frame() -> None:
    st = SharedStorageManager()
    sc = st.load_scene("raytrace_studio")
    sc["samples_per_pixel"] = 1
    full = render_tile(sc, 0, 0, 128, 128, 128, 128)
    q1 = render_tile(sc, 0, 0, 64, 64, 128, 128)
    q2 = render_tile(sc, 64, 0, 64, 64, 128, 128)
    q3 = render_tile(sc, 0, 64, 64, 64, 128, 128)
    q4 = render_tile(sc, 64, 64, 64, 64, 128, 128)
    assembled = np.block([[[q1], [q2]], [[q3], [q4]]])
    # Reassemble cleanly
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)
    canvas[0:64, 0:64] = q1
    canvas[0:64, 64:128] = q2
    canvas[64:128, 0:64] = q3
    canvas[64:128, 64:128] = q4
    assert np.array_equal(full, canvas)


def test_fractal_halo_convolution_is_seamless() -> None:
    """Verify 2-pixel halo convolution produces ZERO seam mismatch across tile boundaries."""
    st = SharedStorageManager()
    for sid in ("mandelbulb_3d", "mandelbrot_cosmic"):
        sc = st.load_scene(sid)
        full = render_tile(sc, 0, 0, 128, 128, 128, 128)
        canvas = np.zeros((128, 128, 3), dtype=np.uint8)
        for y in (0, 64):
            for x in (0, 64):
                canvas[y : y + 64, x : x + 64] = render_tile(sc, x, y, 64, 64, 128, 128)
        assert np.array_equal(full, canvas), f"Seam detected in {sid}!"


def test_shared_storage_checkpoint_and_assembly(tmp_path: Path) -> None:
    st = SharedStorageManager(
        checkpoints_dir=tmp_path / "ckpts",
        outputs_dir=tmp_path / "outs",
    )
    t0 = np.full((64, 64, 3), 120, dtype=np.uint8)
    t1 = np.full((64, 64, 3), 200, dtype=np.uint8)
    p0 = st.save_tile_checkpoint("test_job", 0, 0, 0, t0)
    assert np.array_equal(st.load_tile_checkpoint(p0), t0)

    info = st.assemble_from_tiles(
        "test_job",
        width=128,
        height=64,
        tiles=[(0, 0, 64, 64, t0), (64, 0, 64, 64, t1)],
    )
    assert info["integrity_pct"] == 100.0
    assert Path(info["output_path"]).exists()


def test_master_fault_recovery_requeue_logic() -> None:
    async def _run() -> None:
        master = MasterCoordinator(heartbeat_timeout_sec=0.3)
        await master.register_worker(WorkerRegisterRequest(worker_id="w-1", pid=1111))
        await master.register_worker(WorkerRegisterRequest(worker_id="w-2", pid=2222))

        job = await master.start_job(
            RenderJobRequest(
                scene_id="raytrace_studio",
                width=256,
                height=256,
                tile_size=128,
                samples_per_pixel=1,
            )
        )
        assert job.total_tiles == 4

        # Worker w-1 pulls tile 0 and then simulates dying (stops heartbeating)
        task = await master.pull_task("w-1")
        assert task.has_task and task.tile_id == 0
        assert job.tiles[0].status == TileStatus.IN_PROGRESS

        # Backdate w-1's heartbeat past timeout while keeping w-2 alive, then run monitor check
        master.workers["w-1"].last_heartbeat = time.time() - 5.0
        master.workers["w-2"].last_heartbeat = time.time() + 10.0
        monitor_task = asyncio.create_task(master.heartbeat_monitor_loop())
        await asyncio.sleep(0.7)
        monitor_task.cancel()

        assert master.workers["w-1"].status == WorkerStatus.DEAD
        assert job.tiles[0].status == TileStatus.PENDING
        assert job.tiles[0].retry_count == 1
        assert job.requeued_tiles == 1

        # Healthy worker w-2 immediately receives priority-requeued tile 0!
        task2 = await master.pull_task("w-2")
        assert task2.has_task and task2.tile_id == 0 and task2.retry_count == 1

        # Submit all 4 tiles via w-2 and confirm 100% integrity completion
        buf = io.BytesIO()
        Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        cur = task2
        while cur.has_task:
            await master.submit_tile(
                TileSubmitRequest(
                    job_id=job.job_id,
                    tile_id=cur.tile_id,
                    worker_id="w-2",
                    x=cur.x,
                    y=cur.y,
                    w=cur.w,
                    h=cur.h,
                    compute_ms=5.0,
                    assigned_timestamp=cur.assigned_timestamp,
                    worker_send_timestamp=time.time(),
                    rgb_png_b64=b64,
                )
            )
            cur = await master.pull_task("w-2")

        assert job.status.value == "COMPLETED"
        assert job.output_info is not None
        assert job.output_info["integrity_pct"] == 100.0

    asyncio.run(_run())
