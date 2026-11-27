"""Mode 2 — Independent Distributed Worker Node.

Implements Component #2 (Worker Node):
- Registers with Master Coordinator
- Sends periodic 1-second heartbeats with live CPU% & RAM usage (psutil)
- Pulls dynamic tile tasks via REST, executes Numba-accelerated 3D Ray Tracing / Fractal kernels
- Persists completed tile checkpoints to Shared Storage
- Exposes a tiny local chaos control endpoint (`POST /crash`) that triggers immediate `os._exit(137)`
  to simulate authentic sudden container/node failure (`docker kill` / SIGKILL).
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpx
import psutil
from PIL import Image

from src.common.config import HEARTBEAT_INTERVAL_SEC, MASTER_URL
from src.common.storage import SharedStorageManager
from src.kernel.dispatcher import render_tile, warmup_kernel


def _start_chaos_control_server(host: str, port: int) -> tuple[HTTPServer, str]:
    """Start a tiny HTTP control endpoint allowing Master Chaos Control to hard-kill this node."""

    class ChaosHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/crash":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"crashing"}')
                # Immediate ungraceful process death (exact equivalent of SIGKILL / docker kill)
                threading.Timer(0.02, lambda: os._exit(137)).start()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep worker logs clean

    server = HTTPServer((host, port), ChaosHandler)
    actual_port = server.server_address[1]
    advertise_host = os.getenv("RENDERFARM_WORKER_ADVERTISE_HOST")
    if not advertise_host:
        advertise_host = "127.0.0.1" if host in ("127.0.0.1", "localhost") else socket.gethostname()
    control_url = f"http://{advertise_host}:{actual_port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, control_url


class RenderWorker:
    """Worker node agent executing distributed rendering tiles."""

    def __init__(
        self,
        master_url: str,
        worker_id: str,
        threads: int = 2,
        control_host: str = "127.0.0.1",
        control_port: int = 0,
        save_checkpoints: bool = True,
    ) -> None:
        self.master_url = master_url.rstrip("/")
        self.worker_id = worker_id
        self.threads = threads
        self.control_host = control_host
        self.control_port = control_port
        self.save_checkpoints = save_checkpoints

        self.storage = SharedStorageManager()
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(interval=None)  # Prime psutil CPU counter

        self._stop_event = threading.Event()
        self._active_tile_id: int | None = None
        self._warmed_engines: set[str] = set()
        self._control_url: str | None = None

    def _register(self, client: httpx.Client) -> bool:
        payload = {
            "worker_id": self.worker_id,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "cpu_cores": psutil.cpu_count(logical=True) or 1,
            "threads": self.threads,
            "control_url": self._control_url,
        }
        try:
            resp = client.post(f"{self.master_url}/api/workers/register", json=payload, timeout=5.0)
            resp.raise_for_status()
            print(
                f"[{self.worker_id}] Registered with Master {self.master_url} "
                f"(pid={os.getpid()}, threads={self.threads}, control={self._control_url})",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[{self.worker_id}] Waiting for Master ({exc})...", flush=True)
            return False

    def _heartbeat_loop(self) -> None:
        with httpx.Client(timeout=3.0) as hb_client:
            while not self._stop_event.is_set():
                try:
                    cpu = self.proc.cpu_percent(interval=None)
                    mem_mb = self.proc.memory_info().rss / (1024.0 * 1024.0)
                    payload = {
                        "worker_id": self.worker_id,
                        "cpu_percent": min(100.0 * self.threads, cpu),
                        "memory_mb": mem_mb,
                        "active_tile_id": self._active_tile_id,
                        "timestamp": time.time(),
                    }
                    hb_client.post(f"{self.master_url}/api/workers/heartbeat", json=payload)
                except Exception:
                    pass
                self._stop_event.wait(HEARTBEAT_INTERVAL_SEC)

    def _ensure_engine_warmed(self, scene_cfg: dict[str, Any]) -> None:
        engine = str(scene_cfg.get("engine", "raytracing_3d"))
        if engine not in self._warmed_engines:
            warmup_kernel(scene_cfg)
            self._warmed_engines.add(engine)

    def run(self) -> None:
        _, self._control_url = _start_chaos_control_server(self.control_host, self.control_port)

        # Pre-warm default raytracing kernel at startup for snappy first render
        try:
            default_scene = self.storage.load_scene("raytrace_studio")
            self._ensure_engine_warmed(default_scene)
        except Exception:
            pass

        with httpx.Client(timeout=30.0) as client:
            while not self._stop_event.is_set():
                if self._register(client):
                    break
                time.sleep(1.5)

            hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            hb_thread.start()

            while not self._stop_event.is_set():
                try:
                    resp = client.post(
                        f"{self.master_url}/api/tasks/pull",
                        params={"worker_id": self.worker_id},
                        timeout=10.0,
                    )
                    resp.raise_for_status()
                    task = resp.json()
                except Exception:
                    time.sleep(0.5)
                    continue

                if not task.get("has_task"):
                    self._active_tile_id = None
                    time.sleep(0.12)
                    continue

                job_id = task["job_id"]
                tile_id = int(task["tile_id"])
                x, y, w, h = int(task["x"]), int(task["y"]), int(task["w"]), int(task["h"])
                full_w, full_h = int(task["width"]), int(task["height"])
                scene_cfg = task["scene_config"]
                assigned_ts = float(task["assigned_timestamp"])

                self._active_tile_id = tile_id
                self._ensure_engine_warmed(scene_cfg)

                # Execute compute kernel
                t0 = time.perf_counter()
                rgb = render_tile(scene_cfg, x, y, w, h, full_w, full_h)
                t1 = time.perf_counter()
                compute_ms = (t1 - t0) * 1000.0

                # Persist tile checkpoint to shared storage (fault-resilient storage layer)
                ckpt_path_str: str | None = None
                if self.save_checkpoints:
                    try:
                        ckpt_path = self.storage.save_tile_checkpoint(job_id, tile_id, x, y, rgb)
                        ckpt_path_str = str(ckpt_path)
                    except Exception:
                        ckpt_path_str = None

                # Encode tile as fast lossless PNG for REST/WebSocket transmission
                buf = io.BytesIO()
                Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", compress_level=1)
                b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

                submit_payload = {
                    "job_id": job_id,
                    "tile_id": tile_id,
                    "worker_id": self.worker_id,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "compute_ms": compute_ms,
                    "assigned_timestamp": assigned_ts,
                    "worker_send_timestamp": time.time(),
                    "rgb_png_b64": b64_png,
                    "checkpoint_path": ckpt_path_str,
                }
                try:
                    client.post(
                        f"{self.master_url}/api/tasks/submit",
                        json=submit_payload,
                        timeout=20.0,
                    )
                except Exception as exc:
                    print(f"[{self.worker_id}] Failed to submit tile {tile_id}: {exc}", flush=True)
                finally:
                    self._active_tile_id = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed Render Farm Worker Node")
    parser.add_argument("--master-url", type=str, default=MASTER_URL)
    parser.add_argument(
        "--worker-id",
        type=str,
        default=os.getenv("WORKER_ID") or f"worker-{socket.gethostname()[:8]}-{uuid.uuid4().hex[:4]}",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.getenv("NUMBA_NUM_THREADS", "2")),
        help="Local Numba parallel threads per worker",
    )
    parser.add_argument(
        "--control-host",
        type=str,
        default=os.getenv("RENDERFARM_WORKER_CONTROL_HOST", "127.0.0.1"),
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=int(os.getenv("RENDERFARM_WORKER_CONTROL_PORT", "0")),
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Disable writing individual .npy tile checkpoints to shared storage",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["NUMBA_NUM_THREADS"] = str(args.threads)
    worker = RenderWorker(
        master_url=args.master_url,
        worker_id=args.worker_id,
        threads=args.threads,
        control_host=args.control_host,
        control_port=args.control_port,
        save_checkpoints=not args.no_checkpoints,
    )
    try:
        worker.run()
    except KeyboardInterrupt:
        print(f"[{args.worker_id}] Shutting down.", flush=True)


if __name__ == "__main__":
    main()
