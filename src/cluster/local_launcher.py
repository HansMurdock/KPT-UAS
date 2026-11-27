"""One-command Local Multi-Process Cluster Launcher (Master + N Worker Nodes).

Enables full live demonstration (WebSocket 4K Live Bucket Canvas, real Chaos Kill-Node,
Side-by-Side 1 vs N Comparison, and Prometheus `/metrics`) directly on Windows/Linux
without requiring Docker Desktop.

Usage:
  .venv/Scripts/python.exe -m src.cluster.local_launcher --workers 8 --threads 2 --port 8000
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import httpx


def wait_for_master(url: str, timeout_sec: float = 20.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/api/health", timeout=1.5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Local Distributed Render Farm Cluster")
    parser.add_argument("--workers", type=int, default=6, help="Number of worker processes to launch")
    parser.add_argument("--threads", type=int, default=2, help="Numba threads per worker")
    parser.add_argument("--port", type=int, default=8000, help="Master HTTP/WebSocket port")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Master bind host")
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Skip saving individual .npy tile checkpoints (faster for pure REST benchmarks)",
    )
    args = parser.parse_args()

    master_url = f"http://127.0.0.1:{args.port}"
    procs: list[subprocess.Popen] = []

    env_master = os.environ.copy()
    env_master["RENDERFARM_MASTER_HOST"] = args.host
    env_master["RENDERFARM_MASTER_PORT"] = str(args.port)

    print("=" * 72)
    print("  Distributed 3D Ray Tracing & Fractal Render Farm — Local Cluster")
    print("=" * 72)
    print(f"  Master Dashboard : {master_url}")
    print(f"  Prometheus Feed  : {master_url}/metrics")
    print(f"  Worker Nodes     : {args.workers} processes x {args.threads} Numba threads")
    print("  Press Ctrl+C to shut down the entire cluster cleanly.")
    print("=" * 72, flush=True)

    master_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.cluster.master:app",
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--log-level",
            "warning",
        ],
        env=env_master,
    )
    procs.append(master_proc)

    if not wait_for_master(master_url):
        print("[ERROR] Master failed to start within timeout.", flush=True)
        master_proc.terminate()
        sys.exit(1)

    print(f"[MASTER] Ready at {master_url}", flush=True)

    for idx in range(1, args.workers + 1):
        wid = f"worker-{idx}"
        env_w = os.environ.copy()
        env_w["NUMBA_NUM_THREADS"] = str(args.threads)
        cmd = [
            sys.executable,
            "-m",
            "src.cluster.worker",
            "--master-url",
            master_url,
            "--worker-id",
            wid,
            "--threads",
            str(args.threads),
        ]
        if args.no_checkpoints:
            cmd.append("--no-checkpoints")
        wp = subprocess.Popen(cmd, env=env_w)
        procs.append(wp)

    try:
        while True:
            if master_proc.poll() is not None:
                print("[LAUNCHER] Master exited unexpectedly.", flush=True)
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[LAUNCHER] Stopping cluster...", flush=True)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                p.kill()
        print("[LAUNCHER] All nodes stopped.", flush=True)


if __name__ == "__main__":
    main()
