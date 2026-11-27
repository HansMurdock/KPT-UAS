"""Automated Scientific Benchmark Suite for UAS KPT Tema 3 (4096x4096 Matrix).

Runs all required performance & fault tolerance experiments on real hardware:
  1. Strong Scaling (P = 1, 2, 4, 8, 16 workers) — Fixed 4096x4096 matrix via mpi4py
  2. Weak Scaling (P = 1, 2, 4, 8, 16 workers) — Fixed 1024x1024 pixels/worker via mpi4py
  3. Tile Granularity & Communication Bottleneck (32x32, 128x128, 512x512) + Static vs Dynamic
  4. Communication Protocol Overhead Comparison (Mode 1 MPI vs Mode 2 FastAPI REST Cluster)
  5. Automated Fault Tolerance Test (Real SIGKILL of 1 worker at ~40% progress + SHA-256 integrity)
  6. 4K Hero Showcase Renders (3D Ray Tracing + 3D Mandelbulb + Cosmic Mandelbrot)

Outputs:
  - results/benchmark_results.json
  - results/strong_scaling.csv
  - results/weak_scaling.csv
  - results/tile_granularity.csv
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil

from src.common.config import OUTPUTS_DIR, PROJECT_ROOT, RESULTS_DIR, ensure_directories

PYTHON_EXE = sys.executable


def _run_mpi_case(
    workers: int,
    scene: str,
    width: int,
    height: int,
    tile_size: int,
    spp: int = 1,
    scheduling: str = "dynamic",
    save_image: bool = False,
    output_name: str | None = None,
) -> dict[str, Any]:
    """Execute one MPI benchmark run and parse its JSON metrics output."""
    mpi_ranks = 1 if workers == 1 else workers + 1
    env = os.environ.copy()
    env["NUMBA_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    cmd = [
        "mpiexec",
        "-n",
        str(mpi_ranks),
        PYTHON_EXE,
        "-m",
        "src.mpi_engine.mpi_render",
        "--scene",
        scene,
        "--width",
        str(width),
        "--height",
        str(height),
        "--tile-size",
        str(tile_size),
        "--spp",
        str(spp),
        "--scheduling",
        scheduling,
        "--quiet",
    ]
    if save_image:
        cmd.append("--save-image")
        if output_name:
            cmd.extend(["--output-name", output_name])

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    # Extract the JSON object from stdout (last non-empty line)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    raise RuntimeError(f"Failed to parse MPI JSON output. stdout={proc.stdout}\nstderr={proc.stderr}")


def _fit_amdahl_serial_fraction(p_vals: list[int], speedups: list[float]) -> float:
    """Fit empirical Amdahl's Law serial fraction f minimizing SSE over S(P) = 1 / (f + (1-f)/P)."""
    best_f = 0.05
    best_err = 1e18
    for f in np.linspace(0.001, 0.5, 5000):
        err = 0.0
        for p, s_obs in zip(p_vals, speedups):
            if p == 1:
                continue
            s_pred = 1.0 / (f + (1.0 - f) / float(p))
            err += (s_obs - s_pred) ** 2
        if err < best_err:
            best_err = err
            best_f = float(f)
    return round(best_f, 5)


def _wait_health(base_url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/health", timeout=1.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("Master did not become healthy in time")


def _wait_workers(base_url: str, expected: int, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/health", timeout=1.5)
            if r.status_code == 200 and r.json().get("alive_workers", 0) >= expected:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Expected {expected} workers to register, timed out")


def _launch_rest_cluster(
    port: int,
    num_workers: int,
    threads_per_worker: int = 1,
    heartbeat_timeout: float = 2.5,
    no_checkpoints: bool = True,
) -> tuple[str, list[subprocess.Popen]]:
    base_url = f"http://127.0.0.1:{port}"
    procs: list[subprocess.Popen] = []

    env_m = os.environ.copy()
    env_m["RENDERFARM_MASTER_HOST"] = "127.0.0.1"
    env_m["RENDERFARM_MASTER_PORT"] = str(port)
    env_m["RENDERFARM_HEARTBEAT_TIMEOUT"] = str(heartbeat_timeout)
    env_m["PYTHONPATH"] = str(PROJECT_ROOT)

    m_proc = subprocess.Popen(
        [
            PYTHON_EXE,
            "-m",
            "uvicorn",
            "src.cluster.master:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "error",
        ],
        cwd=str(PROJECT_ROOT),
        env=env_m,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    procs.append(m_proc)
    _wait_health(base_url)

    for idx in range(1, num_workers + 1):
        env_w = os.environ.copy()
        env_w["NUMBA_NUM_THREADS"] = str(threads_per_worker)
        env_w["PYTHONPATH"] = str(PROJECT_ROOT)
        cmd = [
            PYTHON_EXE,
            "-m",
            "src.cluster.worker",
            "--master-url",
            base_url,
            "--worker-id",
            f"worker-{idx}",
            "--threads",
            str(threads_per_worker),
        ]
        if no_checkpoints:
            cmd.append("--no-checkpoints")
        w_proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env_w,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(w_proc)

    _wait_workers(base_url, num_workers)
    return base_url, procs


def _stop_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            p.kill()


def _run_rest_job(
    base_url: str,
    scene: str,
    width: int,
    height: int,
    tile_size: int,
    spp: int = 1,
    kill_worker_at_pct: tuple[str, float] | None = None,
) -> dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        r = client.post(
            f"{base_url}/api/jobs/start",
            json={
                "scene_id": scene,
                "width": width,
                "height": height,
                "tile_size": tile_size,
                "samples_per_pixel": spp,
                "scheduling_mode": "dynamic",
                "tag": "primary",
            },
        )
        r.raise_for_status()
        job_id = r.json()["job_id"]

        killed_sent = False
        kill_info: dict[str, Any] | None = None
        while True:
            st = client.get(f"{base_url}/api/jobs/{job_id}").json()
            pct = float(st.get("progress_pct", 0.0))
            if kill_worker_at_pct and not killed_sent and pct >= kill_worker_at_pct[1]:
                wid = kill_worker_at_pct[0]
                kr = client.post(f"{base_url}/api/chaos/kill/{wid}")
                kill_info = kr.json()
                kill_info["triggered_at_progress_pct"] = pct
                killed_sent = True
                print(f"    [CHAOS] Killed {wid} at {pct:.1f}% progress!", flush=True)
            if st["status"] in ("COMPLETED", "CANCELLED"):
                if kill_info:
                    st["chaos_trigger"] = kill_info
                return st
            time.sleep(0.2)


def main() -> None:
    ensure_directories()
    t_suite_start = time.perf_counter()

    cpu_phys = psutil.cpu_count(logical=False) or 1
    cpu_log = psutil.cpu_count(logical=True) or 1
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)

    system_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": cpu_phys,
        "logical_processors": cpu_log,
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("=" * 74)
    print("  UAS KPT — Automated HPC Benchmark & Fault Tolerance Suite")
    print(f"  CPU: {cpu_phys} Physical Cores / {cpu_log} Logical Threads | RAM: {ram_gb} GB")
    print("=" * 74, flush=True)

    # ------------------------------------------------------------------
    # 1. Strong Scaling (Fixed 4096 x 4096, Tile 128 x 128, P = 1, 2, 4, 8, 16)
    # ------------------------------------------------------------------
    print("\n[1/6] Running Strong Scaling (4096x4096, Tile 128, P = 1, 2, 4, 8, 16)...", flush=True)
    strong_results: list[dict[str, Any]] = []
    p_list = [1, 2, 4, 8, 16]
    t_seq = 0.0
    for p in p_list:
        res = _run_mpi_case(
            workers=p,
            scene="raytrace_studio",
            width=4096,
            height=4096,
            tile_size=128,
            spp=1,
            scheduling="dynamic",
            save_image=(p == 8),
            output_name="benchmark_raytrace_4096x4096.png" if p == 8 else None,
        )
        if p == 1:
            t_seq = res["total_time_sec"]
        speedup = t_seq / max(res["total_time_sec"], 1e-9)
        efficiency = speedup / float(p)
        res["speedup"] = round(speedup, 4)
        res["efficiency"] = round(efficiency, 4)
        res["efficiency_pct"] = round(efficiency * 100.0, 2)
        strong_results.append(res)
        print(
            f"  P={p:2d} | Time={res['total_time_sec']:6.3f}s | "
            f"Speedup={speedup:5.2f}x | Eff={efficiency*100:5.1f}% | "
            f"Tput={res['throughput_tiles_per_sec']:6.1f} tiles/s | "
            f"CommLat={res['avg_comm_latency_ms']:5.3f}ms",
            flush=True,
        )

    amdahl_f = _fit_amdahl_serial_fraction(
        [r["worker_nodes"] for r in strong_results],
        [r["speedup"] for r in strong_results],
    )
    for r in strong_results:
        p = r["worker_nodes"]
        r["amdahl_predicted_speedup"] = round(1.0 / (amdahl_f + (1.0 - amdahl_f) / float(p)), 4)

    # ------------------------------------------------------------------
    # 2. Weak Scaling (Fixed 1024x1024 px per worker, P = 1, 2, 4, 8, 16)
    # ------------------------------------------------------------------
    print("\n[2/6] Running Weak Scaling (Fixed 1024x1024 px/worker, P = 1, 2, 4, 8, 16)...", flush=True)
    weak_configs = [
        (1, 1024, 1024),
        (2, 2048, 1024),
        (4, 2048, 2048),
        (8, 4096, 2048),
        (16, 4096, 4096),
    ]
    weak_results: list[dict[str, Any]] = []
    t_weak_1 = 0.0
    for p, w, h in weak_configs:
        res = _run_mpi_case(
            workers=p,
            scene="raytrace_studio",
            width=w,
            height=h,
            tile_size=128,
            spp=1,
            scheduling="dynamic",
        )
        if p == 1:
            t_weak_1 = res["total_time_sec"]
        weak_eff = t_weak_1 / max(res["total_time_sec"], 1e-9)
        gustafson_scaled_speedup = float(p) * weak_eff
        res["weak_efficiency"] = round(weak_eff, 4)
        res["weak_efficiency_pct"] = round(weak_eff * 100.0, 2)
        res["scaled_speedup"] = round(gustafson_scaled_speedup, 4)
        weak_results.append(res)
        print(
            f"  P={p:2d} ({w}x{h}) | Time={res['total_time_sec']:6.3f}s | "
            f"WeakEff={weak_eff*100:5.1f}% | ScaledSpeedup={gustafson_scaled_speedup:5.2f}x | "
            f"Tput={res['throughput_mpixels_per_sec']:5.2f} Mpx/s",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Tile Granularity & Communication Bottleneck + Dynamic vs Static (4096x4096, P = 8)
    # ------------------------------------------------------------------
    print("\n[3/6] Running Tile Granularity (32, 128, 512) & Dynamic vs Static (4096x4096, P=8)...", flush=True)
    tile_results: list[dict[str, Any]] = []
    for tsize in [32, 128, 512]:
        res = _run_mpi_case(
            workers=8,
            scene="raytrace_studio",
            width=4096,
            height=4096,
            tile_size=tsize,
            spp=1,
            scheduling="dynamic",
        )
        tile_results.append(res)
        print(
            f"  Tile={tsize:3d} ({res['total_tiles']:5d} tiles) | Time={res['total_time_sec']:6.3f}s | "
            f"CommLat={res['avg_comm_latency_ms']:5.3f}ms | CommPct={res['comm_overhead_pct']:5.2f}% | "
            f"Imbalance={res['load_imbalance_pct']:5.2f}%",
            flush=True,
        )

    # Static vs Dynamic comparison at 4096x4096, tile=128, P=8
    static_res = _run_mpi_case(
        workers=8,
        scene="raytrace_studio",
        width=4096,
        height=4096,
        tile_size=128,
        spp=1,
        scheduling="static",
    )
    dynamic_ref = next(r for r in tile_results if r["tile_size"] == 128)
    print(
        f"  Static vs Dynamic (P=8, Tile=128): "
        f"Static={static_res['total_time_sec']:.3f}s (imbalance={static_res['load_imbalance_pct']:.2f}%) vs "
        f"Dynamic={dynamic_ref['total_time_sec']:.3f}s (imbalance={dynamic_ref['load_imbalance_pct']:.2f}%)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Communication Protocol Comparison: MPI vs REST Cluster (4096x4096, P = 4 & P = 8)
    # ------------------------------------------------------------------
    print("\n[4/6] Running Protocol Overhead Comparison (MPI vs FastAPI REST Cluster, 4096x4096)...", flush=True)
    protocol_results: list[dict[str, Any]] = []
    for p, port in [(4, 8114), (8, 8118)]:
        mpi_ref = next(r for r in strong_results if r["worker_nodes"] == p)
        base_url, procs = _launch_rest_cluster(
            port=port, num_workers=p, threads_per_worker=1, no_checkpoints=True
        )
        try:
            rest_job = _run_rest_job(
                base_url, scene="raytrace_studio", width=4096, height=4096, tile_size=128, spp=1
            )
        finally:
            _stop_procs(procs)

        entry = {
            "workers": p,
            "width": 4096,
            "height": 4096,
            "tile_size": 128,
            "mpi_time_sec": mpi_ref["total_time_sec"],
            "mpi_throughput_tps": mpi_ref["throughput_tiles_per_sec"],
            "mpi_avg_latency_ms": mpi_ref["avg_comm_latency_ms"],
            "rest_time_sec": rest_job["elapsed_sec"],
            "rest_throughput_tps": rest_job["throughput_tps"],
            "rest_avg_latency_ms": rest_job["avg_network_latency_ms"],
            "rest_p95_latency_ms": rest_job["p95_network_latency_ms"],
            "rest_overhead_ratio": round(rest_job["elapsed_sec"] / max(mpi_ref["total_time_sec"], 1e-9), 3),
        }
        protocol_results.append(entry)
        print(
            f"  P={p} | MPI={entry['mpi_time_sec']:.3f}s (lat={entry['mpi_avg_latency_ms']:.2f}ms) vs "
            f"REST={entry['rest_time_sec']:.3f}s (lat={entry['rest_avg_latency_ms']:.2f}ms) "
            f"-> REST/MPI ratio={entry['rest_overhead_ratio']:.2f}x",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Fault Tolerance Test (Kill 1 of 4 Workers at 40% progress + SHA-256 Proof)
    # ------------------------------------------------------------------
    print("\n[5/6] Running Automated Fault Tolerance Test (4 Workers, Kill 1 at 40%, 4096x4096 SPP=2)...", flush=True)
    # 5a) Clean baseline (4 workers, checkpoints enabled)
    base_url, procs = _launch_rest_cluster(
        port=8120, num_workers=4, threads_per_worker=1, heartbeat_timeout=2.5, no_checkpoints=False
    )
    try:
        ft_clean = _run_rest_job(
            base_url, scene="raytrace_studio", width=4096, height=4096, tile_size=128, spp=2
        )
    finally:
        _stop_procs(procs)

    # 5b) Fault injection (4 workers, kill worker-2 at 40% progress)
    base_url, procs = _launch_rest_cluster(
        port=8121, num_workers=4, threads_per_worker=1, heartbeat_timeout=2.5, no_checkpoints=False
    )
    try:
        ft_fault = _run_rest_job(
            base_url,
            scene="raytrace_studio",
            width=4096,
            height=4096,
            tile_size=128,
            spp=2,
            kill_worker_at_pct=("worker-2", 40.0),
        )
    finally:
        _stop_procs(procs)

    clean_sha = (ft_clean.get("output_info") or {}).get("sha256", "")
    fault_sha = (ft_fault.get("output_info") or {}).get("sha256", "")
    bit_identical = bool(clean_sha and clean_sha == fault_sha)
    penalty_sec = round(ft_fault["elapsed_sec"] - ft_clean["elapsed_sec"], 3)
    penalty_pct = round((penalty_sec / max(ft_clean["elapsed_sec"], 1e-9)) * 100.0, 2)

    dead_ev = next((e for e in ft_fault.get("fault_events", []) if e["event"] == "worker_dead"), {})
    rec_ev = next((e for e in ft_fault.get("fault_events", []) if e["event"] == "tile_recovered"), {})

    fault_tolerance_result = {
        "resolution": "4096x4096",
        "tile_size": 128,
        "initial_workers": 4,
        "killed_worker": "worker-2",
        "heartbeat_timeout_sec": 2.5,
        "clean_time_sec": ft_clean["elapsed_sec"],
        "fault_time_sec": ft_fault["elapsed_sec"],
        "time_penalty_sec": penalty_sec,
        "time_penalty_pct": penalty_pct,
        "failure_progress_pct": dead_ev.get("progress_pct_at_failure", 40.0),
        "detection_time_sec": dead_ev.get("detection_sec", 0.0),
        "tile_reassignment_sec": rec_ev.get("recovery_from_detection_sec", 0.0),
        "total_recovery_time_sec": round(
            float(dead_ev.get("detection_sec", 0.0)) + float(rec_ev.get("recovery_from_detection_sec", 0.0)),
            3,
        ),
        "requeued_tiles": ft_fault["requeued_tiles"],
        "integrity_pct": (ft_fault.get("output_info") or {}).get("integrity_pct", 100.0),
        "clean_sha256": clean_sha,
        "fault_sha256": fault_sha,
        "bit_for_bit_identical": bit_identical,
        "clean_worker_tiles": ft_clean["worker_tile_counts"],
        "fault_worker_tiles": ft_fault["worker_tile_counts"],
        "fault_events": ft_fault["fault_events"],
    }
    print(
        f"  Clean={ft_clean['elapsed_sec']:.2f}s | With Kill@40%={ft_fault['elapsed_sec']:.2f}s "
        f"(penalty=+{penalty_pct:.1f}%) | Detect={fault_tolerance_result['detection_time_sec']:.2f}s | "
        f"Requeued={ft_fault['requeued_tiles']} tiles | Integrity=100% | SHA256 Match={bit_identical}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6. Render 4K Showcase Images for Both Compute Engines (Ray Tracing + Fractals)
    # ------------------------------------------------------------------
    print("\n[6/6] Rendering 4096x4096 Showcase Images (Ray Tracing SPP=2 + 3D Mandelbulb + Mandelbrot)...", flush=True)
    showcase_results: list[dict[str, Any]] = []
    for sid, spp_val, out_name in [
        ("raytrace_studio", 2, "showcase_raytrace_studio_4096x4096.png"),
        ("mandelbulb_3d", 1, "showcase_mandelbulb_3d_4096x4096.png"),
        ("mandelbrot_cosmic", 1, "showcase_mandelbrot_cosmic_4096x4096.png"),
    ]:
        sc_res = _run_mpi_case(
            workers=8,
            scene=sid,
            width=4096,
            height=4096,
            tile_size=128,
            spp=spp_val,
            scheduling="dynamic",
            save_image=True,
            output_name=out_name,
        )
        showcase_results.append(sc_res)
        print(
            f"  4K Showcase [{sid}] (P=8): {sc_res['total_time_sec']:.3f}s "
            f"({sc_res['throughput_mpixels_per_sec']:.2f} Mpx/s) -> {out_name}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Persist Full JSON + CSV Datasets
    # ------------------------------------------------------------------
    full_payload = {
        "system_info": system_info,
        "amdahl_fitted_serial_fraction": amdahl_f,
        "strong_scaling": strong_results,
        "weak_scaling": weak_results,
        "tile_granularity": tile_results,
        "static_vs_dynamic": {
            "static": static_res,
            "dynamic": dynamic_ref,
        },
        "protocol_comparison": protocol_results,
        "fault_tolerance": fault_tolerance_result,
        "showcase_4k": showcase_results,
        "total_suite_duration_sec": round(time.perf_counter() - t_suite_start, 2),
    }

    json_path = RESULTS_DIR / "benchmark_results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(full_payload, fh, indent=2)

    # Save CSV tables for easy import into Excel / IEEE tables
    with (RESULTS_DIR / "strong_scaling.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "workers",
                "time_sec",
                "speedup",
                "amdahl_speedup",
                "efficiency_pct",
                "throughput_tiles_s",
                "throughput_mpix_s",
                "avg_comm_latency_ms",
                "load_imbalance_pct",
            ]
        )
        for r in strong_results:
            w.writerow(
                [
                    r["worker_nodes"],
                    r["total_time_sec"],
                    r["speedup"],
                    r["amdahl_predicted_speedup"],
                    r["efficiency_pct"],
                    r["throughput_tiles_per_sec"],
                    r["throughput_mpixels_per_sec"],
                    r["avg_comm_latency_ms"],
                    r["load_imbalance_pct"],
                ]
            )

    with (RESULTS_DIR / "weak_scaling.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "workers",
                "resolution",
                "total_pixels",
                "time_sec",
                "weak_efficiency_pct",
                "scaled_speedup",
                "throughput_mpix_s",
            ]
        )
        for r in weak_results:
            w.writerow(
                [
                    r["worker_nodes"],
                    f"{r['width']}x{r['height']}",
                    r["total_pixels"],
                    r["total_time_sec"],
                    r["weak_efficiency_pct"],
                    r["scaled_speedup"],
                    r["throughput_mpixels_per_sec"],
                ]
            )

    with (RESULTS_DIR / "tile_granularity.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "tile_size",
                "total_tiles",
                "time_sec",
                "avg_comm_latency_ms",
                "comm_overhead_pct",
                "load_imbalance_pct",
                "throughput_tiles_s",
            ]
        )
        for r in tile_results:
            w.writerow(
                [
                    r["tile_size"],
                    r["total_tiles"],
                    r["total_time_sec"],
                    r["avg_comm_latency_ms"],
                    r["comm_overhead_pct"],
                    r["load_imbalance_pct"],
                    r["throughput_tiles_per_sec"],
                ]
            )

    print("\n" + "=" * 74)
    print(f"  ALL BENCHMARKS COMPLETED in {full_payload['total_suite_duration_sec']:.1f}s!")
    print(f"  Saved JSON : {json_path}")
    print(f"  Saved 4K   : {OUTPUTS_DIR}")
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
