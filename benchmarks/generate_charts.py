"""Generate Publication-Quality 300-DPI IEEE Charts from Benchmark Results.

Reads `results/benchmark_results.json` and produces 7 charts in `results/charts/`:
  01_execution_time_vs_processors.png
  02_speedup_amdahl_comparison.png
  03_efficiency_vs_processors.png
  04_strong_vs_weak_scaling.png
  05_tile_granularity_bottleneck.png
  06_mpi_vs_rest_protocol.png
  07_fault_tolerance_analysis.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.config import RESULTS_DIR

CHARTS_DIR = RESULTS_DIR / "charts"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def main() -> None:
    setup_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "benchmark_results.json"
    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    strong = data["strong_scaling"]
    weak = data["weak_scaling"]
    tiles = data["tile_granularity"]
    sv_dyn = data["static_vs_dynamic"]
    proto = data["protocol_comparison"]
    ft = data["fault_tolerance"]
    amdahl_f = data["amdahl_fitted_serial_fraction"]
    phys_cores = data["system_info"]["physical_cores"]

    p_vals = [r["worker_nodes"] for r in strong]
    t_vals = [r["total_time_sec"] for r in strong]
    s_vals = [r["speedup"] for r in strong]
    s_amdahl = [r["amdahl_predicted_speedup"] for r in strong]
    e_vals = [r["efficiency_pct"] for r in strong]
    tput_vals = [r["throughput_tiles_per_sec"] for r in strong]

    # ------------------------------------------------------------------
    # Chart 1: Execution Time & Throughput vs Number of Processors
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8))
    x_pos = np.arange(len(p_vals))
    bars = ax1.bar(x_pos, t_vals, width=0.52, color="#2563eb", alpha=0.88, label="Waktu Eksekusi (detik)")
    ax1.set_xlabel("Jumlah Worker Node (P)")
    ax1.set_ylabel("Waktu Eksekusi Total (detik)", color="#1d4ed8")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{p} Node" for p in p_vals])
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")

    for bar, val in zip(bars, t_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(t_vals) * 0.02,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1e3a8a",
        )

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(
        x_pos,
        tput_vals,
        color="#ea580c",
        marker="o",
        linewidth=2.4,
        markersize=7,
        label="Throughput (tiles/detik)",
    )
    ax2.set_ylabel("Throughput (tiles / detik)", color="#c2410c")
    ax2.tick_params(axis="y", labelcolor="#c2410c")

    plt.title("Waktu Eksekusi & Throughput vs Jumlah Worker (Matriks 4096×4096, Tile 128×128)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_execution_time_vs_processors.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Chart 2: Speedup Ratio — Measured vs Ideal Linear vs Amdahl's Law
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    p_dense = np.linspace(1, 16, 150)
    amdahl_dense = 1.0 / (amdahl_f + (1.0 - amdahl_f) / p_dense)

    ax.plot(p_dense, p_dense, "--", color="#94a3b8", linewidth=1.8, label="Speedup Ideal Linier (S = P)")
    ax.plot(
        p_dense,
        amdahl_dense,
        "-.",
        color="#059669",
        linewidth=2.0,
        label=f"Prediksi Hukum Amdahl (f = {amdahl_f*100:.2f}%)",
    )
    ax.plot(
        p_vals,
        s_vals,
        "-o",
        color="#2563eb",
        linewidth=2.6,
        markersize=8,
        label="Speedup Empiris (MPI + Numba)",
    )
    ax.axvline(
        phys_cores,
        color="#dc2626",
        linestyle=":",
        linewidth=1.6,
        label=f"Batas Inti Fisik CPU ({phys_cores} Cores)",
    )
    for p, s in zip(p_vals, s_vals):
        ax.annotate(
            f"{s:.2f}×",
            (p, s),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#1e40af",
        )

    ax.set_xlabel("Jumlah Worker Node (P)")
    ax.set_ylabel("Speedup Ratio (S = T_seq / T_par)")
    ax.set_xticks(p_vals)
    ax.set_ylim(0, max(16.8, max(s_vals) * 1.2))
    ax.set_title("Analisis Speedup Empiris vs Hukum Amdahl (4096×4096 Ray Tracing)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_speedup_amdahl_comparison.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Chart 3: Parallel Efficiency (%) vs Number of Processors
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    colors = ["#0284c7" if p <= phys_cores else "#f59e0b" for p in p_vals]
    bars = ax.bar([str(p) for p in p_vals], e_vals, color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.6)
    ax.axhline(100.0, color="#64748b", linestyle="--", linewidth=1.2, label="Efisiensi Ideal (100%)")
    for bar, e in zip(bars, e_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            e + 2.0,
            f"{e:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xlabel("Jumlah Worker Node (P)")
    ax.set_ylabel("Efisiensi Paralel E = (S / P) × 100%")
    ax.set_ylim(0, 118)
    ax.set_title(f"Efisiensi Paralel vs Skalabilitas Node (CPU {phys_cores} Core Fisik / 16 Thread)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_efficiency_vs_processors.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Chart 4: Strong Scaling vs Weak Scaling (Gustafson's Law)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 4.5))

    # Left: Strong scaling time curve
    axL.plot(p_vals, t_vals, "-o", color="#2563eb", linewidth=2.4, markersize=7, label="Waktu Aktual Strong Scaling")
    ideal_strong_t = [t_vals[0] / p for p in p_vals]
    axL.plot(p_vals, ideal_strong_t, "--", color="#94a3b8", linewidth=1.6, label="Ideal (T₁ / P)")
    axL.set_title("Strong Scaling (Tetap 4096×4096)")
    axL.set_xlabel("Jumlah Worker Node (P)")
    axL.set_ylabel("Waktu Eksekusi (detik)")
    axL.set_xticks(p_vals)
    axL.legend()

    # Right: Weak scaling time + scaled speedup
    wp = [r["worker_nodes"] for r in weak]
    wt = [r["total_time_sec"] for r in weak]
    we = [r["weak_efficiency_pct"] for r in weak]
    axR.plot(wp, wt, "-s", color="#059669", linewidth=2.4, markersize=7, label="Waktu Aktual Weak Scaling")
    axR.axhline(wt[0], color="#94a3b8", linestyle="--", linewidth=1.6, label=f"Ideal Konstan (T₁ = {wt[0]:.2f}s)")
    for idx_w, (p, t, eff) in enumerate(zip(wp, wt, we)):
        offset = (0, -26) if idx_w == 0 else ((10, 10) if idx_w == 1 else (0, 9))
        axR.annotate(
            f"{t:.2f}s\n({eff:.0f}%)",
            (p, t),
            textcoords="offset points",
            xytext=offset,
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#065f46",
        )
    axR.set_title("Weak Scaling (Tetap 1024×1024 px / Node)")
    axR.set_xlabel("Jumlah Worker Node (P)")
    axR.set_ylabel("Waktu Eksekusi (detik)")
    axR.set_xticks(wp)
    axR.set_ylim(0, max(wt) * 1.48)
    axR.legend(loc="lower right")

    plt.suptitle("Evaluasi Skalabilitas: Strong Scaling vs Weak Scaling (Hukum Gustafson)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_strong_vs_weak_scaling.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Chart 5: Tile Granularity & Communication Bottleneck + Static vs Dynamic
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 4.8))

    t_labels = [f"{r['tile_size']}×{r['tile_size']}\n({r['total_tiles']:,} tiles)" for r in tiles]
    t_times = [r["total_time_sec"] for r in tiles]
    t_imb = [r["load_imbalance_pct"] for r in tiles]
    t_comm = [r["comm_overhead_pct"] for r in tiles]

    x = np.arange(len(t_labels))
    w_bar = 0.38
    b1 = axL.bar(x, t_times, w_bar, color="#2563eb", alpha=0.85, label="Waktu Total (s)")
    axL.set_ylabel("Waktu Eksekusi (detik)", color="#1d4ed8")
    axL.set_xticks(x)
    axL.set_xticklabels(t_labels)
    axL.set_ylim(0, max(t_times) * 1.38)
    axL.set_title("Pengaruh Ukuran Tile (4096×4096, P=8)")
    for bar, val in zip(b1, t_times):
        axL.text(bar.get_x() + bar.get_width() / 2, val + max(t_times) * 0.025, f"{val:.2f}s", ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    axL2 = axL.twinx()
    axL2.grid(False)
    axL2.plot(x, t_comm, "-o", color="#dc2626", linewidth=2.2, label="Comm Overhead (%)")
    axL2.plot(x, t_imb, "-s", color="#d97706", linewidth=2.2, label="Load Imbalance (%)")
    axL2.set_ylabel("Overhead / Imbalance (%)", color="#b45309")
    axL2.set_ylim(0, max(max(t_imb), max(t_comm)) * 1.38)
    h1, l1 = axL.get_legend_handles_labels()
    h2, l2 = axL2.get_legend_handles_labels()
    axL.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=7.6)

    # Right: Static vs Dynamic Scheduling (P=8, 4096x4096, tile=128)
    s_rec = sv_dyn["static"]
    d_rec = sv_dyn["dynamic"]
    modes = ["Static Block\nPartitioning", "Dynamic Master-Worker\nQueue (Spiral)"]
    m_times = [s_rec["total_time_sec"], d_rec["total_time_sec"]]
    m_imb = [s_rec["load_imbalance_pct"], d_rec["load_imbalance_pct"]]
    xm = np.arange(2)
    bm = axR.bar(xm, m_times, width=0.45, color=["#ef4444", "#10b981"])
    axR.set_xticks(xm)
    axR.set_xticklabels(modes)
    axR.set_ylabel("Waktu Eksekusi Total (detik)")
    axR.set_title("Komparasi Static vs Dynamic Scheduling (P=8)")
    for bar, tm, imb in zip(bm, m_times, m_imb):
        axR.text(
            bar.get_x() + bar.get_width() / 2,
            tm + max(m_times) * 0.02,
            f"{tm:.2f}s\n(Imbalance: {imb:.1f}%)",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    axR.set_ylim(0, max(m_times) * 1.28)

    plt.suptitle("Analisis Bottleneck Komunikasi & Load Balancing", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_tile_granularity_bottleneck.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Chart 6: Protocol Comparison (Mode 1 MPI vs Mode 2 REST Cluster)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.4, 4.6))
    labels_p = [f"P = {r['workers']} Nodes" for r in proto]
    xp = np.arange(len(labels_p))
    bw = 0.34

    mpi_t = [r["mpi_time_sec"] for r in proto]
    rest_t = [r["rest_time_sec"] for r in proto]
    b_m = axL.bar(xp - bw / 2, mpi_t, bw, color="#2563eb", label="Mode 1: MPI (mpi4py)")
    b_r = axL.bar(xp + bw / 2, rest_t, bw, color="#8b5cf6", label="Mode 2: REST + PNG (FastAPI)")
    axL.set_xticks(xp)
    axL.set_xticklabels(labels_p)
    axL.set_ylabel("Total Waktu Eksekusi (detik)")
    axL.set_ylim(0, max(rest_t) * 1.28)
    axL.set_title("Total Waktu Eksekusi (4096×4096)")
    axL.legend(loc="upper right")
    for bars_g in (b_m, b_r):
        for bar in bars_g:
            v = bar.get_height()
            axL.text(bar.get_x() + bar.get_width() / 2, v + max(rest_t) * 0.02, f"{v:.2f}s", ha="center", fontsize=8.5, fontweight="bold")

    mpi_lat = [r["mpi_avg_latency_ms"] for r in proto]
    rest_lat = [r["rest_avg_latency_ms"] for r in proto]
    b_ml = axR.bar(xp - bw / 2, mpi_lat, bw, color="#0ea5e9", label="MPI Latency (ms)")
    b_rl = axR.bar(xp + bw / 2, rest_lat, bw, color="#f97316", label="REST Latency (ms)")
    axR.set_xticks(xp)
    axR.set_xticklabels(labels_p)
    axR.set_ylabel("Rata-rata Latensi Komunikasi per Tile (ms)")
    axR.set_ylim(0, max(rest_lat) * 1.24)
    axR.set_title("Overhead Latensi Protokol Komunikasi")
    axR.legend(loc="upper left")
    for bars_g in (b_ml, b_rl):
        for bar in bars_g:
            v = bar.get_height()
            axR.text(bar.get_x() + bar.get_width() / 2, v + max(rest_lat) * 0.02, f"{v:.2f}ms", ha="center", fontsize=8.5, fontweight="bold")

    plt.suptitle("Analisis Komparatif Protokol: MPI Point-to-Point vs REST/HTTP Cluster", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "06_mpi_vs_rest_protocol.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Chart 7: Fault Tolerance Analysis (Normal vs 1-Node Crash at 40%)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.8, 4.7))

    ft_labels = ["Normal\n(4 Worker Aktif)", "Fault Injection\n(1 Worker Mati @ ~40%)"]
    ft_times = [ft["clean_time_sec"], ft["fault_time_sec"]]
    bft = axL.bar(ft_labels, ft_times, width=0.45, color=["#10b981", "#ef4444"])
    axL.set_ylabel("Waktu Eksekusi Total (detik)")
    axL.set_title("Penalti Waktu Akibat Kegagalan 1 Node")
    for bar, v in zip(bft, ft_times):
        axL.text(bar.get_x() + bar.get_width() / 2, v + max(ft_times) * 0.02, f"{v:.2f}s", ha="center", fontsize=9.5, fontweight="bold")
    axL.text(
        0.5,
        0.95,
        f"Penalti: +{ft['time_penalty_sec']:.2f}s (+{ft['time_penalty_pct']:.1f}%)  |  Deteksi: {ft['detection_time_sec']:.2f}s\n"
        f"Re-queue: {ft['requeued_tiles']} tile (Takeover: {ft['tile_reassignment_sec']*1000:.0f} ms)\n"
        f"Integritas Citra: {ft['integrity_pct']:.1f}% (SHA-256 Bit-Identik)",
        transform=axL.transAxes,
        ha="center",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff7ed", edgecolor="#f97316"),
    )
    axL.set_ylim(0, max(ft_times) * 1.48)

    # Right: Worker tile distribution during fault run (showing dead worker stopped & peers absorbed load)
    all_wids = sorted(set(list(ft["clean_worker_tiles"].keys()) + list(ft["fault_worker_tiles"].keys())))
    xw = np.arange(len(all_wids))
    c_cnts = [ft["clean_worker_tiles"].get(w, 0) for w in all_wids]
    f_cnts = [ft["fault_worker_tiles"].get(w, 0) for w in all_wids]
    axR.bar(xw - 0.18, c_cnts, 0.35, color="#3b82f6", label="Run Normal")
    axR.bar(xw + 0.18, f_cnts, 0.35, color="#f97316", label="Run Fault (worker-2 mati)")
    axR.set_xticks(xw)
    axR.set_xticklabels(all_wids)
    axR.set_ylabel("Jumlah Tile Diselesaikan")
    axR.set_ylim(0, max(max(c_cnts), max(f_cnts)) * 1.26)
    axR.set_title("Redistribusi Beban Pasca Kegagalan Node")
    axR.legend(loc="upper right")

    plt.suptitle("Pengujian Fault Tolerance & Automatic Re-queuing (4096×4096, 2 SPP)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "07_fault_tolerance_analysis.png", dpi=300)
    plt.close()

    print(f"Generated 7 publication-ready charts in: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
