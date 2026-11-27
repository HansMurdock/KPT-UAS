"""Centralized configuration for the Distributed 3D Ray Tracing & Fractal Render Farm."""

from __future__ import annotations

import os
from pathlib import Path

# Project root & directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENES_DIR = Path(os.getenv("RENDERFARM_SCENES_DIR", PROJECT_ROOT / "scenes"))
STORAGE_DIR = Path(os.getenv("RENDERFARM_STORAGE_DIR", PROJECT_ROOT / "storage"))
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"
OUTPUTS_DIR = STORAGE_DIR / "outputs"
RESULTS_DIR = Path(os.getenv("RENDERFARM_RESULTS_DIR", PROJECT_ROOT / "results"))
WEB_DIR = PROJECT_ROOT / "src" / "web"

# Default render specifications (UAS Tema 3: 4096 x 4096 matrix)
DEFAULT_WIDTH = int(os.getenv("RENDERFARM_DEFAULT_WIDTH", "4096"))
DEFAULT_HEIGHT = int(os.getenv("RENDERFARM_DEFAULT_HEIGHT", "4096"))
DEFAULT_TILE_SIZE = int(os.getenv("RENDERFARM_DEFAULT_TILE_SIZE", "128"))

# Network & cluster settings
MASTER_HOST = os.getenv("RENDERFARM_MASTER_HOST", "0.0.0.0")
MASTER_PORT = int(os.getenv("RENDERFARM_MASTER_PORT", "8000"))
MASTER_URL = os.getenv("RENDERFARM_MASTER_URL", f"http://127.0.0.1:{MASTER_PORT}")

# Fault tolerance timing (Heartbeat & Lease Timeout)
HEARTBEAT_INTERVAL_SEC = float(os.getenv("RENDERFARM_HEARTBEAT_INTERVAL", "1.0"))
HEARTBEAT_TIMEOUT_SEC = float(os.getenv("RENDERFARM_HEARTBEAT_TIMEOUT", "3.0"))
HEARTBEAT_CHECK_PERIOD_SEC = float(os.getenv("RENDERFARM_HEARTBEAT_CHECK", "0.5"))

# Distinct high-contrast industrial drafting palette for Live Bucket Worker Borders (no violet/lavender)
WORKER_COLORS = [
    "#38bdf8",  # Precision Cyan
    "#4ade80",  # Signal Emerald
    "#fbbf24",  # Drafting Amber
    "#fb923c",  # Industrial Orange
    "#2dd4bf",  # Technical Teal
    "#dafa9c",  # Electric Lime
    "#fb7185",  # Coral Rose
    "#7dd3fc",  # Ice Blue
    "#a3e635",  # Chartreuse
    "#fcd34d",  # Ochre Gold
    "#34d399",  # Mint Green
    "#f97316",  # Safety Orange
    "#22d3ee",  # Bright Cyan
    "#fda4af",  # Warm Blush
    "#86efac",  # Pale Mint
    "#fde047",  # Signal Yellow
]


def ensure_directories() -> None:
    """Ensure all shared storage and output directories exist."""
    for directory in (SCENES_DIR, STORAGE_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
