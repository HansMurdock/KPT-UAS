"""4x4 Homogeneous Transformation Matrices & 3D Vector Algebra (Numba @njit).

Provides explicit 4x4 matrix operations (camera-to-world transform, inverse perspective
projection, matrix-matrix & matrix-vector multiplication) and 3D vector dot/cross
products required by UAS Tema 3 (HPC Matrix Computation).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(fastmath=True, cache=True)
def vec3_dot(ax: float, ay: float, az: float, bx: float, by: float, bz: float) -> float:
    return ax * bx + ay * by + az * bz


@njit(fastmath=True, cache=True)
def vec3_cross(
    ax: float, ay: float, az: float, bx: float, by: float, bz: float
) -> tuple[float, float, float]:
    return (
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    )


@njit(fastmath=True, cache=True)
def vec3_normalize(x: float, y: float, z: float) -> tuple[float, float, float]:
    inv_len = 1.0 / math.sqrt(x * x + y * y + z * z + 1e-16)
    return x * inv_len, y * inv_len, z * inv_len


@njit(fastmath=True, cache=True)
def mat4_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two 4x4 float64 matrices C = A * B."""
    out = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            acc = 0.0
            for k in range(4):
                acc += a[i, k] * b[k, j]
            out[i, j] = acc
    return out


@njit(fastmath=True, cache=True)
def mat4_mul_point(m: np.ndarray, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Transform a 3D homogeneous point (x, y, z, 1) by a 4x4 matrix with perspective divide."""
    rx = m[0, 0] * x + m[0, 1] * y + m[0, 2] * z + m[0, 3]
    ry = m[1, 0] * x + m[1, 1] * y + m[1, 2] * z + m[1, 3]
    rz = m[2, 0] * x + m[2, 1] * y + m[2, 2] * z + m[2, 3]
    rw = m[3, 0] * x + m[3, 1] * y + m[3, 2] * z + m[3, 3]
    if abs(rw) > 1e-12:
        inv_w = 1.0 / rw
        return rx * inv_w, ry * inv_w, rz * inv_w
    return rx, ry, rz


@njit(fastmath=True, cache=True)
def mat4_mul_dir(m: np.ndarray, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Transform a 3D direction vector (x, y, z, 0) by the upper-left 3x3 of a 4x4 matrix."""
    rx = m[0, 0] * x + m[0, 1] * y + m[0, 2] * z
    ry = m[1, 0] * x + m[1, 1] * y + m[1, 2] * z
    rz = m[2, 0] * x + m[2, 1] * y + m[2, 2] * z
    return rx, ry, rz


def build_camera_matrices(
    eye: list[float],
    target: list[float],
    up: list[float],
    fov_deg: float,
    aspect: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build explicit 4x4 Camera-to-World and Inverse-Perspective Projection matrices."""
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    ux, uy, uz = float(up[0]), float(up[1]), float(up[2])

    fx, fy, fz = tx - ex, ty - ey, tz - ez
    fl = math.sqrt(fx * fx + fy * fy + fz * fz) + 1e-16
    fx, fy, fz = fx / fl, fy / fl, fz / fl

    rx = fy * uz - fz * uy
    ry = fz * ux - fx * uz
    rz = fx * uy - fy * ux
    rl = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-16
    rx, ry, rz = rx / rl, ry / rl, rz / rl

    tux = ry * fz - rz * fy
    tuy = rz * fx - rx * fz
    tuz = rx * fy - ry * fx

    cam_to_world = np.array(
        [
            [rx, tux, -fx, ex],
            [ry, tuy, -fy, ey],
            [rz, tuz, -fz, ez],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    tan_half_fov = math.tan(math.radians(fov_deg) * 0.5)
    inv_proj = np.array(
        [
            [aspect * tan_half_fov, 0.0, 0.0, 0.0],
            [0.0, tan_half_fov, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    ray_matrix = cam_to_world @ inv_proj
    return cam_to_world, ray_matrix


@njit(fastmath=True, cache=True)
def aces_tonemap_u8(val: float) -> int:
    """ACES Filmic tone mapping + sRGB gamma correction -> uint8 [0, 255]."""
    if val < 0.0:
        val = 0.0
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    mapped = (val * (a * val + b)) / (val * (c * val + d) + e)
    if mapped < 0.0:
        mapped = 0.0
    elif mapped > 1.0:
        mapped = 1.0
    gamma = math.pow(mapped, 1.0 / 2.2)
    iv = int(gamma * 255.0 + 0.5)
    if iv < 0:
        return 0
    if iv > 255:
        return 255
    return iv
