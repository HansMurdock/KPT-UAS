"""Numba-accelerated 3D Mandelbulb & Mandelbrot Fractal + Matrix Convolution Kernel (Opsi B).

Features:
- 3D Mandelbulb (power-8 triplex hypercomplex distance estimator) ray-marched through
  an explicit 4x4 camera transformation matrix with surface normal shading & ambient occlusion.
- Deep Mandelbrot smooth-escape complex iteration with cosmic cosine palette.
- Seamless tile-boundary Matrix Convolution post-processing using a 2-pixel halo:
    1) 5x5 Gaussian Bloom Convolution Matrix
    2) 3x3 Unsharp/Sharpen Convolution Matrix
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit, prange

from src.kernel.math4x4 import (
    aces_tonemap_u8,
    build_camera_matrices,
    mat4_mul_dir,
    vec3_normalize,
)


@njit(fastmath=True, cache=True)
def _mandelbulb_de(
    px: float,
    py: float,
    pz: float,
    power: float,
    max_iter: int,
    bailout: float,
) -> tuple[float, float]:
    """Distance Estimator for the 3D Mandelbulb fractal; returns (distance, orbit_trap)."""
    zx = px
    zy = py
    zz = pz
    dr = 1.0
    r = 0.0
    trap = 1e6

    for _ in range(max_iter):
        r = math.sqrt(zx * zx + zy * zy + zz * zz)
        if r < trap:
            trap = r
        if r > bailout:
            break

        inv_r = 1.0 / (r + 1e-12)
        cos_theta = zz * inv_r
        if cos_theta < -1.0:
            cos_theta = -1.0
        elif cos_theta > 1.0:
            cos_theta = 1.0
        theta = math.acos(cos_theta)
        phi = math.atan2(zy, zx)

        dr = math.pow(r, power - 1.0) * power * dr + 1.0

        zr = math.pow(r, power)
        theta *= power
        phi *= power

        sin_t = math.sin(theta)
        zx = zr * sin_t * math.cos(phi) + px
        zy = zr * sin_t * math.sin(phi) + py
        zz = zr * math.cos(theta) + pz

    if r < 1e-8:
        return 0.0, trap
    return 0.5 * math.log(r) * r / dr, trap


@njit(fastmath=True, cache=True)
def _mandelbulb_normal(
    px: float,
    py: float,
    pz: float,
    power: float,
    max_iter: int,
    bailout: float,
    eps: float,
) -> tuple[float, float, float]:
    d1, _ = _mandelbulb_de(px + eps, py, pz, power, max_iter, bailout)
    d2, _ = _mandelbulb_de(px - eps, py, pz, power, max_iter, bailout)
    d3, _ = _mandelbulb_de(px, py + eps, pz, power, max_iter, bailout)
    d4, _ = _mandelbulb_de(px, py - eps, pz, power, max_iter, bailout)
    d5, _ = _mandelbulb_de(px, py, pz + eps, power, max_iter, bailout)
    d6, _ = _mandelbulb_de(px, py, pz - eps, power, max_iter, bailout)
    return vec3_normalize(d1 - d2, d3 - d4, d5 - d6)


@njit(fastmath=True, cache=True)
def _cosmic_palette(t: float) -> tuple[float, float, float]:
    """Smooth trigonometric cosmic nebula palette."""
    two_pi = 6.283185307179586
    r = 0.52 + 0.48 * math.cos(two_pi * (1.0 * t + 0.02))
    g = 0.46 + 0.46 * math.cos(two_pi * (1.0 * t + 0.22))
    b = 0.56 + 0.44 * math.cos(two_pi * (1.0 * t + 0.52))
    return r, g, b


@njit(parallel=True, fastmath=True, cache=True)
def _render_mandelbulb_hdr(
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
    pad: int,
    cam_pos: np.ndarray,
    ray_matrix: np.ndarray,
    power: float,
    max_steps: int,
    max_iter: int,
    bailout: float,
    epsilon: float,
    max_dist: float,
) -> np.ndarray:
    """Compute HDR float64 buffer (tile_h + 2*pad, tile_w + 2*pad, 3) for 3D Mandelbulb."""
    buf_h = tile_h + 2 * pad
    buf_w = tile_w + 2 * pad
    hdr = np.empty((buf_h, buf_w, 3), dtype=np.float64)

    ox, oy, oz = cam_pos[0], cam_pos[1], cam_pos[2]
    inv_w = 1.0 / float(full_w)
    inv_h = 1.0 / float(full_h)

    # Key & rim lights
    l1x, l1y, l1z = vec3_normalize(1.4, 2.2, 1.8)
    l2x, l2y, l2z = vec3_normalize(-2.0, -0.6, 1.2)

    for ly in prange(buf_h):
        py_global = tile_y + ly - pad
        for lx in range(buf_w):
            px_global = tile_x + lx - pad
            ndc_x = 2.0 * ((px_global + 0.5) * inv_w) - 1.0
            ndc_y = 1.0 - 2.0 * ((py_global + 0.5) * inv_h)

            dx, dy, dz = mat4_mul_dir(ray_matrix, ndc_x, ndc_y, 1.0)
            dx, dy, dz = vec3_normalize(dx, dy, dz)

            # Bounding sphere early-skip for rays far from Mandelbulb (radius 1.85)
            b_sph = ox * dx + oy * dy + oz * dz
            c_sph = ox * ox + oy * oy + oz * oz - 3.4225
            disc = b_sph * b_sph - c_sph

            t = 0.0
            hit = False
            steps_taken = 0
            min_orbit = 1e6
            min_de = 1e6

            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                t_enter = max(0.0, -b_sph - sqrt_d)
                t_exit = min(max_dist, -b_sph + sqrt_d)
                t = t_enter
                if t_exit > t_enter:
                    for step in range(max_steps):
                        steps_taken = step
                        px = ox + t * dx
                        py = oy + t * dy
                        pz = oz + t * dz
                        dist, trap = _mandelbulb_de(px, py, pz, power, max_iter, bailout)
                        if dist < min_de:
                            min_de = dist
                        if dist < epsilon:
                            hit = True
                            min_orbit = trap
                            break
                        t += dist * 0.88
                        if t > t_exit:
                            break

            if hit:
                px = ox + t * dx
                py = oy + t * dy
                pz = oz + t * dz
                nx, ny, nz = _mandelbulb_normal(
                    px, py, pz, power, max_iter, bailout, epsilon * 1.5
                )

                # Ambient occlusion approximated from ray marching step density
                ao = 1.0 - (float(steps_taken) / float(max_steps))
                ao = max(0.08, ao * ao)

                # Orbit-trap iridescent color
                cr, cg, cb = _cosmic_palette(min_orbit * 0.65 + 0.12)

                # Key light (warm gold)
                d1 = max(0.0, nx * l1x + ny * l1y + nz * l1z)
                h1x, h1y, h1z = vec3_normalize(l1x - dx, l1y - dy, l1z - dz)
                s1 = math.pow(max(0.0, nx * h1x + ny * h1y + nz * h1z), 48.0)

                # Rim light (cyan-violet)
                d2 = max(0.0, nx * l2x + ny * l2y + nz * l2z)
                fresnel = math.pow(1.0 - max(0.0, -(nx * dx + ny * dy + nz * dz)), 3.0)

                r = ao * (0.14 * cr + cr * (1.15 * d1 + 0.45 * d2)) + s1 * 0.95 + fresnel * 0.35
                g = ao * (0.14 * cg + cg * (1.05 * d1 + 0.65 * d2)) + s1 * 0.88 + fresnel * 0.55
                b = ao * (0.16 * cb + cb * (0.95 * d1 + 0.95 * d2)) + s1 * 0.78 + fresnel * 0.85

                hdr[ly, lx, 0] = r
                hdr[ly, lx, 1] = g
                hdr[ly, lx, 2] = b
            else:
                # Deep space cosmic gradient + subtle silhouette glow
                glow = 0.0
                if min_de < 0.25:
                    glow = math.exp(-min_de * 16.0) * 0.65
                bg_t = 0.5 * (dy + 1.0)
                hdr[ly, lx, 0] = 0.015 + 0.03 * bg_t + glow * 0.28
                hdr[ly, lx, 1] = 0.020 + 0.04 * bg_t + glow * 0.58
                hdr[ly, lx, 2] = 0.055 + 0.11 * bg_t + glow * 0.95

    return hdr


@njit(parallel=True, fastmath=True, cache=True)
def _render_mandelbrot_hdr(
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
    pad: int,
    center_re: float,
    center_im: float,
    zoom: float,
    max_iter: int,
) -> np.ndarray:
    """Compute HDR float64 buffer (tile_h + 2*pad, tile_w + 2*pad, 3) for Deep Mandelbrot."""
    buf_h = tile_h + 2 * pad
    buf_w = tile_w + 2 * pad
    hdr = np.empty((buf_h, buf_w, 3), dtype=np.float64)

    aspect = float(full_w) / float(full_h)
    scale_y = 3.0 / zoom
    scale_x = scale_y * aspect
    inv_w = 1.0 / float(full_w)
    inv_h = 1.0 / float(full_h)
    log2_val = math.log(2.0)

    for ly in prange(buf_h):
        py_global = tile_y + ly - pad
        ci = center_im + (0.5 - (py_global + 0.5) * inv_h) * scale_y
        for lx in range(buf_w):
            px_global = tile_x + lx - pad
            cr = center_re + ((px_global + 0.5) * inv_w - 0.5) * scale_x

            zr = 0.0
            zi = 0.0
            it = 0
            zr2 = 0.0
            zi2 = 0.0
            while it < max_iter and (zr2 + zi2) <= 256.0:
                zi = 2.0 * zr * zi + ci
                zr = zr2 - zi2 + cr
                zr2 = zr * zr
                zi2 = zi * zi
                it += 1

            if it >= max_iter:
                hdr[ly, lx, 0] = 0.012
                hdr[ly, lx, 1] = 0.014
                hdr[ly, lx, 2] = 0.028
            else:
                mod = math.sqrt(zr2 + zi2)
                nu = float(it) + 1.0 - math.log(math.log(mod + 1e-12) / log2_val) / log2_val
                t = nu * 0.032
                r, g, b = _cosmic_palette(t)
                # Subtle luminosity boost near intricate boundary filaments
                edge_boost = 0.72 + 0.75 * math.sin(nu * 0.14) ** 2
                hdr[ly, lx, 0] = r * edge_boost
                hdr[ly, lx, 1] = g * edge_boost
                hdr[ly, lx, 2] = b * edge_boost

    return hdr


@njit(parallel=True, fastmath=True, cache=True)
def _apply_matrix_convolution_and_tonemap(
    hdr: np.ndarray,
    pad: int,
    apply_conv: bool,
    sharpen_strength: float,
    bloom_strength: float,
    bloom_threshold: float,
) -> np.ndarray:
    """Apply 5x5 Gaussian Bloom + 3x3 Sharpen matrix convolution and ACES tone mapping.

    Because `hdr` includes a `pad = 2` halo around the tile, every interior pixel uses exact
    neighboring samples — guaranteeing zero seams across distributed tile boundaries.
    """
    buf_h = hdr.shape[0]
    buf_w = hdr.shape[1]
    tile_h = buf_h - 2 * pad
    tile_w = buf_w - 2 * pad
    out = np.empty((tile_h, tile_w, 3), dtype=np.uint8)

    if not apply_conv or pad < 2:
        for y in prange(tile_h):
            sy = y + pad
            for x in range(tile_w):
                sx = x + pad
                out[y, x, 0] = aces_tonemap_u8(hdr[sy, sx, 0])
                out[y, x, 1] = aces_tonemap_u8(hdr[sy, sx, 1])
                out[y, x, 2] = aces_tonemap_u8(hdr[sy, sx, 2])
        return out

    # 5x5 Binomial/Gaussian Bloom Kernel (sum = 256)
    g_weights = np.array(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        dtype=np.float64,
    ) / 256.0

    for y in prange(tile_h):
        sy = y + pad
        for x in range(tile_w):
            sx = x + pad

            # 1) 3x3 Sharpen Matrix Convolution:
            #    [ 0, -s,     0 ]
            #    [-s, 1+4s,  -s ]
            #    [ 0, -s,     0 ]
            c_r = hdr[sy, sx, 0]
            c_g = hdr[sy, sx, 1]
            c_b = hdr[sy, sx, 2]

            lap_r = (
                4.0 * c_r
                - hdr[sy - 1, sx, 0]
                - hdr[sy + 1, sx, 0]
                - hdr[sy, sx - 1, 0]
                - hdr[sy, sx + 1, 0]
            )
            lap_g = (
                4.0 * c_g
                - hdr[sy - 1, sx, 1]
                - hdr[sy + 1, sx, 1]
                - hdr[sy, sx - 1, 1]
                - hdr[sy, sx + 1, 1]
            )
            lap_b = (
                4.0 * c_b
                - hdr[sy - 1, sx, 2]
                - hdr[sy + 1, sx, 2]
                - hdr[sy, sx - 1, 2]
                - hdr[sy, sx + 1, 2]
            )

            sh_r = max(0.0, c_r + sharpen_strength * lap_r)
            sh_g = max(0.0, c_g + sharpen_strength * lap_g)
            sh_b = max(0.0, c_b + sharpen_strength * lap_b)

            # 2) 5x5 Gaussian Bloom Matrix Convolution (high-luminance extract)
            bl_r = 0.0
            bl_g = 0.0
            bl_b = 0.0
            for ky in range(-2, 3):
                for kx in range(-2, 3):
                    w = g_weights[ky + 2, kx + 2]
                    pr = hdr[sy + ky, sx + kx, 0]
                    pg = hdr[sy + ky, sx + kx, 1]
                    pb = hdr[sy + ky, sx + kx, 2]
                    lum = 0.2126 * pr + 0.7152 * pg + 0.0722 * pb
                    if lum > bloom_threshold:
                        excess = (lum - bloom_threshold) / (lum + 1e-6)
                        bl_r += w * pr * excess
                        bl_g += w * pg * excess
                        bl_b += w * pb * excess

            out[y, x, 0] = aces_tonemap_u8(sh_r + bloom_strength * bl_r)
            out[y, x, 1] = aces_tonemap_u8(sh_g + bloom_strength * bl_g)
            out[y, x, 2] = aces_tonemap_u8(sh_b + bloom_strength * bl_b)

    return out


def render_mandelbulb_tile(
    scene_cfg: dict[str, Any],
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """High-level entry point to render one 3D Mandelbulb + Matrix Convolution tile."""
    cam = scene_cfg["camera"]
    aspect = float(full_w) / float(full_h)
    cam_to_world, ray_matrix = build_camera_matrices(
        eye=cam["eye"],
        target=cam["target"],
        up=cam["up"],
        fov_deg=float(cam.get("fov_deg", 42.0)),
        aspect=aspect,
    )
    cam_pos = np.array(cam_to_world[:3, 3], dtype=np.float64)

    frac = scene_cfg.get("fractal", {})
    conv = scene_cfg.get("convolution", {})
    apply_conv = bool(conv.get("enabled", True))
    pad = 2 if apply_conv else 0

    hdr = _render_mandelbulb_hdr(
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        full_w,
        full_h,
        pad,
        cam_pos,
        ray_matrix,
        float(frac.get("power", 8.0)),
        int(frac.get("max_ray_steps", 90)),
        int(frac.get("max_iterations", 10)),
        float(frac.get("bailout", 2.0)),
        float(frac.get("epsilon", 0.0012)),
        float(frac.get("max_dist", 6.0)),
    )
    return _apply_matrix_convolution_and_tonemap(
        hdr,
        pad,
        apply_conv,
        float(conv.get("sharpen_strength", 0.42)),
        float(conv.get("bloom_strength", 0.34)),
        float(conv.get("bloom_threshold", 0.62)),
    )


def render_mandelbrot_tile(
    scene_cfg: dict[str, Any],
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """High-level entry point to render one Deep Mandelbrot + Matrix Convolution tile."""
    frac = scene_cfg.get("fractal", {})
    conv = scene_cfg.get("convolution", {})
    apply_conv = bool(conv.get("enabled", True))
    pad = 2 if apply_conv else 0

    hdr = _render_mandelbrot_hdr(
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        full_w,
        full_h,
        pad,
        float(frac.get("center_re", -0.743643887037151)),
        float(frac.get("center_im", 0.13182590420533)),
        float(frac.get("zoom", 65.0)),
        int(frac.get("max_iterations", 480)),
    )
    return _apply_matrix_convolution_and_tonemap(
        hdr,
        pad,
        apply_conv,
        float(conv.get("sharpen_strength", 0.55)),
        float(conv.get("bloom_strength", 0.42)),
        float(conv.get("bloom_threshold", 0.58)),
    )
