"""Numba-accelerated 3D Ray Tracing Compute Kernel (Opsi A — Cetak Biru).

Features:
- Explicit 4x4 Camera Transformation & Inverse Perspective Projection Matrices
- Analytical Ray-Sphere & Ray-Plane (reflective checkerboard floor) intersections
- Multi-light Phong Illumination + Shadows (with partial caustic transmission through glass)
- Iterative Stack-Based Multi-Bounce Reflection & Fresnel Dielectric Glass Refraction
- Deterministic Stratified Anti-Aliasing (Supersampling)
- Multi-core local parallelism via Numba @njit(parallel=True) + prange (OpenMP equivalent)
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
    vec3_dot,
    vec3_normalize,
)


@njit(fastmath=True, cache=True)
def _sample_sky(
    dx: float,
    dy: float,
    dz: float,
    sky_horizon: np.ndarray,
    sky_zenith: np.ndarray,
    sun_dir: np.ndarray,
    sun_color: np.ndarray,
) -> tuple[float, float, float]:
    t = 0.5 * (dy + 1.0)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    t_pow = math.pow(t, 0.72)

    r = (1.0 - t_pow) * sky_horizon[0] + t_pow * sky_zenith[0]
    g = (1.0 - t_pow) * sky_horizon[1] + t_pow * sky_zenith[1]
    b = (1.0 - t_pow) * sky_horizon[2] + t_pow * sky_zenith[2]

    sun_dot = vec3_dot(dx, dy, dz, sun_dir[0], sun_dir[1], sun_dir[2])
    if sun_dot > 0.0:
        glow = math.pow(sun_dot, 18.0) * 0.42
        disc = math.pow(sun_dot, 420.0) * 2.8
        total_sun = glow + disc
        r += sun_color[0] * total_sun
        g += sun_color[1] * total_sun
        b += sun_color[2] * total_sun

    return r, g, b


@njit(fastmath=True, cache=True)
def _intersect_scene(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    spheres_geom: np.ndarray,
    floor_enabled: bool,
    floor_y: float,
) -> tuple[float, int]:
    """Return (closest_t, hit_id). hit_id >= 0: sphere index, -2: floor, -1: sky."""
    min_t = 1e20
    hit_id = -1

    n_spheres = spheres_geom.shape[0]
    for i in range(n_spheres):
        cx = spheres_geom[i, 0]
        cy = spheres_geom[i, 1]
        cz = spheres_geom[i, 2]
        rad = spheres_geom[i, 3]

        ocx = ox - cx
        ocy = oy - cy
        ocz = oz - cz

        b = ocx * dx + ocy * dy + ocz * dz
        c = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad
        disc = b * b - c
        if disc > 0.0:
            sqrt_d = math.sqrt(disc)
            t = -b - sqrt_d
            if t < 1e-4:
                t = -b + sqrt_d
            if 1e-4 < t < min_t:
                min_t = t
                hit_id = i

    if floor_enabled and abs(dy) > 1e-6:
        t_floor = (floor_y - oy) / dy
        if 1e-4 < t_floor < min_t:
            hx = ox + t_floor * dx
            hz = oz + t_floor * dz
            if hx * hx + hz * hz < 6400.0:
                min_t = t_floor
                hit_id = -2

    return min_t, hit_id


@njit(fastmath=True, cache=True)
def _is_shadowed(
    px: float,
    py: float,
    pz: float,
    lx: float,
    ly: float,
    lz: float,
    light_dist: float,
    spheres_geom: np.ndarray,
    spheres_mat: np.ndarray,
) -> float:
    """Return shadow visibility factor in [0.0, 1.0]."""
    visibility = 1.0
    n_spheres = spheres_geom.shape[0]
    for i in range(n_spheres):
        cx = spheres_geom[i, 0]
        cy = spheres_geom[i, 1]
        cz = spheres_geom[i, 2]
        rad = spheres_geom[i, 3]

        ocx = px - cx
        ocy = py - cy
        ocz = pz - cz
        b = ocx * lx + ocy * ly + ocz * lz
        c = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad
        disc = b * b - c
        if disc > 0.0:
            sqrt_d = math.sqrt(disc)
            t = -b - sqrt_d
            if t < 1e-4:
                t = -b + sqrt_d
            if 1e-4 < t < light_dist:
                transp = spheres_mat[i, 8]
                if transp > 0.1:
                    visibility *= 0.45 * transp
                else:
                    return 0.0
    return visibility


@njit(fastmath=True, cache=True)
def _trace_ray_iterative(
    root_ox: float,
    root_oy: float,
    root_oz: float,
    root_dx: float,
    root_dy: float,
    root_dz: float,
    max_bounces: int,
    spheres_geom: np.ndarray,
    spheres_mat: np.ndarray,
    lights: np.ndarray,
    floor_enabled: bool,
    floor_params: np.ndarray,
    sky_horizon: np.ndarray,
    sky_zenith: np.ndarray,
    sun_dir: np.ndarray,
    sun_color: np.ndarray,
) -> tuple[float, float, float]:
    """Iterative stack-based Whitted Ray Tracer supporting reflection + Fresnel refraction."""
    MAX_STACK = 24
    st_ox = np.empty(MAX_STACK, dtype=np.float64)
    st_oy = np.empty(MAX_STACK, dtype=np.float64)
    st_oz = np.empty(MAX_STACK, dtype=np.float64)
    st_dx = np.empty(MAX_STACK, dtype=np.float64)
    st_dy = np.empty(MAX_STACK, dtype=np.float64)
    st_dz = np.empty(MAX_STACK, dtype=np.float64)
    st_wr = np.empty(MAX_STACK, dtype=np.float64)
    st_wg = np.empty(MAX_STACK, dtype=np.float64)
    st_wb = np.empty(MAX_STACK, dtype=np.float64)
    st_depth = np.empty(MAX_STACK, dtype=np.int64)

    st_ox[0] = root_ox
    st_oy[0] = root_oy
    st_oz[0] = root_oz
    st_dx[0] = root_dx
    st_dy[0] = root_dy
    st_dz[0] = root_dz
    st_wr[0] = 1.0
    st_wg[0] = 1.0
    st_wb[0] = 1.0
    st_depth[0] = 0
    sp = 1

    acc_r = 0.0
    acc_g = 0.0
    acc_b = 0.0

    floor_y = floor_params[0]
    n_lights = lights.shape[0]

    while sp > 0:
        sp -= 1
        ox = st_ox[sp]
        oy = st_oy[sp]
        oz = st_oz[sp]
        dx = st_dx[sp]
        dy = st_dy[sp]
        dz = st_dz[sp]
        wr = st_wr[sp]
        wg = st_wg[sp]
        wb = st_wb[sp]
        depth = st_depth[sp]

        if wr < 0.008 and wg < 0.008 and wb < 0.008:
            continue

        t, hit_id = _intersect_scene(
            ox, oy, oz, dx, dy, dz, spheres_geom, floor_enabled, floor_y
        )

        if hit_id == -1:
            sr, sg, sb = _sample_sky(
                dx, dy, dz, sky_horizon, sky_zenith, sun_dir, sun_color
            )
            acc_r += wr * sr
            acc_g += wg * sg
            acc_b += wb * sb
            continue

        px = ox + t * dx
        py = oy + t * dy
        pz = oz + t * dz

        if hit_id == -2:
            nx, ny, nz = 0.0, 1.0, 0.0
            scale = floor_params[7]
            chk = (int(math.floor(px * scale)) + int(math.floor(pz * scale))) & 1
            if chk == 0:
                cr, cg, cb = floor_params[1], floor_params[2], floor_params[3]
            else:
                cr, cg, cb = floor_params[4], floor_params[5], floor_params[6]

            dist_fog = 1.0 - math.exp(-0.00045 * t * t)
            refl = floor_params[8] * (1.0 - 0.65 * dist_fog)
            spec_k = floor_params[9]
            shininess = floor_params[10]

            local_r = 0.12 * cr
            local_g = 0.12 * cg
            local_b = 0.12 * cb

            for li in range(n_lights):
                lx = lights[li, 0] - px
                ly = lights[li, 1] - py
                lz = lights[li, 2] - pz
                ldist = math.sqrt(lx * lx + ly * ly + lz * lz) + 1e-12
                inv_ld = 1.0 / ldist
                lx *= inv_ld
                ly *= inv_ld
                lz *= inv_ld

                ndotl = nx * lx + ny * ly + nz * lz
                if ndotl > 0.0:
                    vis = _is_shadowed(
                        px + nx * 1e-3,
                        py + ny * 1e-3,
                        pz + nz * 1e-3,
                        lx,
                        ly,
                        lz,
                        ldist,
                        spheres_geom,
                        spheres_mat,
                    )
                    if vis > 0.0:
                        l_int = lights[li, 6] * vis
                        lr = lights[li, 3] * l_int
                        lg = lights[li, 4] * l_int
                        lb = lights[li, 5] * l_int

                        local_r += cr * lr * ndotl * 0.82
                        local_g += cg * lg * ndotl * 0.82
                        local_b += cb * lb * ndotl * 0.82

                        hx, hy, hz = vec3_normalize(lx - dx, ly - dy, lz - dz)
                        ndoth = nx * hx + ny * hy + nz * hz
                        if ndoth > 0.0:
                            sp_val = math.pow(ndoth, shininess) * spec_k
                            local_r += lr * sp_val
                            local_g += lg * sp_val
                            local_b += lb * sp_val

            local_r = (1.0 - dist_fog) * local_r + dist_fog * sky_horizon[0] * 0.85
            local_g = (1.0 - dist_fog) * local_g + dist_fog * sky_horizon[1] * 0.85
            local_b = (1.0 - dist_fog) * local_b + dist_fog * sky_horizon[2] * 0.85

            acc_r += wr * (1.0 - refl) * local_r
            acc_g += wg * (1.0 - refl) * local_g
            acc_b += wb * (1.0 - refl) * local_b

            if refl > 0.01 and depth < max_bounces and sp < MAX_STACK:
                dot_dn = dx * nx + dy * ny + dz * nz
                rx = dx - 2.0 * dot_dn * nx
                ry = dy - 2.0 * dot_dn * ny
                rz = dz - 2.0 * dot_dn * nz
                st_ox[sp] = px + nx * 1e-3
                st_oy[sp] = py + ny * 1e-3
                st_oz[sp] = pz + nz * 1e-3
                st_dx[sp] = rx
                st_dy[sp] = ry
                st_dz[sp] = rz
                st_wr[sp] = wr * refl
                st_wg[sp] = wg * refl
                st_wb[sp] = wb * refl
                st_depth[sp] = depth + 1
                sp += 1
            continue

        cx = spheres_geom[hit_id, 0]
        cy = spheres_geom[hit_id, 1]
        cz = spheres_geom[hit_id, 2]
        inv_r = 1.0 / spheres_geom[hit_id, 3]
        nx = (px - cx) * inv_r
        ny = (py - cy) * inv_r
        nz = (pz - cz) * inv_r

        front_face = (dx * nx + dy * ny + dz * nz) < 0.0
        if not front_face:
            nx = -nx
            ny = -ny
            nz = -nz

        cr = spheres_mat[hit_id, 0]
        cg = spheres_mat[hit_id, 1]
        cb = spheres_mat[hit_id, 2]
        k_amb = spheres_mat[hit_id, 3]
        k_diff = spheres_mat[hit_id, 4]
        k_spec = spheres_mat[hit_id, 5]
        shininess = spheres_mat[hit_id, 6]
        refl = spheres_mat[hit_id, 7]
        transp = spheres_mat[hit_id, 8]
        ior = spheres_mat[hit_id, 9]

        local_r = k_amb * cr
        local_g = k_amb * cg
        local_b = k_amb * cb

        for li in range(n_lights):
            lx = lights[li, 0] - px
            ly = lights[li, 1] - py
            lz = lights[li, 2] - pz
            ldist = math.sqrt(lx * lx + ly * ly + lz * lz) + 1e-12
            inv_ld = 1.0 / ldist
            lx *= inv_ld
            ly *= inv_ld
            lz *= inv_ld

            ndotl = nx * lx + ny * ly + nz * lz
            if ndotl > 0.0:
                vis = _is_shadowed(
                    px + nx * 1e-3,
                    py + ny * 1e-3,
                    pz + nz * 1e-3,
                    lx,
                    ly,
                    lz,
                    ldist,
                    spheres_geom,
                    spheres_mat,
                )
                if vis > 0.0:
                    l_int = lights[li, 6] * vis
                    lr = lights[li, 3] * l_int
                    lg = lights[li, 4] * l_int
                    lb = lights[li, 5] * l_int

                    local_r += cr * lr * (k_diff * ndotl)
                    local_g += cg * lg * (k_diff * ndotl)
                    local_b += cb * lb * (k_diff * ndotl)

                    hx, hy, hz = vec3_normalize(lx - dx, ly - dy, lz - dz)
                    ndoth = nx * hx + ny * hy + nz * hz
                    if ndoth > 0.0:
                        sp_val = math.pow(ndoth, shininess) * k_spec
                        local_r += lr * sp_val
                        local_g += lg * sp_val
                        local_b += lb * sp_val

        if transp > 0.01 and depth < max_bounces:
            cos_theta = -(dx * nx + dy * ny + dz * nz)
            if cos_theta < 0.0:
                cos_theta = 0.0
            elif cos_theta > 1.0:
                cos_theta = 1.0

            eta = (1.0 / ior) if front_face else ior
            r0 = (1.0 - ior) / (1.0 + ior)
            r0 = r0 * r0
            fresnel = r0 + (1.0 - r0) * math.pow(1.0 - cos_theta, 5.0)
            fresnel = max(fresnel, refl * 0.5)

            acc_r += wr * (1.0 - transp) * local_r + wr * 0.25 * local_r
            acc_g += wg * (1.0 - transp) * local_g + wg * 0.25 * local_g
            acc_b += wb * (1.0 - transp) * local_b + wb * 0.25 * local_b

            dot_dn = dx * nx + dy * ny + dz * nz
            rx = dx - 2.0 * dot_dn * nx
            ry = dy - 2.0 * dot_dn * ny
            rz = dz - 2.0 * dot_dn * nz

            sin2_t = eta * eta * (1.0 - cos_theta * cos_theta)
            if sin2_t > 1.0:
                if sp < MAX_STACK:
                    st_ox[sp] = px + nx * 1e-3
                    st_oy[sp] = py + ny * 1e-3
                    st_oz[sp] = pz + nz * 1e-3
                    st_dx[sp] = rx
                    st_dy[sp] = ry
                    st_dz[sp] = rz
                    st_wr[sp] = wr * transp
                    st_wg[sp] = wg * transp
                    st_wb[sp] = wb * transp
                    st_depth[sp] = depth + 1
                    sp += 1
            else:
                cos_t = math.sqrt(1.0 - sin2_t)
                tx_dir = eta * dx + (eta * cos_theta - cos_t) * nx
                ty_dir = eta * dy + (eta * cos_theta - cos_t) * ny
                tz_dir = eta * dz + (eta * cos_theta - cos_t) * nz
                tx_dir, ty_dir, tz_dir = vec3_normalize(tx_dir, ty_dir, tz_dir)

                refr_w = transp * (1.0 - fresnel)
                if sp < MAX_STACK:
                    st_ox[sp] = px - nx * 1e-3
                    st_oy[sp] = py - ny * 1e-3
                    st_oz[sp] = pz - nz * 1e-3
                    st_dx[sp] = tx_dir
                    st_dy[sp] = ty_dir
                    st_dz[sp] = tz_dir
                    st_wr[sp] = wr * refr_w * (0.2 + 0.8 * cr)
                    st_wg[sp] = wg * refr_w * (0.2 + 0.8 * cg)
                    st_wb[sp] = wb * refr_w * (0.2 + 0.8 * cb)
                    st_depth[sp] = depth + 1
                    sp += 1

                if sp < MAX_STACK and fresnel > 0.02:
                    st_ox[sp] = px + nx * 1e-3
                    st_oy[sp] = py + ny * 1e-3
                    st_oz[sp] = pz + nz * 1e-3
                    st_dx[sp] = rx
                    st_dy[sp] = ry
                    st_dz[sp] = rz
                    st_wr[sp] = wr * fresnel
                    st_wg[sp] = wg * fresnel
                    st_wb[sp] = wb * fresnel
                    st_depth[sp] = depth + 1
                    sp += 1
        else:
            direct_w = 1.0 - refl
            acc_r += wr * direct_w * local_r
            acc_g += wg * direct_w * local_g
            acc_b += wb * direct_w * local_b

            if refl > 0.01 and depth < max_bounces and sp < MAX_STACK:
                dot_dn = dx * nx + dy * ny + dz * nz
                rx = dx - 2.0 * dot_dn * nx
                ry = dy - 2.0 * dot_dn * ny
                rz = dz - 2.0 * dot_dn * nz
                tint_r = 0.45 + 0.55 * cr
                tint_g = 0.45 + 0.55 * cg
                tint_b = 0.45 + 0.55 * cb
                st_ox[sp] = px + nx * 1e-3
                st_oy[sp] = py + ny * 1e-3
                st_oz[sp] = pz + nz * 1e-3
                st_dx[sp] = rx
                st_dy[sp] = ry
                st_dz[sp] = rz
                st_wr[sp] = wr * refl * tint_r
                st_wg[sp] = wg * refl * tint_g
                st_wb[sp] = wb * refl * tint_b
                st_depth[sp] = depth + 1
                sp += 1

    return acc_r, acc_g, acc_b


@njit(parallel=True, fastmath=True, cache=True)
def _render_raytrace_tile_kernel(
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
    spp: int,
    max_bounces: int,
    cam_pos: np.ndarray,
    ray_matrix: np.ndarray,
    spheres_geom: np.ndarray,
    spheres_mat: np.ndarray,
    lights: np.ndarray,
    floor_enabled: bool,
    floor_params: np.ndarray,
    sky_horizon: np.ndarray,
    sky_zenith: np.ndarray,
    sun_dir: np.ndarray,
    sun_color: np.ndarray,
) -> np.ndarray:
    """Render a (tile_h, tile_w, 3) uint8 RGB tile using 4x4 camera matrix ray projection."""
    out = np.empty((tile_h, tile_w, 3), dtype=np.uint8)

    ox = cam_pos[0]
    oy = cam_pos[1]
    oz = cam_pos[2]

    inv_w = 1.0 / float(full_w)
    inv_h = 1.0 / float(full_h)

    if spp <= 1:
        n_samples = 1
        off_x = np.array([0.5], dtype=np.float64)
        off_y = np.array([0.5], dtype=np.float64)
    elif spp == 2:
        n_samples = 2
        off_x = np.array([0.25, 0.75], dtype=np.float64)
        off_y = np.array([0.25, 0.75], dtype=np.float64)
    else:
        grid = int(math.ceil(math.sqrt(float(spp))))
        n_samples = grid * grid
        off_x = np.empty(n_samples, dtype=np.float64)
        off_y = np.empty(n_samples, dtype=np.float64)
        idx = 0
        for gy in range(grid):
            for gx in range(grid):
                off_x[idx] = (gx + 0.5) / float(grid)
                off_y[idx] = (gy + 0.5) / float(grid)
                idx += 1

    inv_samples = 1.0 / float(n_samples)

    for ly in prange(tile_h):
        py_global = tile_y + ly
        for lx in range(tile_w):
            px_global = tile_x + lx
            r_sum = 0.0
            g_sum = 0.0
            b_sum = 0.0

            for s in range(n_samples):
                ndc_x = 2.0 * ((px_global + off_x[s]) * inv_w) - 1.0
                ndc_y = 1.0 - 2.0 * ((py_global + off_y[s]) * inv_h)

                dx, dy, dz = mat4_mul_dir(ray_matrix, ndc_x, ndc_y, 1.0)
                dx, dy, dz = vec3_normalize(dx, dy, dz)

                rr, gg, bb = _trace_ray_iterative(
                    ox,
                    oy,
                    oz,
                    dx,
                    dy,
                    dz,
                    max_bounces,
                    spheres_geom,
                    spheres_mat,
                    lights,
                    floor_enabled,
                    floor_params,
                    sky_horizon,
                    sky_zenith,
                    sun_dir,
                    sun_color,
                )
                r_sum += rr
                g_sum += gg
                b_sum += bb

            out[ly, lx, 0] = aces_tonemap_u8(r_sum * inv_samples)
            out[ly, lx, 1] = aces_tonemap_u8(g_sum * inv_samples)
            out[ly, lx, 2] = aces_tonemap_u8(b_sum * inv_samples)

    return out


def pack_raytrace_scene(scene_cfg: dict[str, Any], width: int, height: int) -> tuple:
    """Convert JSON scene dict into contiguous float64 NumPy arrays for Numba."""
    cam = scene_cfg["camera"]
    aspect = float(width) / float(height)
    cam_to_world, ray_matrix = build_camera_matrices(
        eye=cam["eye"],
        target=cam["target"],
        up=cam["up"],
        fov_deg=float(cam.get("fov_deg", 45.0)),
        aspect=aspect,
    )
    cam_pos = np.array(cam_to_world[:3, 3], dtype=np.float64)

    spheres = scene_cfg.get("spheres", [])
    spheres_geom = np.zeros((len(spheres), 4), dtype=np.float64)
    spheres_mat = np.zeros((len(spheres), 10), dtype=np.float64)
    for i, sp in enumerate(spheres):
        c = sp["center"]
        spheres_geom[i, 0] = float(c[0])
        spheres_geom[i, 1] = float(c[1])
        spheres_geom[i, 2] = float(c[2])
        spheres_geom[i, 3] = float(sp["radius"])

        col = sp["color"]
        spheres_mat[i, 0] = float(col[0])
        spheres_mat[i, 1] = float(col[1])
        spheres_mat[i, 2] = float(col[2])
        spheres_mat[i, 3] = float(sp.get("ambient", 0.08))
        spheres_mat[i, 4] = float(sp.get("diffuse", 0.7))
        spheres_mat[i, 5] = float(sp.get("specular", 0.8))
        spheres_mat[i, 6] = float(sp.get("shininess", 96.0))
        spheres_mat[i, 7] = float(sp.get("reflectivity", 0.0))
        spheres_mat[i, 8] = float(sp.get("transparency", 0.0))
        spheres_mat[i, 9] = float(sp.get("ior", 1.5))

    lights_list = scene_cfg.get("lights", [])
    lights = np.zeros((len(lights_list), 7), dtype=np.float64)
    for i, lt in enumerate(lights_list):
        pos = lt["position"]
        col = lt["color"]
        lights[i, 0] = float(pos[0])
        lights[i, 1] = float(pos[1])
        lights[i, 2] = float(pos[2])
        lights[i, 3] = float(col[0])
        lights[i, 4] = float(col[1])
        lights[i, 5] = float(col[2])
        lights[i, 6] = float(lt.get("intensity", 1.0))

    floor = scene_cfg.get("floor", {})
    floor_enabled = bool(floor.get("enabled", True))
    ca = floor.get("color_a", [0.15, 0.15, 0.18])
    cb = floor.get("color_b", [0.85, 0.85, 0.88])
    floor_params = np.array(
        [
            float(floor.get("y", 0.0)),
            float(ca[0]),
            float(ca[1]),
            float(ca[2]),
            float(cb[0]),
            float(cb[1]),
            float(cb[2]),
            float(floor.get("checker_scale", 1.0)),
            float(floor.get("reflectivity", 0.25)),
            float(floor.get("specular", 0.4)),
            float(floor.get("shininess", 64.0)),
        ],
        dtype=np.float64,
    )

    sky = scene_cfg.get("sky", {})
    sky_horizon = np.array(sky.get("horizon", [0.75, 0.85, 0.98]), dtype=np.float64)
    sky_zenith = np.array(sky.get("zenith", [0.08, 0.16, 0.36]), dtype=np.float64)
    sdir = np.array(sky.get("sun_dir", [0.5, 0.6, -0.5]), dtype=np.float64)
    sdir = sdir / (np.linalg.norm(sdir) + 1e-12)
    sun_color = np.array(sky.get("sun_color", [1.0, 0.94, 0.82]), dtype=np.float64)

    return (
        cam_pos,
        ray_matrix,
        spheres_geom,
        spheres_mat,
        lights,
        floor_enabled,
        floor_params,
        sky_horizon,
        sky_zenith,
        sdir,
        sun_color,
    )


def render_raytrace_tile(
    scene_cfg: dict[str, Any],
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """High-level entry point to render one 3D Ray Tracing tile."""
    spp = int(scene_cfg.get("samples_per_pixel", 2))
    max_bounces = int(scene_cfg.get("max_bounces", 5))
    packed = pack_raytrace_scene(scene_cfg, full_w, full_h)
    return _render_raytrace_tile_kernel(
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        full_w,
        full_h,
        spp,
        max_bounces,
        *packed,
    )
