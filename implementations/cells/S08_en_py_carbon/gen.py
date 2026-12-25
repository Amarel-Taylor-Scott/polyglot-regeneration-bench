#!/usr/bin/env python3
"""Self-contained procedural animation and audio generator for S08_en_py_carbon."""

from __future__ import annotations

import math
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw


SCENE_GRID: Dict[str, object] = {
    "video": {
        "width": 540,
        "height": 960,
        "fps": 24,
        "duration_s": 4.0,
        "supersample": 3,
        "crf": "18",
        "preset": "medium",
    },
    "audio": {
        "sample_rate": 48000,
        "channels": 2,
        "master_peak": 0.72,
        "bitrate": "192k",
    },
    "timing": {
        "walk_end_s": 1.92,
        "look_start_s": 1.82,
        "look_pre_lamp_s": 2.40,
        "lamp_on_s": 2.50,
        "lamp_rise_s": 0.20,
        "wonder_settle_s": 2.95,
    },
    "layout": {
        "post_x": 408.0,
        "lantern_x": 366.0,
        "lantern_y": 356.0,
        "arch_top_y": 314.0,
        "fox_start_x": -52.0,
        "fox_stop_x": 334.0,
        "slope_base_y": 778.0,
        "slope_grade": -0.105,
        "slope_swell_amp": 11.0,
    },
    "snow": {
        "seed": 20261225,
        "layers": [
            {"count": 150, "size": 1.3, "vy": 44.0, "vx": 9.0, "sway": 7.0, "alpha": 0.42},
            {"count": 105, "size": 2.2, "vy": 74.0, "vx": 15.0, "sway": 12.0, "alpha": 0.70},
            {"count": 48, "size": 3.6, "vy": 116.0, "vx": 22.0, "sway": 17.0, "alpha": 0.52},
        ],
    },
    "palette": {
        "sky_top": (11, 18, 36),
        "sky_mid": (26, 39, 68),
        "sky_horizon": (52, 71, 104),
        "ridge_far": (33, 46, 73),
        "ridge_mid": (24, 35, 58),
        "snow_top": (92, 113, 148),
        "snow_deep": (52, 68, 97),
        "iron_dark": (17, 22, 33),
        "glass_unlit": (44, 59, 86),
        "lamp_core": (255, 246, 214),
        "lamp_warm": (255, 182, 84),
        "lamp_amber": (238, 132, 48),
        "fox_dusk": (33, 27, 41),
        "fox_far_leg": (22, 18, 30),
        "fox_cream_dusk": (74, 76, 96),
        "fox_lit": (186, 84, 40),
        "fox_cream_lit": (244, 224, 194),
        "fox_rim": (255, 214, 138),
    },
}


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    u = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return u * u * (3.0 - 2.0 * u)


def slope_y(x: np.ndarray | float, layout: Dict[str, float], width: int) -> np.ndarray | float:
    base = layout["slope_base_y"]
    grade = layout["slope_grade"]
    swell = layout["slope_swell_amp"]
    return base + grade * x - swell * np.sin((x / float(width)) * math.pi)


def ridge_far_y(x: np.ndarray, width: int) -> np.ndarray:
    u = x / float(width)
    return 642.0 - 28.0 * np.sin(u * math.pi * 1.35 + 0.3) - 11.0 * np.cos(u * math.pi * 3.1)


def ridge_mid_y(x: np.ndarray, width: int) -> np.ndarray:
    u = x / float(width)
    base = 690.0 - 24.0 * np.sin(u * math.pi * 1.1 - 0.2) + 8.0 * np.sin(u * math.pi * 4.2)
    # Subtle distant pine silhouettes along the mid ridge
    pines = 7.5 * np.abs(np.sin(x * 0.19)) * (0.55 + 0.45 * np.sin(x * 0.047))
    return base - pines


def lamp_intensity(t: float, timing: Dict[str, float]) -> float:
    t_on = timing["lamp_on_s"]
    if t < t_on:
        return 0.0
    dt = t - t_on
    rise = timing["lamp_rise_s"]
    # Warm incandescent turn-on with a tiny initial filament bloom overshoot
    ramp = 1.0 - math.exp(-dt / (rise * 0.42))
    overshoot = 0.10 * math.exp(-((dt - 0.085) ** 2) / 0.0032)
    breathing = 0.018 * math.sin(dt * 11.5) * math.exp(-dt * 0.8) + 0.008 * math.sin(dt * 5.2)
    return max(0.0, min(1.12, ramp + overshoot + breathing))


def fox_motion(t: float, timing: Dict[str, float], layout: Dict[str, float]) -> Tuple[float, float, float, float]:
    """Return (fox_x, speed_norm, stride_phase, look_up)."""
    walk_end = timing["walk_end_s"]
    x0 = layout["fox_start_x"]
    x1 = layout["fox_stop_x"]

    if t <= 0.0:
        u = 0.0
        speed_norm = 1.0
    elif t >= walk_end:
        u = 1.0
        speed_norm = 0.0
    else:
        s = t / walk_end
        # Constant cruise for first 68%, smooth quadratic/cubic deceleration to rest
        brake_point = 0.68
        if s < brake_point:
            # Linear velocity v0 chosen so integral matches 1.0 at s=1.0
            v0 = 1.0 / (brake_point + 0.5 * (1.0 - brake_point))
            u = v0 * s
            speed_norm = 1.0
        else:
            v0 = 1.0 / (brake_point + 0.5 * (1.0 - brake_point))
            rem = (s - brake_point) / (1.0 - brake_point)
            u = v0 * brake_point + v0 * (1.0 - brake_point) * (rem - 0.5 * rem * rem)
            speed_norm = max(0.0, 1.0 - rem)

    fox_x = x0 + (x1 - x0) * u
    # Stride phase strictly driven by distance traveled -> zero foot slip
    dist = fox_x - x0
    stride_phase = (dist / 62.0) * (2.0 * math.pi)

    look_pre = 0.80 * smoothstep(timing["look_start_s"], timing["look_pre_lamp_s"], t)
    look_post = 0.20 * smoothstep(timing["lamp_on_s"], timing["wonder_settle_s"], t)
    look_up = look_pre + look_post
    return fox_x, speed_norm, stride_phase, look_up


def build_lamp_layers(
    width: int,
    height: int,
    ss: int,
    layout: Dict[str, float],
    palette: Dict[str, Tuple[int, int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render 3x-supersampled streetlamp iron alpha, glass mask, and iron RGB."""
    W, H = width * ss, height * ss
    iron_img = Image.new("L", (W, H), 0)
    glass_img = Image.new("L", (W, H), 0)
    d_iron = ImageDraw.Draw(iron_img)
    d_glass = ImageDraw.Draw(glass_img)

    px = layout["post_x"] * ss
    lx = layout["lantern_x"] * ss
    ly = layout["lantern_y"] * ss
    ay = layout["arch_top_y"] * ss
    by = float(slope_y(layout["post_x"], layout, width) + 5.0) * ss

    # Plinth & tapered vertical post
    d_iron.polygon(
        [(px - 18, by), (px + 18, by), (px + 13, by - 45), (px - 13, by - 45)],
        fill=255,
    )
    d_iron.ellipse((px - 16, by - 53, px + 16, by - 39), fill=255)
    d_iron.polygon(
        [(px - 10, by - 45), (px + 10, by - 45), (px + 6, ay + 48), (px - 6, ay + 48)],
        fill=255,
    )
    # Decorative collars along post
    for cy_frac in (0.35, 0.72, 0.92):
        cy = by - (by - (ay + 48)) * cy_frac
        d_iron.ellipse((px - 12, cy - 5, px + 12, cy + 5), fill=255)

    # Graceful curved swan-neck bracket from post top (px, ay+48) over to lantern mount (lx, ly-38)
    arch_pts: List[Tuple[float, float]] = []
    steps = 32
    p0 = (px, ay + 48.0)
    p1 = (px, ay - 20.0)
    p2 = (lx, ay - 18.0)
    p3 = (lx, ly - 38.0)
    for i in range(steps + 1):
        u = i / float(steps)
        iu = 1.0 - u
        bx = (iu**3) * p0[0] + 3 * (iu**2) * u * p1[0] + 3 * iu * (u**2) * p2[0] + (u**3) * p3[0]
        b_y = (iu**3) * p0[1] + 3 * (iu**2) * u * p1[1] + 3 * iu * (u**2) * p2[1] + (u**3) * p3[1]
        arch_pts.append((bx, b_y))
    d_iron.line(arch_pts, fill=255, width=10, joint="curve")

    # Small decorative scroll brace under the arch
    scroll_pts = []
    s0 = (px - 4.0, ay + 78.0)
    s1 = (px - 36.0, ay + 36.0)
    s2 = ((px + lx) * 0.5, ay + 4.0)
    for i in range(21):
        u = i / 20.0
        iu = 1.0 - u
        sx = iu * iu * s0[0] + 2 * iu * u * s1[0] + u * u * s2[0]
        sy = iu * iu * s0[1] + 2 * iu * u * s1[1] + u * u * s2[1]
        scroll_pts.append((sx, sy))
    d_iron.line(scroll_pts, fill=255, width=5)

    # Lantern cap, finial, housing frame, and glass panes
    # Suspension ring & cap dome
    d_iron.ellipse((lx - 8, ly - 44, lx + 8, ly - 30), fill=255)
    d_iron.polygon(
        [(lx - 38, ly - 16), (lx + 38, ly - 16), (lx + 18, ly - 33), (lx - 18, ly - 33)],
        fill=255,
    )
    d_iron.polygon(
        [(lx - 43, ly - 13), (lx + 43, ly - 13), (lx + 38, ly - 18), (lx - 38, ly - 18)],
        fill=255,
    )

    # Glass trapezoid interior
    glass_poly = [
        (lx - 31, ly - 12),
        (lx + 31, ly - 12),
        (lx + 22, ly + 42),
        (lx - 22, ly + 42),
    ]
    d_glass.polygon(glass_poly, fill=255)

    # Bottom cup & finial drop
    d_iron.polygon(
        [(lx - 25, ly + 41), (lx + 25, ly + 41), (lx + 13, ly + 53), (lx - 13, ly + 53)],
        fill=255,
    )
    d_iron.polygon([(lx - 4, ly + 53), (lx + 4, ly + 53), (lx, ly + 66)], fill=255)

    # Vertical mullion bars across glass
    d_iron.line([(lx - 31, ly - 12), (lx - 22, ly + 42)], fill=255, width=6)
    d_iron.line([(lx + 31, ly - 12), (lx + 22, ly + 42)], fill=255, width=6)
    d_iron.line([(lx - 10, ly - 12), (lx - 7, ly + 42)], fill=255, width=4)
    d_iron.line([(lx + 10, ly - 12), (lx + 7, ly + 42)], fill=255, width=4)

    iron_mask = (
        np.asarray(iron_img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )
    glass_mask = (
        np.asarray(glass_img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )
    # Remove iron bars from exposed glass area
    glass_visible = np.clip(glass_mask * (1.0 - 0.88 * iron_mask), 0.0, 1.0)

    # Subtle metallic edge highlight mask (left side facing lantern glow)
    iron_lit_edge = np.zeros_like(iron_mask)
    iron_lit_edge[:, :-2] = np.clip(iron_mask[:, :-2] - iron_mask[:, 2:], 0.0, 1.0)
    return iron_mask, glass_visible, iron_lit_edge


def build_static_fields(
    cfg: Dict[str, object],
) -> Dict[str, np.ndarray]:
    video = cfg["video"]
    layout = cfg["layout"]
    palette = cfg["palette"]
    W, H = int(video["width"]), int(video["height"])
    ss = int(video["supersample"])

    y_grid, x_grid = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1. Dusk sky vertical gradient
    sky_t = np.clip(y_grid / 730.0, 0.0, 1.0)
    c_top = np.array(palette["sky_top"], dtype=np.float32)
    c_mid = np.array(palette["sky_mid"], dtype=np.float32)
    c_hor = np.array(palette["sky_horizon"], dtype=np.float32)

    bg = np.zeros((H, W, 3), dtype=np.float32)
    upper = sky_t < 0.58
    t_up = sky_t / 0.58
    t_lo = (sky_t - 0.58) / 0.42
    for ch in range(3):
        bg[:, :, ch] = np.where(
            upper,
            c_top[ch] * (1.0 - t_up) + c_mid[ch] * t_up,
            c_mid[ch] * (1.0 - t_lo) + c_hor[ch] * t_lo,
        )

    # Faint horizon mist glow
    mist = np.exp(-((y_grid - 680.0) ** 2) / (2.0 * 78.0**2))
    bg += mist[:, :, None] * np.array([14.0, 18.0, 26.0], dtype=np.float32)

    # 2. Distant ridges (antialiased 1-px smooth transition)
    rf_y = ridge_far_y(x_grid[0], W)[None, :]
    rf_alpha = np.clip(y_grid - rf_y + 0.5, 0.0, 1.0)
    c_rf = np.array(palette["ridge_far"], dtype=np.float32)
    bg = bg * (1.0 - rf_alpha[:, :, None]) + c_rf[None, None, :] * rf_alpha[:, :, None]

    rm_y = ridge_mid_y(x_grid[0], W)[None, :]
    rm_alpha = np.clip(y_grid - rm_y + 0.5, 0.0, 1.0)
    c_rm = np.array(palette["ridge_mid"], dtype=np.float32)
    bg = bg * (1.0 - rm_alpha[:, :, None]) + c_rm[None, None, :] * rm_alpha[:, :, None]

    # 3. Quiet snowy slope
    sy = slope_y(x_grid[0], layout, W)[None, :]
    slope_alpha = np.clip(y_grid - sy + 0.5, 0.0, 1.0)
    depth_in_snow = np.clip((y_grid - sy) / 225.0, 0.0, 1.0)
    # Soft micro-undulation on snow surface
    snow_ripple = 0.5 + 0.5 * np.sin(x_grid * 0.022 + y_grid * 0.045)
    c_st = np.array(palette["snow_top"], dtype=np.float32)
    c_sd = np.array(palette["snow_deep"], dtype=np.float32)
    snow_rgb = (
        c_st[None, None, :] * (1.0 - depth_in_snow[:, :, None] * 0.85)
        + c_sd[None, None, :] * (depth_in_snow[:, :, None] * 0.85)
        + (snow_ripple[:, :, None] - 0.5) * 3.5
    )
    # Subtle rim brighten right along the snowy crest
    crest = np.exp(-np.clip(y_grid - sy, 0.0, 60.0) / 9.0) * slope_alpha
    snow_rgb += crest[:, :, None] * np.array([11.0, 15.0, 22.0], dtype=np.float32)

    bg = bg * (1.0 - slope_alpha[:, :, None]) + snow_rgb * slope_alpha[:, :, None]

    # 4. Lamp iron & glass layers
    iron_mask, glass_mask, iron_lit_edge = build_lamp_layers(W, H, ss, layout, palette)

    # Composite unlit glass & dark iron onto base dusk scene
    c_glass_unlit = np.array(palette["glass_unlit"], dtype=np.float32)
    c_iron = np.array(palette["iron_dark"], dtype=np.float32)
    bg = bg * (1.0 - 0.78 * glass_mask[:, :, None]) + c_glass_unlit * (0.78 * glass_mask[:, :, None])
    bg = bg * (1.0 - iron_mask[:, :, None]) + c_iron * iron_mask[:, :, None]

    # 5. Precompute volumetric lamp light field & snow illumination pool
    lx = float(layout["lantern_x"])
    ly = float(layout["lantern_y"]) + 5.0
    dx = x_grid - lx
    dy = y_grid - ly
    dist = np.sqrt(dx * dx + dy * dy + 16.0)

    # Downward cone centered slightly left-down + omnidirectional lantern bloom
    cos_down = np.clip((dy + 6.0) / dist, -1.0, 1.0)
    cone_mask = (np.clip((cos_down - 0.24) / 0.76, 0.0, 1.0) ** 2.3) * np.exp(-dist / 360.0)
    # Occlude light directly above the metal cap
    cap_shadow = 1.0 - 0.65 * np.clip((-dy - 6.0) / 35.0, 0.0, 1.0) * np.exp(-(dx * dx) / (2.0 * 65.0**2))
    halo_tight = np.exp(-(dist * dist) / (2.0 * 44.0**2))
    halo_wide = np.exp(-dist / 155.0) * 0.42 * cap_shadow

    air_glow_scalar = np.clip(0.82 * cone_mask + 0.95 * halo_tight + 0.55 * halo_wide, 0.0, 1.6)

    c_core = np.array(palette["lamp_core"], dtype=np.float32)
    c_warm = np.array(palette["lamp_warm"], dtype=np.float32)
    c_amber = np.array(palette["lamp_amber"], dtype=np.float32)

    air_light_rgb = (
        halo_tight[:, :, None] * c_core[None, None, :] * 0.62
        + halo_wide[:, :, None] * c_warm[None, None, :] * 0.52
        + cone_mask[:, :, None] * c_warm[None, None, :] * 0.48
    )

    # Warm illumination pool across the snowy slope beneath the lantern
    ground_y_at_lamp = float(slope_y(lx, layout, W))
    gdx = (x_grid - (lx - 6.0)) / 148.0
    gdy = (y_grid - (ground_y_at_lamp + 26.0)) / 56.0
    ground_pool = np.exp(-0.5 * (gdx * gdx + gdy * gdy)) * slope_alpha
    # Stronger hotspot directly beneath lantern + wide soft bounce
    gdx_wide = (x_grid - lx) / 255.0
    gdy_wide = (y_grid - (ground_y_at_lamp + 48.0)) / 105.0
    ground_bounce = np.exp(-0.5 * (gdx_wide * gdx_wide + gdy_wide * gdy_wide)) * slope_alpha

    snow_light_rgb = (
        ground_pool[:, :, None] * c_warm[None, None, :] * 0.72
        + (ground_pool**2.2)[:, :, None] * c_core[None, None, :] * 0.24
        + ground_bounce[:, :, None] * c_amber[None, None, :] * 0.26
    )

    # Warm rim catch along the iron post & bracket near the lantern
    post_falloff = np.exp(-dist / 195.0)
    iron_warm_rgb = (
        iron_lit_edge[:, :, None] * post_falloff[:, :, None] * c_warm[None, None, :] * 0.85
    )

    return {
        "bg_dusk": bg,
        "slope_y_row": sy[0],
        "slope_alpha": slope_alpha,
        "iron_mask": iron_mask,
        "glass_mask": glass_mask,
        "air_light_rgb": air_light_rgb,
        "snow_light_rgb": snow_light_rgb,
        "iron_warm_rgb": iron_warm_rgb,
        "flake_light_field": np.clip(air_glow_scalar + 0.55 * ground_pool, 0.0, 1.4),
    }


def render_fox_layer(
    frame_rgb: np.ndarray,
    fox_x: float,
    speed_norm: float,
    stride_phase: float,
    look_up: float,
    lamp_val: float,
    cfg: Dict[str, object],
    slope_alpha: np.ndarray,
) -> None:
    """Draw the fox, its snow shadow (when lit), and warm rim-lighting onto frame_rgb in-place."""
    video = cfg["video"]
    layout = cfg["layout"]
    palette = cfg["palette"]
    W, H = int(video["width"]), int(video["height"])
    ss = int(video["supersample"])

    ground_y = float(slope_y(fox_x, layout, W)) + 3.0
    ground_y_ahead = float(slope_y(fox_x + 20.0, layout, W)) + 3.0
    slope_angle = math.atan2(ground_y_ahead - ground_y, 20.0)

    # Patch bounds around fox
    pw, ph = 184, 150
    x0 = int(round(fox_x - 104))
    y0 = int(round(ground_y - 112))
    x1, y1 = x0 + pw, y0 + ph
    if x1 <= 0 or x0 >= W or y1 <= 0 or y0 >= H:
        return

    # Cast shadow on snow away from lantern (lantern is upper-right of fox -> shadow stretches left/down-left)
    if lamp_val > 0.01:
        sh_img = Image.new("L", (pw * ss, ph * ss), 0)
        d_sh = ImageDraw.Draw(sh_img)
        cx_s = (fox_x - x0) * ss
        cy_s = (ground_y - y0) * ss
        # Soft elongated shadow ellipse trailing left along the slope
        d_sh.ellipse(
            (cx_s - 76 * ss, cy_s - 5 * ss, cx_s + 22 * ss, cy_s + 11 * ss),
            fill=175,
        )
        d_sh.ellipse(
            (cx_s - 52 * ss, cy_s - 3 * ss, cx_s + 18 * ss, cy_s + 7 * ss),
            fill=240,
        )
        sh_mask = (
            np.asarray(sh_img.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32)
            / 255.0
        )
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W, x1), min(H, y1)
        sx0, sy0 = cx0 - x0, cy0 - y0
        sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
        sub_sh = sh_mask[sy0:sy1, sx0:sx1] * slope_alpha[cy0:cy1, cx0:cx1] * min(1.0, lamp_val)
        # Cool indigo shadow attenuation inside the warm snow pool
        atten = 1.0 - 0.46 * sub_sh[:, :, None]
        frame_rgb[cy0:cy1, cx0:cx1] *= atten

    # Build 3x supersampled masks for fox anatomy
    SW, SH = pw * ss, ph * ss
    far_img = Image.new("L", (SW, SH), 0)
    body_img = Image.new("L", (SW, SH), 0)
    cream_img = Image.new("L", (SW, SH), 0)
    eye_img = Image.new("L", (SW, SH), 0)

    d_far = ImageDraw.Draw(far_img)
    d_body = ImageDraw.Draw(body_img)
    d_cream = ImageDraw.Draw(cream_img)
    d_eye = ImageDraw.Draw(eye_img)

    # Local helper transforming fox-local (fx, fy) (origin at rear/mid paw ground line) to supersampled patch pixels
    cos_a = math.cos(slope_angle)
    sin_a = math.sin(slope_angle)
    ox = (fox_x - x0) * ss
    oy = (ground_y - y0) * ss

    bob = -1.6 * speed_norm * abs(math.sin(stride_phase)) - 0.8 * look_up
    sit_drop = 2.2 * (1.0 - speed_norm)

    def pt(fx: float, fy: float) -> Tuple[float, float]:
        rx = fx * cos_a - fy * sin_a
        ry = fx * sin_a + fy * cos_a
        return (ox + rx * ss, oy + ry * ss)

    # Leg kinematics (4 legs: back-far, back-near, front-far, front-near)
    def draw_leg(
        drawer: ImageDraw.ImageDraw,
        hip_x: float,
        hip_y: float,
        phase_offset: float,
        stance_x: float,
        is_hind: bool,
    ) -> None:
        swing = math.sin(stride_phase + phase_offset) * speed_norm
        lift = max(0.0, -math.cos(stride_phase + phase_offset)) * 5.2 * speed_norm
        foot_x = stance_x + swing * 9.5
        foot_y = -lift
        knee_x = 0.5 * (hip_x + foot_x) + (-3.4 if is_hind else 2.2)
        knee_y = 0.52 * (hip_y + foot_y)
        w_upper = int(4.4 * ss) if is_hind else int(3.6 * ss)
        w_lower = int(2.7 * ss)
        p_hip = pt(hip_x, hip_y)
        p_knee = pt(knee_x, knee_y)
        p_foot = pt(foot_x, foot_y)
        drawer.line([p_hip, p_knee], fill=255, width=w_upper)
        drawer.line([p_knee, p_foot], fill=255, width=w_lower)
        # Small paw pad
        p_toe = pt(foot_x + 2.2, foot_y - 0.4)
        drawer.line([p_foot, p_toe], fill=255, width=int(2.6 * ss))

    hip_rear_x, hip_rear_y = -15.0, -20.5 + bob + sit_drop
    hip_front_x, hip_front_y = 12.5, -22.5 + bob + sit_drop * 0.35

    # Far legs
    draw_leg(d_far, hip_rear_x + 1.5, hip_rear_y, math.pi, -13.0, True)
    draw_leg(d_far, hip_front_x + 1.8, hip_front_y, 0.0, 15.0, False)

    # Near legs
    draw_leg(d_body, hip_rear_x, hip_rear_y, 0.0, -16.5, True)
    draw_leg(d_body, hip_front_x, hip_front_y, math.pi, 11.8, False)

    # Bushy fox tail (sways gently during walk, curls softly down-back when stopped & looking up)
    tail_root = (-18.5, -23.0 + bob + sit_drop)
    tail_sway = 3.6 * math.sin(stride_phase * 0.5 - 0.6) * speed_norm
    tail_droop = 6.5 * (1.0 - speed_norm) + 2.5 * look_up
    tail_tip = (-54.0 + 3.0 * (1.0 - speed_norm), -24.0 + tail_sway + tail_droop)

    tail_upper = [
        pt(*tail_root),
        pt(-28.0, -32.0 + tail_sway * 0.4 + tail_droop * 0.3),
        pt(-42.0, -32.5 + tail_sway * 0.8 + tail_droop * 0.7),
        pt(*tail_tip),
        pt(-41.0, -17.5 + tail_sway * 0.8 + tail_droop * 0.85),
        pt(-27.5, -16.5 + tail_sway * 0.4 + tail_droop * 0.45),
    ]
    d_body.polygon(tail_upper, fill=255)

    # Pale tail tip
    tip_poly = [
        pt(-43.5, -29.8 + tail_sway * 0.85 + tail_droop * 0.75),
        pt(*tail_tip),
        pt(-42.5, -19.2 + tail_sway * 0.85 + tail_droop * 0.85),
        pt(-39.5, -24.5 + tail_sway * 0.75 + tail_droop * 0.75),
    ]
    d_cream.polygon(tip_poly, fill=255)

    # Slender arched fox torso + neck
    torso_poly = [
        pt(-20.0, -21.5 + bob + sit_drop),
        pt(-12.0, -29.5 + bob + sit_drop * 0.7),
        pt(4.0, -30.5 + bob + sit_drop * 0.4),
        pt(16.5, -31.5 + bob - 2.0 * look_up),
        pt(20.0, -21.0 + bob),
        pt(8.0, -17.5 + bob + sit_drop * 0.3),
        pt(-9.0, -17.0 + bob + sit_drop * 0.8),
    ]
    d_body.polygon(torso_poly, fill=255)

    # Cream chest ruff
    chest_poly = [
        pt(13.5, -28.0 + bob - 1.5 * look_up),
        pt(21.2, -24.5 + bob - 2.0 * look_up),
        pt(18.5, -18.8 + bob),
        pt(10.5, -18.2 + bob),
    ]
    d_cream.polygon(chest_poly, fill=255)

    # Articulated neck & head rotating upward by pitch angle
    # At walk: pitch ~ +0.04 rad (level/slightly inquisitive); looking up at lantern: ~ -0.92 rad (~53 deg up!)
    pitch = 0.05 * (1.0 - look_up) - 0.94 * look_up
    neck_base_x, neck_base_y = 14.5, -26.5 + bob - 1.2 * look_up
    head_cx = neck_base_x + 7.5 * math.cos(pitch - 0.35)
    head_cy = neck_base_y + 7.5 * math.sin(pitch - 0.35) - 2.5

    cp = math.cos(pitch)
    sp = math.sin(pitch)

    def hpt(hx: float, hy: float) -> Tuple[float, float]:
        wx = head_cx + hx * cp - hy * sp
        wy = head_cy + hx * sp + hy * cp
        return pt(wx, wy)

    # Neck bridge connecting shoulders to head
    neck_poly = [
        pt(9.5, -29.8 + bob),
        hpt(-4.5, -5.8),
        hpt(3.5, 4.8),
        pt(18.8, -20.8 + bob),
    ]
    d_body.polygon(neck_poly, fill=255)

    # Far ear (slightly offset forward/angle so stereo silhouette reads clearly)
    far_ear = [hpt(-1.0, -4.8), hpt(1.8, -16.8), hpt(5.2, -4.2)]
    d_far.polygon(far_ear, fill=255)

    # Head skull + pointed fox muzzle
    head_poly = [
        hpt(-6.2, -3.5),
        hpt(-1.5, -6.8),
        hpt(6.2, -5.2),
        hpt(16.2, -1.4),  # nose tip
        hpt(15.2, 0.8),
        hpt(5.8, 3.8),
        hpt(-4.5, 4.4),
    ]
    d_body.polygon(head_poly, fill=255)

    # White cheek / under-jaw accent
    cheek_poly = [
        hpt(2.0, 0.8),
        hpt(13.8, 0.3),
        hpt(5.5, 3.9),
        hpt(-2.0, 4.2),
    ]
    d_cream.polygon(cheek_poly, fill=255)

    # Near upright pointed ear + pale inner ear
    near_ear = [hpt(-4.8, -4.2), hpt(-2.4, -18.2), hpt(2.4, -4.8)]
    d_body.polygon(near_ear, fill=255)
    inner_ear = [hpt(-3.2, -5.4), hpt(-1.8, -14.8), hpt(0.9, -5.5)]
    d_cream.polygon(inner_ear, fill=255)

    # Tiny eye catchlight (glints warmly once lamp turns on)
    ex, ey = hpt(4.8, -2.3)
    er = 1.15 * ss
    d_eye.ellipse((ex - er, ey - er, ex + er, ey + er), fill=255)

    # Downsample antialiased masks
    m_far = np.asarray(far_img.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    m_body = np.asarray(body_img.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    m_cream = np.asarray(cream_img.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    m_eye = np.asarray(eye_img.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    m_cream = np.minimum(m_cream, m_body)
    m_union = np.maximum(m_far, m_body)

    # Directional rim mask facing the lantern at (lantern_x, lantern_y)
    lx_dir = float(layout["lantern_x"]) - fox_x
    ly_dir = float(layout["lantern_y"]) - (ground_y - 28.0)
    norm = math.hypot(lx_dir, ly_dir) + 1e-6
    sx_shift = int(round(-2.0 * lx_dir / norm))  # shift away from lamp to expose lamp-facing edge
    sy_shift = int(round(-2.2 * ly_dir / norm))

    shifted = np.zeros_like(m_union)
    src_x0 = max(0, -sx_shift)
    src_x1 = min(pw, pw - sx_shift)
    src_y0 = max(0, -sy_shift)
    src_y1 = min(ph, ph - sy_shift)
    dst_x0 = src_x0 + sx_shift
    dst_x1 = src_x1 + sx_shift
    dst_y0 = src_y0 + sy_shift
    dst_y1 = src_y1 + sy_shift
    if src_x1 > src_x0 and src_y1 > src_y0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = m_union[src_y0:src_y1, src_x0:src_x1]

    rim_mask = np.clip(m_union - shifted, 0.0, 1.0) * m_union

    # Fox shading blends smoothly from cool dusk silhouette to warm copper-lit fur + golden rim
    dist_to_lamp = math.hypot(float(layout["lantern_x"]) - fox_x, float(layout["lantern_y"]) - (ground_y - 25.0))
    prox = math.exp(-max(0.0, dist_to_lamp - 330.0) / 210.0)
    lit_amt = np.clip(lamp_val * 0.92 * prox, 0.0, 1.0)

    c_far_dusk = np.array(palette["fox_far_leg"], dtype=np.float32)
    c_far_lit = np.array(palette["fox_lit"], dtype=np.float32) * 0.58
    c_body_dusk = np.array(palette["fox_dusk"], dtype=np.float32)
    c_body_lit = np.array(palette["fox_lit"], dtype=np.float32)
    c_cream_dusk = np.array(palette["fox_cream_dusk"], dtype=np.float32)
    c_cream_lit = np.array(palette["fox_cream_lit"], dtype=np.float32)
    c_rim = np.array(palette["fox_rim"], dtype=np.float32)

    # Vertical top-down warm gradient across fox patch when lit
    py_norm = np.linspace(1.0, 0.25, ph, dtype=np.float32)[:, None, None]
    local_lit = lit_amt * py_norm

    far_col = c_far_dusk * (1.0 - local_lit * 0.8) + c_far_lit * (local_lit * 0.8)
    body_col = c_body_dusk * (1.0 - local_lit) + c_body_lit * local_lit
    cream_col = c_cream_dusk * (1.0 - local_lit) + c_cream_lit * local_lit

    # Clip to canvas
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    px0, py0 = cx0 - x0, cy0 - y0
    px1, py1 = px0 + (cx1 - cx0), py0 + (cy1 - cy0)

    roi = frame_rgb[cy0:cy1, cx0:cx1]

    a_far = m_far[py0:py1, px0:px1, None]
    roi[:] = roi * (1.0 - a_far) + far_col[py0:py1] * a_far

    a_body = m_body[py0:py1, px0:px1, None]
    roi[:] = roi * (1.0 - a_body) + body_col[py0:py1] * a_body

    a_cream = (m_cream[py0:py1, px0:px1] * 0.88)[:, :, None]
    roi[:] = roi * (1.0 - a_cream) + cream_col[py0:py1] * a_cream

    if lamp_val > 0.01:
        a_rim = (rim_mask[py0:py1, px0:px1] * min(1.05, lamp_val) * 0.88)[:, :, None]
        roi[:] = roi * (1.0 - a_rim * 0.55) + c_rim * a_rim
        a_eye = (m_eye[py0:py1, px0:px1] * min(1.0, lamp_val))[:, :, None]
        roi[:] = roi * (1.0 - a_eye) + np.array([255.0, 242.0, 200.0], dtype=np.float32) * a_eye


def init_snow_particles(cfg: Dict[str, object]) -> List[Dict[str, np.ndarray | float]]:
    video = cfg["video"]
    snow_cfg = cfg["snow"]
    W, H = float(video["width"]), float(video["height"])
    rng = np.random.default_rng(int(snow_cfg["seed"]))

    layers = []
    for spec in snow_cfg["layers"]:
        n = int(spec["count"])
        layers.append(
            {
                "x0": rng.uniform(-30.0, W + 30.0, size=n).astype(np.float32),
                "y0": rng.uniform(-30.0, H + 30.0, size=n).astype(np.float32),
                "phase": rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32),
                "freq": rng.uniform(1.1, 2.4, size=n).astype(np.float32),
                "vy": float(spec["vy"]) * rng.uniform(0.86, 1.16, size=n).astype(np.float32),
                "vx": float(spec["vx"]) * rng.uniform(0.75, 1.25, size=n).astype(np.float32),
                "sway": float(spec["sway"]),
                "size": float(spec["size"]),
                "alpha": float(spec["alpha"]),
            }
        )
    return layers


def draw_snow_particles(
    frame_rgb: np.ndarray,
    layers: List[Dict[str, np.ndarray | float]],
    t: float,
    lamp_val: float,
    flake_light_field: np.ndarray,
    W: int,
    H: int,
) -> None:
    span_x = float(W + 60)
    span_y = float(H + 60)
    cool_col = np.array([196.0, 214.0, 240.0], dtype=np.float32)
    warm_col = np.array([255.0, 232.0, 178.0], dtype=np.float32)

    for layer in layers:
        x = ((layer["x0"] + layer["vx"] * t + layer["sway"] * np.sin(layer["freq"] * t + layer["phase"]) + 30.0) % span_x) - 30.0
        y = ((layer["y0"] + layer["vy"] * t + 30.0) % span_y) - 30.0

        r = float(layer["size"])
        rad = int(math.ceil(r + 1.0))
        base_alpha = float(layer["alpha"])

        # Precompute small soft disc kernel once per layer
        ky, kx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
        kdist = np.sqrt(kx * kx + ky * ky)
        kernel_base = np.clip(1.15 - kdist / max(0.85, r), 0.0, 1.0) ** 1.4

        for xi, yi in zip(x, y):
            ix, iy = int(round(float(xi))), int(round(float(yi)))
            if ix < -rad or ix >= W + rad or iy < -rad or iy >= H + rad:
                continue
            sx = min(W - 1, max(0, ix))
            sy = min(H - 1, max(0, iy))
            warmth = min(1.0, float(flake_light_field[sy, sx]) * lamp_val * 1.35)
            col = cool_col * (1.0 - warmth) + warm_col * warmth
            a_boost = base_alpha * (1.0 + 0.45 * warmth)

            x_lo, x_hi = max(0, ix - rad), min(W, ix + rad + 1)
            y_lo, y_hi = max(0, iy - rad), min(H, iy + rad + 1)
            kx_lo, kx_hi = x_lo - (ix - rad), x_hi - (ix - rad)
            ky_lo, ky_hi = y_lo - (iy - rad), y_hi - (iy - rad)

            a = np.clip(kernel_base[ky_lo:ky_hi, kx_lo:kx_hi] * a_boost, 0.0, 0.96)[:, :, None]
            patch = frame_rgb[y_lo:y_hi, x_lo:x_hi]
            patch[:] = patch * (1.0 - a) + col * a


def synthesize_audio(wav_path: Path, cfg: Dict[str, object]) -> None:
    audio_cfg = cfg["audio"]
    video_cfg = cfg["video"]
    timing = cfg["timing"]
    layout = cfg["layout"]

    sr = int(audio_cfg["sample_rate"])
    dur = float(video_cfg["duration_s"])
    n_samples = int(round(sr * dur))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(8082026)

    # 1. Soft winter dusk wind hush (leaky-integrated stereo noise with slow breathing)
    left_wind = np.zeros(n_samples, dtype=np.float64)
    right_wind = np.zeros(n_samples, dtype=np.float64)
    w_l = rng.standard_normal(n_samples)
    w_r = rng.standard_normal(n_samples)
    # Vectorized first-order lowpass cascade via FFT filter for clean smooth winter air
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    wind_shape = 1.0 / (1.0 + (freqs / 290.0) ** 2.1) * (freqs / (freqs + 38.0))
    left_wind = np.fft.irfft(np.fft.rfft(w_l) * wind_shape, n=n_samples)
    right_wind = np.fft.irfft(np.fft.rfft(w_r) * wind_shape, n=n_samples)
    left_wind /= np.max(np.abs(left_wind)) + 1e-9
    right_wind /= np.max(np.abs(right_wind)) + 1e-9

    breath_l = 0.045 * (0.65 + 0.35 * np.sin(2.0 * math.pi * 0.27 * t + 0.4))
    breath_r = 0.045 * (0.65 + 0.35 * np.sin(2.0 * math.pi * 0.23 * t + 1.5))
    left = left_wind * breath_l
    right = right_wind * breath_r

    # 2. Delicate footsteps crunching in fresh snow synchronized with fox walk (0.0s .. 1.92s)
    # Sample fox stride phase along timeline to detect paw strikes
    n_grid = 400
    ts = np.linspace(0.0, float(timing["walk_end_s"]), n_grid)
    step_events: List[Tuple[float, float, float]] = []
    prev_phase = None
    for ti in ts:
        fx, spd, ph, _ = fox_motion(float(ti), timing, layout)
        if fx < -12.0 or spd < 0.08:
            prev_phase = ph
            continue
        # 4 subtle pawfalls per 2*pi stride cycle
        if prev_phase is not None:
            k_prev = int(math.floor(prev_phase / (0.5 * math.pi)))
            k_curr = int(math.floor(ph / (0.5 * math.pi)))
            if k_curr > k_prev:
                pan = max(-0.65, min(0.55, (fx - 270.0) / 270.0))
                amp = 0.085 * (0.55 + 0.45 * spd)
                step_events.append((float(ti), pan, amp))
        prev_phase = ph

    crunch_src = rng.standard_normal(int(0.075 * sr))
    c_freqs = np.fft.rfftfreq(len(crunch_src), d=1.0 / sr)
    bp = np.exp(-0.5 * ((c_freqs - 2400.0) / 1350.0) ** 2) + 0.35 * np.exp(-0.5 * ((c_freqs - 5200.0) / 1800.0) ** 2)
    crunch_grain = np.fft.irfft(np.fft.rfft(crunch_src) * bp, n=len(crunch_src))
    crunch_grain /= np.max(np.abs(crunch_grain)) + 1e-9
    gt = np.linspace(0.0, 1.0, len(crunch_grain))
    crunch_env = (1.0 - np.exp(-gt * 38.0)) * np.exp(-gt * 7.2) * (0.78 + 0.22 * np.sin(gt * 95.0))

    for st_time, pan, amp in step_events:
        i0 = int(round(st_time * sr))
        i1 = min(n_samples, i0 + len(crunch_grain))
        if i1 <= i0:
            continue
        seg = crunch_grain[: i1 - i0] * crunch_env[: i1 - i0] * amp
        g_l = math.sqrt(0.5 * (1.0 - pan))
        g_r = math.sqrt(0.5 * (1.0 + pan))
        left[i0:i1] += seg * g_l
        right[i0:i1] += seg * g_r

    # 3. Lamp ignition at 2.50s: tactile vintage relay click + warm filament hum + crystalline winter chord
    t_on = float(timing["lamp_on_s"])
    on_mask = t >= t_on
    dt = np.maximum(0.0, t - t_on)

    # Soft lantern ignition click/spark (panned slightly right where the street lamp stands)
    lamp_pan = 0.26
    gl_lamp = math.sqrt(0.5 * (1.0 - lamp_pan))
    gr_lamp = math.sqrt(0.5 * (1.0 + lamp_pan))

    click = (
        0.16 * np.sin(2.0 * math.pi * 1480.0 * dt + 1.8 * np.sin(2.0 * math.pi * 410.0 * dt))
        * np.exp(-dt * 145.0)
        * on_mask
    )
    left += click * gl_lamp
    right += click * gr_lamp

    # Warm gentle transformer/filament glow hum
    hum_env = (1.0 - np.exp(-dt / 0.14)) * (0.45 + 0.55 * np.exp(-dt * 0.7)) * on_mask
    hum = hum_env * (
        0.032 * np.sin(2.0 * math.pi * 110.0 * dt)
        + 0.018 * np.sin(2.0 * math.pi * 220.0 * dt + 0.5)
        + 0.009 * np.sin(2.0 * math.pi * 330.0 * dt)
    )
    left += hum * gl_lamp
    right += hum * gr_lamp

    # Warm luminous Fmaj9 / celesta-like harmonic bloom at lamp ignition + soft dusk pad beforehand
    # Quiet pre-lamp dusk drone (F3 + C4 very soft)
    dusk_env = np.sin(np.clip(t / dur, 0.0, 1.0) * math.pi) ** 0.45
    pad_l = 0.038 * dusk_env * (np.sin(2.0 * math.pi * 174.61 * t) + 0.45 * np.sin(2.0 * math.pi * 261.63 * t))
    pad_r = 0.038 * dusk_env * (np.sin(2.0 * math.pi * 175.05 * t) + 0.45 * np.sin(2.0 * math.pi * 262.10 * t))
    left += pad_l
    right += pad_r

    chord_notes = [
        (349.23, 0.00, 0.13, -0.15),  # F4
        (440.00, 0.03, 0.11, 0.22),   # A4
        (523.25, 0.06, 0.10, -0.20),  # C5
        (659.25, 0.10, 0.09, 0.30),   # E5
        (783.99, 0.15, 0.07, 0.12),   # G5
    ]
    for freq, delay, gain, n_pan in chord_notes:
        ndt = np.maximum(0.0, dt - delay)
        n_mask = dt >= delay
        env = (1.0 - np.exp(-ndt * 55.0)) * np.exp(-ndt * 1.45) * n_mask
        tone_l = gain * env * (
            np.sin(2.0 * math.pi * freq * ndt)
            + 0.24 * np.sin(2.0 * math.pi * (freq * 2.0) * ndt) * np.exp(-ndt * 2.8)
        )
        tone_r = gain * env * (
            np.sin(2.0 * math.pi * (freq * 1.0018) * ndt + 0.35)
            + 0.24 * np.sin(2.0 * math.pi * (freq * 2.001) * ndt) * np.exp(-ndt * 2.8)
        )
        nl = math.sqrt(0.5 * (1.0 - n_pan))
        nr = math.sqrt(0.5 * (1.0 + n_pan))
        left += tone_l * nl
        right += tone_r * nr

    # Gentle fade-in (40ms) and fade-out (110ms) to guarantee click-free edges
    fade_in = np.clip(t / 0.04, 0.0, 1.0)
    fade_out = np.clip((dur - t) / 0.11, 0.0, 1.0)
    win = fade_in * fade_out
    left *= win
    right *= win

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    target_peak = float(audio_cfg["master_peak"])
    if peak > 1e-9:
        stereo = stereo * (target_peak / peak)
    stereo = np.clip(stereo, -0.98, 0.98)

    pcm16 = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(int(audio_cfg["channels"]))
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def render() -> float:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    out_mp4 = out_dir / "out.mp4"
    temp_wav = out_dir / "_temp_audio.wav"

    video_cfg = SCENE_GRID["video"]
    audio_cfg = SCENE_GRID["audio"]
    timing = SCENE_GRID["timing"]
    layout = SCENE_GRID["layout"]
    palette = SCENE_GRID["palette"]

    W = int(video_cfg["width"])
    H = int(video_cfg["height"])
    fps = int(video_cfg["fps"])
    n_frames = int(round(fps * float(video_cfg["duration_s"])))

    synthesize_audio(temp_wav, SCENE_GRID)
    fields = build_static_fields(SCENE_GRID)
    snow_layers = init_snow_particles(SCENE_GRID)

    # Precompute subtle fox footprint positions along the walk path
    footprints: List[Tuple[int, int]] = []
    for k in range(32):
        fx_step = float(layout["fox_start_x"]) + k * 14.5
        if 4.0 <= fx_step <= float(layout["fox_stop_x"]) - 6.0:
            fy_step = float(slope_y(fx_step, layout, W)) + 3.0 + (1.6 if k % 2 == 0 else -0.6)
            footprints.append((int(round(fx_step)), int(round(fy_step))))

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(temp_wav),
        "-c:v",
        "libx264",
        "-preset",
        str(video_cfg["preset"]),
        "-crf",
        str(video_cfg["crf"]),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        str(audio_cfg["bitrate"]),
        "-ar",
        str(audio_cfg["sample_rate"]),
        "-ac",
        str(audio_cfg["channels"]),
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    c_lamp_core = np.array(palette["lamp_core"], dtype=np.float32)
    c_lamp_warm = np.array(palette["lamp_warm"], dtype=np.float32)
    glass_mask_3d = fields["glass_mask"][:, :, None]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        assert proc.stdin is not None
        for f in range(n_frames):
            t = f / float(fps)
            l_val = lamp_intensity(t, timing)
            fox_x, speed_norm, stride_phase, look_up = fox_motion(t, timing, layout)

            frame = fields["bg_dusk"].copy()

            # Add warm snow illumination before footprints & fox shadow so shadows sit naturally in the light pool
            if l_val > 0.0:
                frame += fields["snow_light_rgb"] * l_val
                frame += fields["iron_warm_rgb"] * l_val

            # Subtle snow pawprints left behind the walking fox
            for px, py in footprints:
                if px < fox_x - 10.0 and 2 <= px < W - 3 and 2 <= py < H - 2:
                    frame[py - 1 : py + 1, px - 2 : px + 2] *= 0.87

            # Render fox, snow shadow, and warm fur rim-light
            render_fox_layer(
                frame,
                fox_x,
                speed_norm,
                stride_phase,
                look_up,
                l_val,
                SCENE_GRID,
                fields["slope_alpha"],
            )

            # Lit lantern glass panes + volumetric atmospheric cone & bloom
            if l_val > 0.0:
                glass_emit = c_lamp_warm * 0.35 + c_lamp_core * (0.68 * min(1.1, l_val))
                g_alpha = np.clip(glass_mask_3d * min(1.0, l_val * 1.15), 0.0, 1.0)
                frame = frame * (1.0 - g_alpha) + glass_emit * g_alpha
                frame += fields["air_light_rgb"] * l_val

            # Multi-depth drifting snowflakes catching the lantern glow
            draw_snow_particles(
                frame,
                snow_layers,
                t,
                l_val,
                fields["flake_light_field"],
                W,
                H,
            )

            # Soft filmic highlight shoulder to prevent harsh RGB clipping in the lantern bloom
            over = np.maximum(0.0, frame - 225.0)
            frame = np.where(frame > 225.0, 225.0 + 30.0 * (1.0 - np.exp(-over / 38.0)), frame)
            rgb_bytes = np.clip(frame, 0.0, 255.0).astype(np.uint8).tobytes()
            proc.stdin.write(rgb_bytes)

        proc.stdin.close()
        proc.stdin = None
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with status {rc}")
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        if temp_wav.exists():
            os.remove(temp_wav)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms


if __name__ == "__main__":
    ms = render()
    print(f"RENDER_TIME_MS={ms:.1f}")
