#!/usr/bin/env python3
"""
Procedural 4.0s vertical animation: Dusk snowfall, street lamp, and fox.
540x960 @ 24 fps (96 frames), H.264 MP4 + stereo AAC audio via ffmpeg.
Uses only Python stdlib + numpy + Pillow.
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH = 540
HEIGHT = 960
FPS = 24
DURATION = 4.0
NUM_FRAMES = int(FPS * DURATION)  # 96
SAMPLE_RATE = 44100
LAMP_ON_TIME = 2.5

# Lamp geometry
LAMP_X = 342.0
BULB_Y = 445.0

OUT_DIR = Path(__file__).resolve().parent
OUT_MP4 = OUT_DIR / "out.mp4"


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / max(1e-6, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def slope_y(x: float) -> float:
    """Foreground snowy slope curving gently upward toward the right."""
    nx = x / WIDTH
    base = 735.0 - 68.0 * smoothstep(0.0, 1.0, nx)
    undulation = -12.0 * math.sin(nx * math.pi * 1.35 - 0.25) + 6.0 * math.sin(nx * math.pi * 2.8)
    return base + undulation


def lamp_intensity(t: float) -> float:
    """Smooth ignition at 2.5s with brief organic warm-up flicker and subtle pulse."""
    if t < LAMP_ON_TIME:
        return 0.0
    dt = t - LAMP_ON_TIME
    if dt < 0.06:
        return 0.55 * (dt / 0.06)
    if dt < 0.11:
        return 0.55 + 0.35 * ((dt - 0.06) / 0.05) - 0.28 * math.sin((dt - 0.06) / 0.05 * math.pi)
    if dt < 0.28:
        return lerp(0.85, 1.0, smoothstep(0.11, 0.28, dt))
    return 0.985 + 0.025 * math.sin(dt * 5.2) + 0.012 * math.sin(dt * 11.7)


def fox_state(t: float) -> tuple[float, float, float, float, float]:
    """
    Returns (x, speed_factor, walk_phase, head_lift, ear_perk).
    Fox walks in from left, decelerates smoothly under the lamp, then looks up.
    """
    walk_end = 1.95
    x_start = -48.0
    x_stop = 266.0

    if t < 1.35:
        u = t / walk_end
        # Almost constant cruise speed
        x = lerp(x_start, x_stop, (t / 1.65) * 0.84)
        speed = 1.0
    elif t < walk_end:
        # Smooth ease-out to stop
        p = (t - 1.35) / (walk_end - 1.35)
        eased = 1.0 - (1.0 - p) ** 2.4
        x_mid = lerp(x_start, x_stop, (1.35 / 1.65) * 0.84)
        x = lerp(x_mid, x_stop, eased)
        speed = 1.0 - smoothstep(0.0, 1.0, p)
    else:
        x = x_stop
        speed = 0.0

    # Walk phase accumulates nicely with distance traveled
    dist = max(0.0, x - x_start)
    walk_phase = dist * 0.068

    # Smoothly lift head once stopping/stopped
    head_lift = smoothstep(1.80, 2.45, t)
    # Slight extra perk right as lamp turns on
    ear_perk = math.sin(clamp((t - LAMP_ON_TIME) / 0.35) * math.pi) if t >= LAMP_ON_TIME else 0.0
    return x, speed, walk_phase, head_lift, ear_perk


def build_sky_and_backdrop() -> tuple[np.ndarray, Image.Image, list[tuple[float, float, float]]]:
    """Pre-renders static twilight sky, stars, clouds, mountains, midground hill, and spruce trees."""
    y_coords = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]

    # Twilight palette: deep indigo -> dusty slate-blue -> muted mauve-rose horizon
    stops = [
        (0.00, np.array([15, 22, 46], dtype=np.float32)),
        (0.32, np.array([31, 44, 78], dtype=np.float32)),
        (0.56, np.array([66, 68, 102], dtype=np.float32)),
        (0.70, np.array([124, 92, 110], dtype=np.float32)),
        (0.80, np.array([156, 115, 118], dtype=np.float32)),
        (1.00, np.array([38, 48, 72], dtype=np.float32)),
    ]

    sky = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        mask = (y_coords >= t0) & (y_coords <= t1)
        alpha = np.clip((y_coords - t0) / max(1e-6, t1 - t0), 0.0, 1.0)
        sky += mask[..., None] * (c0 + (c1 - c0) * alpha[..., None])

    # Subtle horizontal dusk cloud glow near horizon
    rng = random.Random(42)
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Faint stars near zenith
    star_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    sd = ImageDraw.Draw(star_layer)
    for _ in range(68):
        sx = rng.uniform(8, WIDTH - 8)
        sy = rng.uniform(10, 390)
        fade = 1.0 - smoothstep(110, 390, sy)
        alpha = int(rng.uniform(70, 210) * fade)
        r = rng.choice([0.7, 0.9, 1.2, 1.5])
        if alpha > 8:
            sd.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(235, 240, 255, alpha))
    img = Image.alpha_composite(img, star_layer)

    # Soft twilight cloud wisps
    cloud_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cloud_layer)
    cloud_specs = [
        (80, 470, 290, 26, (186, 140, 142, 26)),
        (360, 505, 320, 22, (198, 148, 138, 30)),
        (190, 540, 420, 30, (168, 128, 136, 28)),
        (120, 355, 250, 20, (105, 108, 146, 22)),
        (430, 395, 260, 24, (132, 114, 142, 24)),
    ]
    for cx, cy, cw, ch, col in cloud_specs:
        cd.ellipse((cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2), fill=col)
    cloud_layer = cloud_layer.filter(ImageFilter.GaussianBlur(radius=18))
    img = Image.alpha_composite(img, cloud_layer)

    # Distant soft mountain range
    far_mtn = []
    for x in range(0, WIDTH + 12, 12):
        nx = x / WIDTH
        y = (
            610
            - 54 * math.sin(nx * math.pi * 1.1 + 0.1)
            - 26 * math.sin(nx * math.pi * 3.1 + 1.2)
            - 10 * math.cos(nx * math.pi * 6.5)
        )
        far_mtn.append((x, y))
    far_mtn.extend([(WIDTH, HEIGHT), (0, HEIGHT)])
    md = ImageDraw.Draw(img)
    md.polygon(far_mtn, fill=(44, 52, 82, 255))

    # Midground rolling hill
    mid_hill = []
    for x in range(0, WIDTH + 8, 8):
        nx = x / WIDTH
        y = 668 - 32 * math.sin(nx * math.pi * 1.15 - 0.5) - 10 * math.sin(nx * math.pi * 2.9 + 0.8)
        mid_hill.append((x, y))
    mid_hill.extend([(WIDTH, HEIGHT), (0, HEIGHT)])
    md.polygon(mid_hill, fill=(32, 42, 68, 255))

    # Stylized snowy pine / spruce trees on the midground ridge
    trees: list[tuple[float, float, float]] = [
        (58, 668, 0.92),
        (98, 662, 1.18),
        (136, 658, 0.78),
        (432, 628, 1.05),
        (472, 636, 1.28),
        (512, 646, 0.85),
    ]
    for tx, ty, sc in trees:
        draw_spruce_tree(md, tx, ty, sc, (21, 31, 52, 255), (96, 114, 146, 180))

    # Foreground snowy slope base (cool dusk snow gradient)
    slope_mask = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    yy = np.arange(HEIGHT, dtype=np.float32)[:, None]
    sy_arr = np.array([slope_y(float(x)) for x in range(WIDTH)], dtype=np.float32)[None, :]
    depth = np.clip((yy - sy_arr) / (HEIGHT - sy_arr + 1e-6), 0.0, 1.0)
    slope_mask = (yy >= sy_arr).astype(np.float32)

    base_arr = np.array(img.convert("RGB"), dtype=np.float32)

    # Snow cool colors: crisp periwinkle-blue crest fading to deeper twilight indigo below
    snow_top = np.array([154, 168, 198], dtype=np.float32)
    snow_mid = np.array([112, 128, 164], dtype=np.float32)
    snow_bot = np.array([62, 74, 108], dtype=np.float32)

    snow_rgb = np.where(
        depth[..., None] < 0.42,
        snow_top + (snow_mid - snow_top) * (depth[..., None] / 0.42),
        snow_mid + (snow_bot - snow_mid) * ((depth[..., None] - 0.42) / 0.58),
    )

    # Subtle snow ridge shadow near the crest
    crest_highlight = np.exp(-((yy - sy_arr) / 5.0) ** 2) * slope_mask
    snow_rgb += crest_highlight[..., None] * np.array([26.0, 28.0, 32.0], dtype=np.float32)

    # Gentle snow contour drift ribbon in foreground
    xx = np.arange(WIDTH, dtype=np.float32)[None, :]
    drift_line = sy_arr + 78.0 + 18.0 * np.sin(xx / WIDTH * math.pi * 1.9 + 0.4)
    drift_shade = np.clip((yy - drift_line) / 28.0, 0.0, 1.0) * np.exp(-((yy - drift_line) / 55.0) ** 2)
    snow_rgb -= drift_shade[..., None] * np.array([16.0, 16.0, 18.0], dtype=np.float32)

    composed = base_arr * (1.0 - slope_mask[..., None]) + np.clip(snow_rgb, 0, 255) * slope_mask[..., None]

    # Store base RGB + crisp snow-slope reference image (lamp & fox drawn dynamically)
    return composed, img, trees


def draw_spruce_tree(
    draw: ImageDraw.ImageDraw,
    x: float,
    base_y: float,
    scale: float,
    trunk_color: tuple[int, int, int, int],
    snow_color: tuple[int, int, int, int],
) -> None:
    """Draws a layered silhouette spruce tree with soft snow caps."""
    tw = 5.0 * scale
    th = 16.0 * scale
    draw.rectangle((x - tw / 2, base_y - th, x + tw / 2, base_y + 6), fill=trunk_color)
    tiers = [
        (0.0, 36.0, 56.0),
        (26.0, 29.0, 48.0),
        (50.0, 22.0, 42.0),
        (72.0, 14.0, 34.0),
    ]
    for y_off, half_w, h in tiers:
        top_y = base_y - th - y_off - h + 14 * scale
        bot_y = base_y - th - y_off + 14 * scale
        hw = half_w * scale
        draw.polygon([(x, top_y), (x - hw, bot_y), (x + hw, bot_y)], fill=trunk_color)
        # Small resting snow cap near top edge
        draw.polygon(
            [(x, top_y), (x - hw * 0.56, lerp(top_y, bot_y, 0.42)), (x + hw * 0.56, lerp(top_y, bot_y, 0.42))],
            fill=snow_color,
        )


def draw_street_lamp(
    canvas: Image.Image,
    intensity: float,
) -> None:
    """Draws a cast-iron Nordic street lamp post with lantern housing and snow cap."""
    d = ImageDraw.Draw(canvas, "RGBA")
    ground_y = slope_y(LAMP_X)
    post_dark = (22, 26, 38, 255)
    rim_col = lerp_rgb((56, 68, 96), (225, 168, 96), intensity * 0.85) + (210,)

    # Ground snow mound hugging the base
    d.ellipse((LAMP_X - 24, ground_y - 6, LAMP_X + 24, ground_y + 10), fill=(122, 136, 168, 255))

    # Stepped cast-iron base
    d.polygon(
        [
            (LAMP_X - 11, ground_y + 3),
            (LAMP_X + 11, ground_y + 3),
            (LAMP_X + 8, ground_y - 16),
            (LAMP_X - 8, ground_y - 16),
        ],
        fill=post_dark,
    )
    d.rounded_rectangle((LAMP_X - 9, ground_y - 22, LAMP_X + 9, ground_y - 15), radius=2, fill=post_dark)
    d.polygon(
        [
            (LAMP_X - 7, ground_y - 22),
            (LAMP_X + 7, ground_y - 22),
            (LAMP_X + 4.5, ground_y - 54),
            (LAMP_X - 4.5, ground_y - 54),
        ],
        fill=post_dark,
    )

    # Tapered vertical pole
    pole_top = BULB_Y + 26
    d.polygon(
        [
            (LAMP_X - 4.2, ground_y - 54),
            (LAMP_X + 4.2, ground_y - 54),
            (LAMP_X + 2.8, pole_top),
            (LAMP_X - 2.8, pole_top),
        ],
        fill=post_dark,
    )
    # Decorative collars
    for cy, w in [(ground_y - 55, 7), (ground_y - 135, 5.5), (pole_top + 18, 6.5)]:
        d.rounded_rectangle((LAMP_X - w, cy - 2.5, LAMP_X + w, cy + 2.5), radius=2, fill=post_dark)

    # Subtle vertical rim highlight on the left edge of the pole
    d.line((LAMP_X - 2.8, pole_top, LAMP_X - 3.9, ground_y - 55), fill=rim_col, width=1)

    # Small ladder rest / crossbar
    d.rounded_rectangle((LAMP_X - 18, pole_top + 12, LAMP_X + 18, pole_top + 16), radius=2, fill=post_dark)
    d.ellipse((LAMP_X - 20, pole_top + 11.5, LAMP_X - 15.5, pole_top + 16.5), fill=post_dark)
    d.ellipse((LAMP_X + 15.5, pole_top + 11.5, LAMP_X + 20, pole_top + 16.5), fill=post_dark)

    # Lantern support cradle
    d.polygon(
        [
            (LAMP_X - 9, pole_top + 3),
            (LAMP_X + 9, pole_top + 3),
            (LAMP_X + 14, pole_top - 4),
            (LAMP_X - 14, pole_top - 4),
        ],
        fill=post_dark,
    )

    # Glass pane trapezoid
    glass_top = BULB_Y - 19
    glass_bot = pole_top - 4
    glass_poly = [
        (LAMP_X - 17, glass_top),
        (LAMP_X + 17, glass_top),
        (LAMP_X + 11.5, glass_bot),
        (LAMP_X - 11.5, glass_bot),
    ]
    if intensity <= 0.01:
        d.polygon(glass_poly, fill=(58, 70, 96, 175))
        # Subtle sky reflection streak
        d.line((LAMP_X - 8, glass_top + 4, LAMP_X - 5, glass_bot - 4), fill=(116, 134, 170, 120), width=2)
    else:
        g_col = lerp_rgb((110, 90, 74), (255, 224, 140), intensity) + (245,)
        d.polygon(glass_poly, fill=g_col)
        # Bright filament core
        r_core = 6.0 + 4.0 * intensity
        d.ellipse(
            (LAMP_X - r_core, BULB_Y - r_core * 1.1, LAMP_X + r_core, BULB_Y + r_core * 1.1),
            fill=(255, 250, 224, int(255 * clamp(intensity))),
        )

    # Iron mullions framing the lantern glass
    d.polygon(glass_poly, outline=post_dark, width=2)
    d.line((LAMP_X - 17, glass_top, LAMP_X - 11.5, glass_bot), fill=post_dark, width=2)
    d.line((LAMP_X + 17, glass_top, LAMP_X + 11.5, glass_bot), fill=post_dark, width=2)
    d.line((LAMP_X - 5.5, glass_top, LAMP_X - 3.5, glass_bot), fill=post_dark, width=2)
    d.line((LAMP_X + 5.5, glass_top, LAMP_X + 3.5, glass_bot), fill=post_dark, width=2)

    # Lantern peaked roof cap & finial
    roof_top = glass_top - 18
    d.polygon(
        [
            (LAMP_X - 23, glass_top + 1),
            (LAMP_X + 23, glass_top + 1),
            (LAMP_X + 8, roof_top + 4),
            (LAMP_X - 8, roof_top + 4),
        ],
        fill=post_dark,
    )
    d.polygon([(LAMP_X - 6, roof_top + 4), (LAMP_X + 6, roof_top + 4), (LAMP_X, roof_top - 9)], fill=post_dark)
    d.ellipse((LAMP_X - 2.5, roof_top - 12, LAMP_X + 2.5, roof_top - 7), fill=post_dark)

    # Soft resting snow pillow on top of the lantern roof
    snow_cap_col = lerp_rgb((152, 168, 200), (242, 220, 184), intensity * 0.45) + (238,)
    d.polygon(
        [
            (LAMP_X - 19, glass_top - 1),
            (LAMP_X - 6, roof_top + 3),
            (LAMP_X + 6, roof_top + 3),
            (LAMP_X + 19, glass_top - 1),
            (LAMP_X + 12, glass_top - 4),
            (LAMP_X - 12, glass_top - 4),
        ],
        fill=snow_cap_col,
    )


def draw_paw_prints(canvas: Image.Image, fox_x: float) -> None:
    """Subtle snow indentations left behind as the fox walks onto the slope."""
    d = ImageDraw.Draw(canvas, "RGBA")
    start_x = -12.0
    step_dx = 19.0
    px = start_x
    idx = 0
    while px < fox_x - 14.0:
        py = slope_y(px) + (2.0 if idx % 2 == 0 else -1.5)
        d.ellipse((px - 4.0, py - 1.5, px + 4.0, py + 2.0), fill=(72, 86, 122, 110))
        px += step_dx
        idx += 1


def draw_fox(
    canvas: Image.Image,
    x: float,
    t: float,
    speed: float,
    walk_phase: float,
    head_lift: float,
    ear_perk: float,
    light: float,
) -> None:
    """
    Draws an expressive small illustrated fox facing right, with articulated
    walk cycle, flowing bushy tail, upward head tilt, and warm lamp rim lighting.
    """
    ground_y = slope_y(x)
    d = ImageDraw.Draw(canvas, "RGBA")

    # Gentle ground slope angle so body aligns naturally with hill
    slope_angle = math.atan2(slope_y(x + 14.0) - slope_y(x - 14.0), 28.0)

    # Fox colors shifting subtly from cool dusk sienna to warmly lit russet
    coat_base = lerp_rgb((112, 54, 46), (206, 98, 48), light * 0.85)
    coat_dark = lerp_rgb((64, 34, 38), (118, 48, 32), light * 0.72)
    cream = lerp_rgb((168, 166, 178), (248, 232, 198), light * 0.82)
    rim_gold = (255, 220, 146, int(215 * clamp(light)))
    dark_ink = (26, 20, 26, 255)

    # Subtle contact & cast shadow on the snow
    shadow_shift = -16.0 * light
    shadow_w = 29.0 + 16.0 * light
    d.ellipse(
        (x - shadow_w + shadow_shift, ground_y - 3.0, x + 22.0 + shadow_shift * 0.25, ground_y + 7.5),
        fill=(32, 40, 68, int(95 + 40 * light)),
    )

    # Breathing bob & walk bounce
    bob = -abs(math.sin(walk_phase)) * 3.0 * speed + math.sin(t * 2.8) * 0.9 * (1.0 - speed)
    body_cx = x
    body_cy = ground_y - 23.0 + bob

    def rot_pt(lx: float, ly: float, pivot_x: float = body_cx, pivot_y: float = body_cy, ang: float = slope_angle) -> tuple[float, float]:
        ca, sa = math.cos(ang), math.sin(ang)
        return (pivot_x + lx * ca - ly * sa, pivot_y + lx * sa + ly * ca)

    # Helper to draw an articulated leg
    def draw_leg(hip_lx: float, phase_offset: float, color: tuple[int, int, int]) -> None:
        hx, hy = rot_pt(hip_lx, 6.0)
        swing = math.sin(walk_phase + phase_offset) * 8.5 * speed
        lift = max(0.0, math.cos(walk_phase + phase_offset)) * 4.5 * speed
        # Slightly tucked/settled stance when stopped
        kx = hx + swing * 0.55 + (1.2 if hip_lx > 0 else -1.5) * (1.0 - speed)
        ky = lerp(hy, ground_y - lift, 0.52)
        fx = hx + swing
        fy = slope_y(fx) + 1.0 - lift

        d.line((hx, hy, kx, ky), fill=color + (255,), width=6)
        d.line((kx, ky, fx, fy), fill=color + (255,), width=4)
        # Dark paw sock
        d.line((lerp(kx, fx, 0.45), lerp(ky, fy, 0.45), fx, fy), fill=dark_ink, width=4)
        d.ellipse((fx - 2.6, fy - 2.0, fx + 3.0, fy + 2.0), fill=dark_ink)

    # Back-side legs first (darker)
    draw_leg(-14.0, math.pi, coat_dark)
    draw_leg(11.0, 0.0, coat_dark)

    # Flowing bushy tail behind body
    tail_sway = math.sin(t * 2.4 - 0.8) * 3.8 + math.sin(walk_phase) * 2.5 * speed
    t_root = rot_pt(-21.0, -1.0)
    t_pts_top = [
        t_root,
        rot_pt(-33.0, -9.0 + tail_sway * 0.4),
        rot_pt(-48.0, -10.5 + tail_sway * 0.8),
        rot_pt(-58.0, -4.0 + tail_sway),
    ]
    t_pts_bot = [
        rot_pt(-58.0, -4.0 + tail_sway),
        rot_pt(-46.0, 4.5 + tail_sway * 0.7),
        rot_pt(-31.0, 6.5 + tail_sway * 0.35),
        rot_pt(-20.0, 6.0),
    ]
    d.polygon(t_pts_top + t_pts_bot, fill=coat_base + (255,))
    # Fluffy cream tail tip
    tip_poly = [
        rot_pt(-49.0, -9.8 + tail_sway * 0.82),
        rot_pt(-59.0, -4.0 + tail_sway),
        rot_pt(-48.0, 3.6 + tail_sway * 0.72),
        rot_pt(-45.5, -2.5 + tail_sway * 0.75),
    ]
    d.polygon(tip_poly, fill=cream + (255,))
    if light > 0.02:
        d.line(t_pts_top, fill=rim_gold, width=2)

    # Body torso silhouette
    torso_poly = [
        rot_pt(-21.0, -4.0),
        rot_pt(-10.0, -10.0),
        rot_pt(6.0, -9.5),
        rot_pt(18.0, -6.5),
        rot_pt(22.0, 1.5),
        rot_pt(14.0, 9.0),
        rot_pt(-3.0, 8.5),
        rot_pt(-17.0, 6.5),
    ]
    d.polygon(torso_poly, fill=coat_base + (255,))

    # Soft pale chest ruff
    chest_poly = [
        rot_pt(12.0, -3.0),
        rot_pt(22.5, -1.5),
        rot_pt(20.5, 8.0),
        rot_pt(11.0, 7.5),
    ]
    d.polygon(chest_poly, fill=cream + (255,))

    # Front-side legs (primary coat tone)
    draw_leg(-11.0, 0.0, coat_base)
    draw_leg(14.0, math.pi, coat_base)

    # Articulated neck & head rotating smoothly upward toward the lantern
    neck_x, neck_y = rot_pt(17.0, -6.0)
    head_angle = slope_angle - 0.10 - head_lift * 0.62 - ear_perk * 0.06
    head_cx, head_cy = rot_pt(6.5, -8.5 - head_lift * 2.5, neck_x, neck_y, head_angle)

    def hpt(lx: float, ly: float) -> tuple[float, float]:
        return rot_pt(lx, ly, head_cx, head_cy, head_angle)

    # Neck bridge
    d.polygon([rot_pt(10.0, -8.5), hpt(-4.0, -4.0), hpt(4.0, 6.5), rot_pt(20.0, 2.5)], fill=coat_base + (255,))

    # Back ear
    d.polygon([hpt(-4.0, -5.0), hpt(-7.0 - ear_perk * 1.2, -20.0), hpt(3.5, -9.0)], fill=coat_dark + (255,))
    # Front ear
    d.polygon([hpt(-7.5, -3.0), hpt(-9.5 - ear_perk * 1.4, -18.5), hpt(1.5, -7.5)], fill=coat_base + (255,))
    # Ear dark tips & warm cream inner ear
    d.polygon([hpt(-8.2, -13.0), hpt(-9.5 - ear_perk * 1.4, -18.5), hpt(-4.4, -13.6)], fill=dark_ink)
    d.polygon([hpt(-6.2, -6.0), hpt(-6.5, -13.5), hpt(-1.6, -8.0)], fill=cream + (225,))

    # Fox head & pointed muzzle
    head_poly = [
        hpt(-8.5, -5.5),
        hpt(-1.5, -9.5),
        hpt(8.5, -6.2),
        hpt(20.5, -0.8),
        hpt(19.5, 2.5),
        hpt(7.5, 5.5),
        hpt(-3.5, 6.0),
        hpt(-9.0, 1.5),
    ]
    d.polygon(head_poly, fill=coat_base + (255,))

    # Cream cheek / lower jaw
    cheek_poly = [
        hpt(-4.0, 1.5),
        hpt(17.5, 1.2),
        hpt(16.0, 3.3),
        hpt(6.5, 5.6),
        hpt(-3.5, 5.8),
    ]
    d.polygon(cheek_poly, fill=cream + (255,))

    # Small dark nose tip
    nx, ny = hpt(20.2, 0.2)
    d.ellipse((nx - 2.3, ny - 2.0, nx + 2.3, ny + 2.0), fill=dark_ink)

    # Expressive eye (subtle glint when lamp illuminates)
    ex, ey = hpt(6.2, -2.5)
    d.ellipse((ex - 1.7, ey - 1.4, ex + 1.7, ey + 1.4), fill=dark_ink)
    if light > 0.15:
        d.ellipse((ex - 0.5, ey - 1.0, ex + 0.9, ey + 0.4), fill=(255, 238, 190, int(235 * light)))

    # Warm amber rim highlight hugging the top silhouette once the lamp is lit
    if light > 0.02:
        d.line(
            [rot_pt(-18.0, -5.2), rot_pt(-8.0, -10.2), rot_pt(6.5, -9.8), rot_pt(17.5, -6.5)],
            fill=rim_gold,
            width=2,
        )
        d.line([hpt(-1.5, -9.5), hpt(8.5, -6.2), hpt(20.0, -0.9)], fill=rim_gold, width=2)


def make_lamp_glow_layers() -> tuple[np.ndarray, np.ndarray]:
    """Precomputes radial glow map and warm ground snow illumination map (float32, 0..1)."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)

    # Air glow centered slightly below bulb (subtle downward gravity feel)
    dx = xx - LAMP_X
    dy = yy - BULB_Y
    dist = np.sqrt(dx * dx + dy * dy)
    wide_glow = np.exp(-((dist / 245.0) ** 1.55)) * 0.44
    mid_glow = np.exp(-((dist / 98.0) ** 1.6)) * 0.62
    core_glow = np.exp(-((dist / 34.0) ** 1.8)) * 0.92

    # Soft downward cone beneath lantern
    cone_dy = np.maximum(0.0, dy)
    cone_spread = 28.0 + cone_dy * 0.72
    cone_mask = np.where(dy > -12.0, np.exp(-((dx / cone_spread) ** 2)) * np.exp(-cone_dy / 265.0), 0.0) * 0.36

    air_mask = np.clip(wide_glow + mid_glow + core_glow + cone_mask, 0.0, 1.0)

    # Snow ground illumination ellipse centered on the slope beneath the lamp
    sy_arr = np.array([slope_y(float(x)) for x in range(WIDTH)], dtype=np.float32)[None, :]
    slope_mask = (yy >= sy_arr).astype(np.float32)
    gx = (xx - (LAMP_X - 28.0)) / 185.0
    gy = (yy - (slope_y(LAMP_X) + 28.0)) / 78.0
    ground_mask = np.exp(-(gx * gx + gy * gy) * 1.15) * slope_mask

    return air_mask, ground_mask


def generate_snowflakes() -> list[dict[str, float]]:
    """Creates deterministic multi-depth snowflake particles."""
    rng = random.Random(2026)
    flakes: list[dict[str, float]] = []
    # (count, size_min, size_max, speed_min, speed_max, alpha_min, alpha_max, wind_bias)
    layers = [
        (85, 0.9, 1.7, 26.0, 44.0, 65, 130, 14.0),
        (55, 1.8, 3.0, 48.0, 74.0, 110, 185, 22.0),
        (26, 3.2, 4.9, 78.0, 115.0, 145, 220, 32.0),
    ]
    for count, s0, s1, v0, v1, a0, a1, wind in layers:
        for _ in range(count):
            flakes.append(
                {
                    "x0": rng.uniform(0.0, WIDTH),
                    "y0": rng.uniform(0.0, HEIGHT),
                    "r": rng.uniform(s0, s1),
                    "vy": rng.uniform(v0, v1),
                    "vx": wind + rng.uniform(-7.0, 10.0),
                    "amp": rng.uniform(4.0, 15.0),
                    "freq": rng.uniform(1.1, 2.7),
                    "phase": rng.uniform(0.0, math.tau),
                    "alpha": rng.uniform(a0, a1),
                }
            )
    return flakes


def draw_snow(canvas: Image.Image, flakes: list[dict[str, float]], t: float, light: float) -> None:
    """Renders drifting snowflakes that catch golden light inside the lamp radius."""
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for f in flakes:
        x = (f["x0"] + f["vx"] * t + f["amp"] * math.sin(f["freq"] * t + f["phase"])) % (WIDTH + 20) - 10
        y = (f["y0"] + f["vy"] * t) % (HEIGHT + 20) - 10
        # Fade gently out near the very bottom foreground
        r = f["r"]
        base_col = (212, 224, 245)
        alpha = f["alpha"]

        if light > 0.01:
            dx = x - LAMP_X
            dy = y - (BULB_Y + 38.0)
            dist = math.sqrt(dx * dx + dy * dy)
            warmth = math.exp(-((dist / 165.0) ** 1.7)) * light
            if warmth > 0.04:
                base_col = lerp_rgb(base_col, (255, 226, 152), clamp(warmth * 1.4))
                alpha = min(250.0, alpha + 95.0 * warmth)

        d.ellipse((x - r, y - r, x + r, y + r), fill=base_col + (int(alpha),))
    canvas.alpha_composite(layer)


def build_vignette() -> np.ndarray:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nx = (xx / WIDTH - 0.5) * 2.0
    ny = (yy / HEIGHT - 0.5) * 2.0
    r2 = nx * nx * 0.85 + ny * ny * 0.72
    return np.clip(1.0 - 0.34 * np.clip(r2 - 0.25, 0.0, 1.5), 0.58, 1.0)[..., None]


def synthesize_audio(wav_path: Path) -> None:
    """
    Synthesizes an original stereo 44.1 kHz procedural soundtrack:
    - Quiet dusk wind bed slowly panning L/R
    - Sparse warm twilight bell/pad chord (D minor -> Fadd9 warmth at lamp ignition)
    - Soft rhythmic snow-crunch footsteps synchronized with fox walk
    - Delicate relay click + warm incandescent swell at 2.5s
    """
    n = int(SAMPLE_RATE * DURATION)
    t = np.linspace(0.0, DURATION, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(1337)

    # 1. Soft stereo dusk wind (low-pass smoothed white noise, slow pan)
    def smooth_noise(seed_offset: int, alpha: float) -> np.ndarray:
        raw = np.random.default_rng(2000 + seed_offset).standard_normal(n)
        out = np.zeros(n, dtype=np.float64)
        # Fast two-pole moving smooth approximation using cumulative filter
        win = max(8, int(alpha))
        kernel = np.hanning(win)
        kernel /= kernel.sum()
        out = np.convolve(raw, kernel, mode="same")
        return out / (np.max(np.abs(out)) + 1e-6)

    wind_base_l = smooth_noise(1, 210)
    wind_base_r = smooth_noise(2, 230)
    wind_gust = 0.62 + 0.38 * np.sin(2.0 * math.pi * 0.24 * t - 0.6)
    pan = 0.5 + 0.16 * np.sin(2.0 * math.pi * 0.18 * t)
    wind_l = wind_base_l * wind_gust * (1.0 - pan * 0.35) * 0.12
    wind_r = wind_base_r * wind_gust * (0.65 + pan * 0.35) * 0.12

    # 2. Quiet dusk ambient pad (D3 + A3 + F4 very soft sines)
    env_pad = np.minimum(1.0, t / 0.85) * np.minimum(1.0, (DURATION - t) / 0.65)
    pad = (
        0.055 * np.sin(2.0 * math.pi * 146.83 * t)
        + 0.038 * np.sin(2.0 * math.pi * 220.00 * t + 0.4)
        + 0.022 * np.sin(2.0 * math.pi * 349.23 * t + 1.1)
    ) * env_pad

    left = wind_l + pad * 0.96
    right = wind_r + pad * 1.04

    # 3. Soft fox snow-crunch footsteps (0.14s to 1.85s)
    step_times = [0.16, 0.37, 0.58, 0.79, 1.00, 1.21, 1.43, 1.67]
    for i, st in enumerate(step_times):
        start_i = int(st * SAMPLE_RATE)
        dur_i = int(0.095 * SAMPLE_RATE)
        end_i = min(n, start_i + dur_i)
        if end_i <= start_i:
            continue
        seg_t = np.linspace(0.0, 1.0, end_i - start_i)
        env = np.sin(seg_t * math.pi) ** 1.7 * np.exp(-seg_t * 2.2)
        crunch = rng.standard_normal(end_i - start_i)
        # Band-limit slightly with short hanning kernel for soft powdery snow feel
        k = np.hanning(11)
        k /= k.sum()
        crunch = np.convolve(crunch, k, mode="same")
        crunch = crunch / (np.max(np.abs(crunch)) + 1e-6)
        # Slight stereo follow as fox walks from left toward center
        fx_pan = clamp(i / len(step_times) * 0.48 + 0.14)
        amp = 0.095 * (1.0 - 0.25 * (i / len(step_times)))
        left[start_i:end_i] += crunch * env * amp * (1.0 - fx_pan * 0.5)
        right[start_i:end_i] += crunch * env * amp * (0.5 + fx_pan * 0.5)

    # 4. At 2.5s: lamp relay click + warm harmonic bloom + delicate sparkle chimes
    click_i = int(LAMP_ON_TIME * SAMPLE_RATE)
    # Crisp soft mechanical click (18ms)
    cl_len = int(0.022 * SAMPLE_RATE)
    cl_end = min(n, click_i + cl_len)
    ct = np.linspace(0.0, (cl_end - click_i) / SAMPLE_RATE, cl_end - click_i, endpoint=False)
    click = (
        0.24 * np.sin(2.0 * math.pi * 1650.0 * ct) * np.exp(-ct * 260.0)
        + 0.14 * rng.standard_normal(len(ct)) * np.exp(-ct * 340.0)
    )
    left[click_i:cl_end] += click * 0.78
    right[click_i:cl_end] += click * 1.0

    # Warm incandescent chord swell (F4 - A4 - C5 - E5 soft glow)
    dt = np.maximum(0.0, t - LAMP_ON_TIME)
    on_mask = t >= LAMP_ON_TIME
    swell_env = (1.0 - np.exp(-dt * 4.8)) * np.exp(-dt * 0.85) * on_mask * np.minimum(1.0, (DURATION - t) / 0.35)
    warm_chord = (
        0.085 * np.sin(2.0 * math.pi * 293.66 * dt)
        + 0.068 * np.sin(2.0 * math.pi * 349.23 * dt)
        + 0.056 * np.sin(2.0 * math.pi * 440.00 * dt)
        + 0.042 * np.sin(2.0 * math.pi * 523.25 * dt)
        + 0.024 * np.sin(2.0 * math.pi * 659.25 * dt)
    ) * swell_env

    # Gentle electric filament hum
    hum = 0.018 * (np.sin(2.0 * math.pi * 120.0 * dt) + 0.35 * np.sin(2.0 * math.pi * 240.0 * dt)) * swell_env

    # Delicate celesta-like shimmer notes at ignition
    chimes = [(2.51, 880.0, 0.065), (2.63, 1046.5, 0.052), (2.82, 1318.5, 0.040)]
    shimmer_l = np.zeros(n, dtype=np.float64)
    shimmer_r = np.zeros(n, dtype=np.float64)
    for idx, (ct0, freq, amp) in enumerate(chimes):
        ci = int(ct0 * SAMPLE_RATE)
        cd = np.maximum(0.0, t - ct0)
        cmask = t >= ct0
        cenv = (1.0 - np.exp(-cd * 120.0)) * np.exp(-cd * 3.4) * cmask
        tone = (np.sin(2.0 * math.pi * freq * cd) + 0.25 * np.sin(2.0 * math.pi * freq * 2.0 * cd)) * cenv * amp
        shimmer_l += tone * (0.95 if idx % 2 == 0 else 0.72)
        shimmer_r += tone * (0.72 if idx % 2 == 0 else 1.0)

    left += warm_chord * 0.92 + hum * 0.8 + shimmer_l
    right += warm_chord * 1.05 + hum * 1.0 + shimmer_r

    # Soft limiter & normalize safely to avoid clipping
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / peak * 0.80
    stereo = np.clip(stereo, -0.95, 0.95)
    pcm = (stereo * 32767.0).astype("<i2")

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def render_video() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_rgb, _, _ = build_sky_and_backdrop()
    air_glow_map, ground_glow_map = make_lamp_glow_layers()
    vignette = build_vignette()
    flakes = generate_snowflakes()
    rng_grain = np.random.default_rng(77)

    air_col = np.array([255.0, 198.0, 106.0], dtype=np.float32)
    ground_col = np.array([255.0, 214.0, 134.0], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        synthesize_audio(wav_path)

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ac",
            "2",
            "-ar",
            str(SAMPLE_RATE),
            "-shortest",
            "-movflags",
            "+faststart",
            str(OUT_MP4),
        ]

        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        for frame_idx in range(NUM_FRAMES):
            t = frame_idx / FPS
            light = lamp_intensity(t)
            fx, speed, wphase, hlift, eperk = fox_state(t)

            # Start from crisp static twilight backdrop + snow slope
            frame_rgb = base_rgb.copy()

            # Warm illumination cast onto the snow slope beneath the lamp
            if light > 0.005:
                gmask = ground_glow_map[..., None] * light * 0.68
                frame_rgb = frame_rgb * (1.0 - gmask) + ground_col * gmask

            canvas = Image.fromarray(np.clip(frame_rgb, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

            # Subtle paw prints behind the fox
            draw_paw_prints(canvas, fx)

            # Street lamp post & lantern
            draw_street_lamp(canvas, light)

            # Small illustrated fox
            draw_fox(canvas, fx, t, speed, wphase, hlift, eperk, light)

            # Volumetric soft warm air glow around the lamp (additive screen blend)
            if light > 0.005:
                arr = np.array(canvas.convert("RGB"), dtype=np.float32)
                glow_add = air_glow_map[..., None] * air_col * (light * 0.78)
                arr = 255.0 - (255.0 - arr) * (1.0 - np.clip(glow_add / 255.0, 0.0, 0.96))
                canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

            # Drifting multi-depth snowfall (warmly gilded near the lit lamp)
            draw_snow(canvas, flakes, t, light)

            # Final soft vignette & subtle anti-banding film grain
            out_arr = np.array(canvas.convert("RGB"), dtype=np.float32)
            out_arr *= vignette
            grain = rng_grain.normal(0.0, 1.35, size=(HEIGHT, WIDTH, 1)).astype(np.float32)
            out_arr = np.clip(out_arr + grain, 0.0, 255.0).astype(np.uint8)

            proc.stdin.write(out_arr.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    print(f"RENDER_MS={elapsed_ms}")
    print(f"OUT_MP4={OUT_MP4}")


if __name__ == "__main__":
    render_video()
