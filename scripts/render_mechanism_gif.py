"""Render a synchronized Traveling Words introductory mechanism GIF:
Left: Translucent frosted-glass 3D sphere showing Emb -> (scaled residual write Δh/||h||
pointing outward or inward off the sphere) -> (RMSNorm radial pull-back onto sphere) -> Target.
Right: Classic 4-Layer Pre-RMSNorm Transformer block schematic (Emb -> Layer 1..4 [Attn/FFN
residual blocks] -> Final RMSNorm -> Target) synchronized 1-to-1 with every frame on the left.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(os.environ.get("OUT_DIR", "./outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR = OUT_DIR / "frames_mech"
FRAME_DIR.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def _find_font(candidates: list[str]) -> str | None:
    for p in candidates:
        if Path(p).is_file():
            return p
    return None

def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    is_bold = "Bold" in path or "bold" in path
    cands = [path] + (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ] if is_bold else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for fp in cands:
        if not Path(fp).is_file():
            continue
        for idx in (2, 0):
            try:
                f = ImageFont.truetype(fp, size=size, index=idx)
                if "SC" in " ".join(f.getname()) or not fp.endswith(".ttc"):
                    return f
            except Exception:
                pass
        try:
            return ImageFont.truetype(fp, size=size, index=0)
        except Exception:
            pass
    return ImageFont.load_default()


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def cam_matrix(azim_deg: float, elev_deg: float) -> np.ndarray:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    right = np.array([-sa, ca, 0.0])
    forward = np.array([ca * ce, sa * ce, se])
    up = np.array([-ca * se, -sa * se, ce])
    return np.stack([right, up, forward], axis=0)


def project_pts(pts: np.ndarray, R: np.ndarray, cx: float, cy: float, radius: float):
    cam = pts @ R.T
    return cx + cam[:, 0] * radius, cy - cam[:, 1] * radius, cam[:, 2]


def project_one(pt: np.ndarray, R: np.ndarray, cx: float, cy: float, radius: float) -> tuple[float, float, float]:
    c = R @ pt
    return float(cx + c[0] * radius), float(cy - c[1] * radius), float(c[2])


def build_sphere_layers(radius_px: int, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = 2 * radius_px + 4
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    u = (xx - cx) / radius_px
    v = -(yy - cy) / radius_px
    r2 = u * u + v * v
    r = np.sqrt(np.maximum(r2, 0.0))
    aa = np.clip((1.0 - r) * radius_px + 0.5, 0.0, 1.0)
    nz = np.sqrt(np.maximum(1.0 - np.minimum(r2, 1.0), 0.0))

    z_world_front = R[0, 2] * u + R[1, 2] * v + R[2, 2] * nz
    z_world_back = R[0, 2] * u + R[1, 2] * v - R[2, 2] * nz

    def tint_from_z(zw: np.ndarray) -> np.ndarray:
        t = np.clip((zw + 1.0) * 0.5, 0.0, 1.0)
        stops = np.array([0.0, 0.45, 0.82, 1.0], dtype=np.float32)
        cols = np.array([
            [71, 85, 105],
            [147, 197, 253],
            [219, 234, 254],
            [248, 250, 252],
        ], dtype=np.float32)
        out = np.zeros((*zw.shape, 3), dtype=np.float32)
        for ch in range(3):
            out[..., ch] = np.interp(t, stops, cols[:, ch])
        return out

    L = np.array([-0.42, 0.54, 0.73], dtype=np.float32)
    L /= np.linalg.norm(L)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = (L + V)
    H /= np.linalg.norm(H)

    back_rgb = tint_from_z(z_world_back) * 0.92 + 18.0
    back_alpha = (0.10 + 0.06 * (1.0 - nz)) * aa
    back_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    back_rgba[..., :3] = np.clip(back_rgb, 0, 255).astype(np.uint8)
    back_rgba[..., 3] = np.clip(back_alpha * 255, 0, 255).astype(np.uint8)

    ndotl = np.clip(u * L[0] + v * L[1] + nz * L[2], 0.0, 1.0)
    ndoth = np.clip(u * H[0] + v * H[1] + nz * H[2], 0.0, 1.0)
    diffuse = 0.50 + 0.55 * ndotl
    spec = np.power(ndoth, 34.0) * 0.85
    fresnel = np.power(1.0 - nz, 2.3)

    base_rgb = tint_from_z(z_world_front) * diffuse[..., None]
    rim_col = np.array([100.0, 149.0, 215.0], dtype=np.float32)
    front_rgb = base_rgb * (1.0 - 0.35 * fresnel[..., None]) + rim_col * (0.45 * fresnel[..., None]) + 255.0 * spec[..., None]
    front_alpha = np.clip(0.14 + 0.27 * fresnel + 0.30 * spec, 0.0, 0.68) * aa

    front_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    front_rgba[..., :3] = np.clip(front_rgb, 0, 255).astype(np.uint8)
    front_rgba[..., 3] = np.clip(front_alpha * 255, 0, 255).astype(np.uint8)
    return back_rgba, front_rgba


def make_grid_curves():
    curves = []
    u = np.linspace(0, 2 * np.pi, 120)
    for lat_deg in (-45, 0, 45):
        lat = math.radians(lat_deg)
        pts = np.stack([np.cos(lat) * np.cos(u), np.cos(lat) * np.sin(u), np.full_like(u, math.sin(lat))], axis=-1)
        curves.append((pts, lat_deg == 0))
    v = np.linspace(-np.pi / 2, np.pi / 2, 90)
    for lon_deg in (0, 90, 180, 270):
        lon = math.radians(lon_deg)
        pts = np.stack([np.cos(v) * math.cos(lon), np.cos(v) * math.sin(lon), np.sin(v)], axis=-1)
        curves.append((pts, False))
    return curves


GRID_CURVES = make_grid_curves()


def slerp_arc(p0: np.ndarray, p1: np.ndarray, n: int = 18) -> np.ndarray:
    dot = float(np.clip(np.dot(p0, p1), -1.0, 1.0))
    omega = math.acos(dot)
    pts = []
    for k in range(n + 1):
        s = k / n
        if omega < 1e-4:
            v = unit((1 - s) * p0 + s * p1)
        else:
            so = math.sin(omega)
            v = (math.sin((1 - s) * omega) / so) * p0 + (math.sin(s * omega) / so) * p1
        pts.append(v)
    return np.asarray(pts)


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, color, width: int, dash_len: float = 10.0, gap_len: float = 8.0):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash_len, dist)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=color, width=width)
        pos += dash_len + gap_len


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int, int],
    width: int = 7,
    head_len: float = 22.0,
    head_w: float = 15.0,
    dashed: bool = False,
    halo: bool = True,
):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        return
    ux, uy = dx / dist, dy / dist
    hl = min(head_len, dist * 0.45)
    hw = head_w * (hl / head_len)
    sx, sy = x1 - ux * hl * 0.72, y1 - uy * hl * 0.72

    if halo and not dashed:
        draw.line([(x0, y0), (sx, sy)], fill=(255, 255, 255, min(200, color[3])), width=width + 5)

    if dashed:
        draw_dashed_line(draw, (x0, y0), (sx, sy), color, width=width, dash_len=11.0, gap_len=8.0)
    else:
        draw.line([(x0, y0), (sx, sy)], fill=color, width=width)

    px, py = -uy, ux
    base_x, base_y = x1 - ux * hl, y1 - uy * hl
    tri = [
        (x1, y1),
        (base_x + px * (hw * 0.55), base_y + py * (hw * 0.55)),
        (base_x - px * (hw * 0.55), base_y - py * (hw * 0.55)),
    ]
    if halo:
        tri_h = [
            (x1 + ux * 2.5, y1 + uy * 2.5),
            (base_x + px * (hw * 0.68) - ux * 2, base_y + py * (hw * 0.68) - uy * 2),
            (base_x - px * (hw * 0.68) - ux * 2, base_y - py * (hw * 0.68) - uy * 2),
        ]
        draw.polygon(tri_h, fill=(255, 255, 255, min(200, color[3])))
    draw.polygon(tri, fill=color)


def draw_diamond(draw: ImageDraw.ImageDraw, x: float, y: float, r: float, fill, outline, outline_w: int = 3):
    poly = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
    draw.polygon(poly, fill=fill)
    draw.line(poly + [poly[0]], fill=outline, width=outline_w)


def draw_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font, text_color, bg=(255, 255, 255, 235), border=(226, 232, 240, 235), pad_x=10, pad_y=5):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle([x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y], radius=10, fill=bg, outline=border, width=2)
    draw.text((x - bbox[0], y - bbox[1]), text, font=font, fill=text_color)


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw * 0.5 - bbox[0], cy - th * 0.5 - bbox[1]), text, font=font, fill=fill)


def build_4layer_trajectory():
    """4-Layer Transformer (8 sublayer writes: L1..L4 x Attn/FFN) on S^2.
    At every step: h̃ = ĥ_t + Δh_t / ||h_t|| (off-sphere: r>1 outward or r<1 inward),
    then RMSNorm radially projects h̃ back onto S^2: ĥ_{t+1} = h̃ / ||h̃||.
    """
    def sph(lon_deg: float, lat_deg: float) -> np.ndarray:
        lo, la = math.radians(lon_deg), math.radians(lat_deg)
        return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)

    # 9 surface waypoints: Emb + 8 post-sublayer unit vectors ending squarely at Target 'Berlin'
    h_hat = [
        sph(-42, -32),  # 0: Emb (clearly visible front-lower-left, away from silhouette edge)
        sph(-28, -14),  # 1: L1.Attn (outward write clearly visible above/left)
        sph(-14,   4),  # 2: L1.FFN
        sph(  2,  -8),  # 3: L2.Attn (inward dip)
        sph( 14,  12),  # 4: L2.FFN
        sph( 24,  24),  # 5: L3.Attn (inward pull)
        sph( 32,  16),  # 6: L3.FFN
        sph( 38,  34),  # 7: L4.Attn (inward align)
        sph( 44,  46),  # 8: L4.FFN == Target 'Berlin'
    ]
    target_pos = h_hat[-1].copy()

    step_meta = [
        {"layer": 1, "name": "L1 · Attn", "sub": "Attn", "kind": "attn", "r_off": 1.38},
        {"layer": 1, "name": "L1 · FFN",  "sub": "FFN",  "kind": "ffn",  "r_off": 1.32},
        {"layer": 2, "name": "L2 · Attn", "sub": "Attn", "kind": "attn", "r_off": 0.72},
        {"layer": 2, "name": "L2 · FFN",  "sub": "FFN",  "kind": "ffn",  "r_off": 1.34},
        {"layer": 3, "name": "L3 · Attn", "sub": "Attn", "kind": "attn", "r_off": 0.75},
        {"layer": 3, "name": "L3 · FFN",  "sub": "FFN",  "kind": "ffn",  "r_off": 1.30},
        {"layer": 4, "name": "L4 · Attn", "sub": "Attn", "kind": "attn", "r_off": 0.80},
        {"layer": 4, "name": "L4 · FFN",  "sub": "FFN",  "kind": "ffn",  "r_off": 1.24},
    ]

    steps = []
    for k, m in enumerate(step_meta):
        h_prev = h_hat[k]
        h_next = h_hat[k + 1]
        r_off = m["r_off"]
        h_tilde = r_off * h_next
        delta_scaled = h_tilde - h_prev
        ang_next = math.degrees(math.acos(float(np.clip(np.dot(h_next, target_pos), -1.0, 1.0))))
        steps.append({
            **m,
            "idx": k + 1,
            "h_prev": h_prev,
            "h_next": h_next,
            "h_tilde": h_tilde,
            "delta_scaled": delta_scaled,
            "ang_to_target": ang_next,
            "color": "#10b981" if m["kind"] == "attn" else "#f59e0b",
        })

    anchors = [
        {"label": "Emb (':')", "pos": h_hat[0], "color": "#334155", "is_target": False, "is_start": True},
        {"label": "Target: Berlin", "pos": target_pos, "color": "#e63946", "is_target": True, "is_start": False},
        {"label": "Paris", "pos": sph(-58, 42), "color": "#64748b", "is_target": False, "is_start": False},
        {"label": "Tokyo", "pos": sph(68, -36), "color": "#64748b", "is_target": False, "is_start": False},
    ]
    ang_emb = math.degrees(math.acos(float(np.clip(np.dot(h_hat[0], target_pos), -1.0, 1.0))))
    return {
        "h_hat": h_hat,
        "raw_h0_r": 0.74,
        "ang_emb": ang_emb,
        "steps": steps,
        "anchors": anchors,
    }


def render_left_sphere(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: int,
    R: np.ndarray,
    data: dict,
    state: dict,
    fonts: dict,
    lang: str = "zh",
):
    """Left translucent frosted-glass 3D sphere with Emb -> Δh/||h|| (out/in) -> RMSNorm pull-back."""
    sh_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh_layer)
    sh_y = cy + radius * 1.09
    for k, a in [(1.0, 8), (0.76, 12), (0.52, 16)]:
        sd.ellipse([cx - radius * 0.68 * k, sh_y - radius * 0.11 * k, cx + radius * 0.68 * k, sh_y + radius * 0.11 * k], fill=(15, 23, 42, a))
    canvas.alpha_composite(sh_layer)

    back_rgba, front_rgba = build_sphere_layers(radius, R)
    half = back_rgba.shape[0] // 2
    ox, oy = int(cx - half), int(cy - half)

    # 1) Back glass shell
    canvas.alpha_composite(Image.fromarray(back_rgba, "RGBA"), dest=(ox, oy))

    # 2) Back grid + interior vectors
    back_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(back_layer)

    for pts, is_eq in GRID_CURVES:
        px, py, pz = project_pts(pts, R, cx, cy, radius)
        col = (71, 85, 105, 42) if is_eq else (100, 116, 139, 25)
        w = 3 if is_eq else 2
        for i in range(len(pts) - 1):
            if 0.5 * (pz[i] + pz[i + 1]) < 0.0:
                bd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=w)

    for a in data["anchors"]:
        ax, ay, _ = project_one(a["pos"], R, cx, cy, radius)
        rgb = hex_to_rgb(a["color"])
        if a["is_target"]:
            draw_dashed_line(bd, (cx, cy), (ax, ay), (*rgb, 115), width=3, dash_len=9, gap_len=9)
        elif a["is_start"]:
            draw_dashed_line(bd, (cx, cy), (ax, ay), (*rgb, 75), width=2, dash_len=8, gap_len=9)

    bd.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(15, 23, 42, 185))

    cur_vec = state["cur_vec"]
    prev_vec = state["prev_vec"]
    off_vec = state["off_vec"]
    delta_start = state["delta_start"]
    delta_tip = state["delta_tip"]
    delta_col = state["delta_col"]
    pull_from = state["pull_from"]
    pull_to = state["pull_to"]

    if prev_vec is not None:
        px, py, _ = project_one(prev_vec, R, cx, cy, radius)
        draw_arrow(bd, (cx, cy), (px, py), (30, 41, 59, 135), width=6, head_len=19, head_w=13, halo=False)

    if cur_vec is not None:
        vx, vy, _ = project_one(cur_vec, R, cx, cy, radius)
        draw_arrow(bd, (cx, cy), (vx, vy), state["cur_vec_col"], width=8, head_len=24, head_w=16, dashed=state["cur_vec_dashed"], halo=True)

    if delta_start is not None and delta_tip is not None and np.linalg.norm(delta_tip) < 0.99:
        sx, sy, _ = project_one(delta_start, R, cx, cy, radius)
        tx, ty, _ = project_one(delta_tip, R, cx, cy, radius)
        draw_arrow(bd, (sx, sy), (tx, ty), (*hex_to_rgb(delta_col), 245), width=8, head_len=23, head_w=15, halo=True)

    canvas.alpha_composite(back_layer)

    # 3) Front glass shell
    canvas.alpha_composite(Image.fromarray(front_rgba, "RGBA"), dest=(ox, oy))

    # 4) Front grid + surface geodesic hops + exterior arrows + anchors
    front_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(front_layer)

    for pts, is_eq in GRID_CURVES:
        px, py, pz = project_pts(pts, R, cx, cy, radius)
        col = (30, 41, 59, 98) if is_eq else (71, 85, 105, 52)
        w = 4 if is_eq else 2
        for i in range(len(pts) - 1):
            if 0.5 * (pz[i] + pz[i + 1]) >= 0.0:
                fd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=w)

    # Completed geodesic hops
    for k in range(state["completed_steps"]):
        st = data["steps"][k]
        arc = slerp_arc(st["h_prev"], st["h_next"], n=16)
        ax, ay, _ = project_pts(arc, R, cx, cy, radius)
        rgb = hex_to_rgb(st["color"])
        for i in range(len(arc) - 1):
            fd.line([(ax[i], ay[i]), (ax[i + 1], ay[i + 1])], fill=(*rgb, 230), width=9)
        wx, wy, _ = project_one(st["h_next"], R, cx, cy, radius)
        fd.ellipse([wx - 7, wy - 7, wx + 7, wy + 7], fill=(*rgb, 255), outline=(255, 255, 255, 255), width=3)

    # Growing geodesic arc during pull-back
    if state["active_arc_frac"] > 0.0 and state["active_step_idx"] >= 0:
        st = data["steps"][state["active_step_idx"]]
        arc = slerp_arc(st["h_prev"], st["h_next"], n=16)
        m = max(2, int(round(state["active_arc_frac"] * (len(arc) - 1))) + 1)
        ax, ay, _ = project_pts(arc[:m], R, cx, cy, radius)
        rgb = hex_to_rgb(st["color"])
        for i in range(m - 1):
            fd.line([(ax[i], ay[i]), (ax[i + 1], ay[i + 1])], fill=(*rgb, 235), width=9)

    # Radial ray guide from origin through off-sphere tip & sphere intersection
    if off_vec is not None:
        h_next_unit = unit(off_vec)
        ux2, uy2, _ = project_one(h_next_unit, R, cx, cy, radius)
        far_pt = off_vec if np.linalg.norm(off_vec) >= 1.0 else h_next_unit
        fx2, fy2, _ = project_one(far_pt, R, cx, cy, radius)
        draw_dashed_line(fd, (cx, cy), (fx2, fy2), (2, 132, 199, 130), width=3, dash_len=8, gap_len=7)
        fd.ellipse([ux2 - 9, uy2 - 9, ux2 + 9, uy2 + 9], fill=(2, 132, 199, 65), outline=(2, 132, 199, 230), width=3)

    # Exterior part of main arrow if protruding outside r > 1
    if cur_vec is not None and np.linalg.norm(cur_vec) > 0.96:
        vx, vy, _ = project_one(cur_vec, R, cx, cy, radius)
        r_v = float(np.linalg.norm(cur_vec))
        if r_v > 1.01:
            sx, sy, _ = project_one(unit(cur_vec) * 0.95, R, cx, cy, radius)
            draw_arrow(fd, (sx, sy), (vx, vy), state["cur_vec_col"], width=8, head_len=24, head_w=16, dashed=state["cur_vec_dashed"], halo=True)
        else:
            fd.ellipse([vx - 11, vy - 11, vx + 11, vy + 11], fill=state["cur_vec_col"], outline=(255, 255, 255, 255), width=4)

    # Tip-to-tail write arrow Δh / ||h||
    if delta_start is not None and delta_tip is not None:
        sx, sy, _ = project_one(delta_start, R, cx, cy, radius)
        tx, ty, _ = project_one(delta_tip, R, cx, cy, radius)
        rgb = hex_to_rgb(delta_col)
        draw_arrow(fd, (sx, sy), (tx, ty), (*rgb, 255), width=8, head_len=23, head_w=15, halo=True)
        if state["show_delta_label"]:
            mx, my = 0.5 * (sx + tx), 0.5 * (sy + ty)
            draw_pill(fd, mx + 12, my - 24, "Δh / ||h||", fonts["tag"], (*rgb, 255), pad_x=7, pad_y=3)

    # RMSNorm radial pull-back arrow
    if pull_from is not None and pull_to is not None:
        px0, py0, _ = project_one(pull_from, R, cx, cy, radius)
        px1, py1, _ = project_one(pull_to, R, cx, cy, radius)
        fd.ellipse([px0 - 7, py0 - 7, px0 + 7, py0 + 7], fill=(168, 85, 247, 150), outline=(255, 255, 255, 210), width=2)
        if math.hypot(px1 - px0, py1 - py0) > 6.0:
            draw_arrow(fd, (px0, py0), (px1, py1), (2, 132, 199, 255), width=7, head_len=21, head_w=14, halo=True)
        mx, my = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
        draw_pill(fd, mx + 12, my - 18, "RMSNorm", fonts["tag"], (2, 132, 199, 255), bg=(240, 249, 255, 245), border=(125, 211, 252, 255), pad_x=7, pad_y=3)

    # Surface landmarks
    for a in data["anchors"]:
        ax, ay, _ = project_one(a["pos"], R, cx, cy, radius)
        rgb = hex_to_rgb(a["color"])
        if a["is_target"]:
            fd.ellipse([ax - 26, ay - 26, ax + 26, ay + 26], fill=(*rgb, 45))
            draw_diamond(fd, ax, ay, 16, fill=(*rgb, 255), outline=(255, 255, 255, 255), outline_w=4)
            draw_pill(fd, ax + 18, ay - 30, a["label"], fonts["anchor_big"], (*rgb, 255), pad_x=9, pad_y=4)
        elif a["is_start"]:
            draw_diamond(fd, ax, ay, 13, fill=(*rgb, 245), outline=(255, 255, 255, 255), outline_w=3)
            draw_pill(fd, ax - 96, ay + 16, a["label"], fonts["anchor"], (*rgb, 255), pad_x=8, pad_y=4)
        else:
            draw_diamond(fd, ax, ay, 9, fill=(*rgb, 165), outline=(255, 255, 255, 210), outline_w=3)
            off_x = 14 if ax >= cx else -74
            draw_pill(fd, ax + off_x, ay - 14, a["label"], fonts["tag"], (*rgb, 190), bg=(255, 255, 255, 195), pad_x=6, pad_y=3)

    # Bottom status pill on left card
    phase_badge = state["phase_badge"]
    pb_col = state["phase_badge_col"]
    bbox = fd.textbbox((0, 0), phase_badge, font=fonts["badge"])
    tw = bbox[2] - bbox[0]
    draw_pill(
        fd, cx - tw * 0.5, cy + radius + 34, phase_badge, fonts["badge"],
        (*hex_to_rgb(pb_col), 255),
        bg=(255, 255, 255, 245), border=(*hex_to_rgb(pb_col), 175), pad_x=12, pad_y=6,
    )

    canvas.alpha_composite(front_layer)


def render_right_4layer_blocks(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    SS: int,
    data: dict,
    state: dict,
    fonts: dict,
    lang: str = "zh",
):
    """Render a crisp, textbook 4-Layer Pre-RMSNorm Transformer block schematic (bottom -> top)
    synchronized 1-to-1 with the left 3D sphere's residual write & RMSNorm pull-back.
    """
    pad_x = 18 * SS
    hw_x = x0 + 74 * SS            # main vertical residual stream highway
    box_x0 = x0 + 22 * SS          # outer Layer block box left
    box_x1 = x1 - 22 * SS          # outer Layer block box right

    # Sub-block horizontal layout inside each Layer card:
    # Highway (hw_x) --tap--> [RMSNorm] --> [Attn / FFN] --write Δh--> (+) on Highway
    norm_x0, norm_x1 = x0 + 132 * SS, x0 + 216 * SS
    mod_x0, mod_x1 = x0 + 236 * SS, x0 + 362 * SS
    tag_x0, tag_x1 = x0 + 374 * SS, box_x1 - 10 * SS

    # Vertical layout (bottom -> top):
    # Bottom: Mini live norm bar (y1 - 36*SS .. y1 - 8*SS)
    # Emb bar: y_emb
    # 4 Transformer Layer Blocks (Layer 1 at bottom -> Layer 4 at top)
    # Top: Final RMSNorm -> Target 'Berlin'
    y_bar_top = y1 - 34 * SS
    y_emb = y1 - 58 * SS
    y_tgt = y0 + 18 * SS

    # 4 Layer cards evenly stacked between y_emb - 24*SS and y_tgt + 24*SS
    stack_bot = y_emb - 22 * SS
    stack_top = y_tgt + 22 * SS
    gap_y = 8 * SS
    layer_h = (stack_bot - stack_top - 3 * gap_y) / 4.0

    # Precompute center y of all 8 sublayer rows (k=0..7 from bottom L1.Attn to top L4.FFN)
    row_ys = []
    layer_boxes = []
    for li in range(4):  # 0=Layer 1 (bottom) .. 3=Layer 4 (top)
        lb_bot = stack_bot - li * (layer_h + gap_y)
        lb_top = lb_bot - layer_h
        layer_boxes.append((lb_top, lb_bot))
        # Bottom row inside layer = Attn, top row inside layer = FFN
        y_attn = lb_bot - layer_h * 0.28
        y_ffn = lb_top + layer_h * 0.28
        row_ys.append(y_attn)
        row_ys.append(y_ffn)

    active_k = state["active_step_idx"]
    phase = state["phase"]
    n_done = state["completed_steps"]
    active_layer = (active_k // 2) if active_k >= 0 else -1

    # 1) Draw the 4 Layer Block outer containers first (behind the residual highway!)
    for li, (lb_top, lb_bot) in enumerate(layer_boxes):
        is_act_l = (li == active_layer and phase in ("write", "pull", "settle"))
        is_done_l = (n_done >= (li + 1) * 2)
        bg = (240, 249, 255, 255) if is_act_l else ((248, 250, 252, 255) if is_done_l else (255, 255, 255, 255))
        bd = (59, 130, 246, 255) if is_act_l else ((148, 163, 184, 255) if is_done_l else (226, 232, 240, 255))
        draw.rounded_rectangle([box_x0, lb_top, box_x1, lb_bot], radius=10 * SS, fill=bg, outline=bd, width=3 if is_act_l else 2)
        # Vertical Layer badge on far left edge inside container
        l_col = (29, 78, 216, 255) if is_act_l else ((71, 85, 105, 255) if is_done_l else (148, 163, 184, 255))
        draw_centered_text(draw, box_x0 + 22 * SS, 0.5 * (lb_top + lb_bot), f"L{li+1}", fonts["med_b"], l_col)

    # 2) Vertical Residual Stream Highway backbone (bottom Emb -> top Target)
    draw.line([(hw_x, y_emb - 11 * SS), (hw_x, y_tgt + 12 * SS)], fill=(203, 213, 225, 255), width=6 * SS)

    # Highlighted active progress along residual stream highway
    pts_y = [y_emb - 11 * SS] + row_ys + [y_tgt + 12 * SS]
    prog = state["highway_progress"]  # 0.0 .. 9.0
    k_lo = min(int(math.floor(prog)), len(pts_y) - 2)
    frac = max(0.0, min(1.0, prog - k_lo))
    cur_y = pts_y[k_lo] + frac * (pts_y[k_lo + 1] - pts_y[k_lo])
    draw.line([(hw_x, y_emb - 11 * SS), (hw_x, cur_y)], fill=(30, 64, 175, 255), width=6 * SS)
    if n_done == len(data["steps"]):
        draw_arrow(draw, (hw_x, row_ys[-1] - 10 * SS), (hw_x, y_tgt + 13 * SS), (230, 57, 70, 255), width=6 * SS, head_len=14 * SS, head_w=11 * SS, halo=False)

    # 3) Bottom Emb block & Top Final RMSNorm -> Target block
    emb_act = (phase == "init")
    draw.rounded_rectangle(
        [box_x0, y_emb - 12 * SS, box_x1, y_emb + 12 * SS], radius=8 * SS,
        fill=(224, 242, 254, 255) if emb_act else (241, 245, 249, 255),
        outline=(2, 132, 199, 255) if emb_act else (148, 163, 184, 255), width=3 if emb_act else 2,
    )
    emb_txt = (
        "Input Embedding (':')  →  初始向量 h0（归一化至球面 u0）"
        if lang == "zh" else
        "Input Embedding (':')  →  Initial h0 (normalized onto sphere u0)"
    )
    draw_centered_text(draw, 0.5 * (box_x0 + box_x1), y_emb, emb_txt, fonts["small_b"], (15, 23, 42, 255))

    tgt_done = (n_done == len(data["steps"]))
    final_norm_pull = (active_k == len(data["steps"]) - 1 and phase == "pull")
    draw.rounded_rectangle(
        [box_x0, y_tgt - 12 * SS, box_x1, y_tgt + 12 * SS], radius=8 * SS,
        fill=(2, 132, 199, 255) if final_norm_pull else ((254, 226, 226, 255) if tgt_done else (248, 250, 252, 255)),
        outline=(2, 132, 199, 255) if final_norm_pull else ((230, 57, 70, 255) if tgt_done else (203, 213, 225, 255)),
        width=3 if (tgt_done or final_norm_pull) else 2,
    )
    if lang == "zh":
        tgt_txt = "Final RMSNorm 拉回球面 → lm_head → ' Berlin'" if final_norm_pull else ("Final RMSNorm → lm_head → ' Berlin'  ✓" if tgt_done else "Final RMSNorm → lm_head → Target: ' Berlin'")
    else:
        tgt_txt = "Final RMSNorm Pull-Back → lm_head → ' Berlin'" if final_norm_pull else ("Final RMSNorm → lm_head → ' Berlin'  ✓" if tgt_done else "Final RMSNorm → lm_head → Target: ' Berlin'")
    tgt_col = (255, 255, 255, 255) if final_norm_pull else ((220, 38, 38, 255) if tgt_done else (100, 116, 139, 255))
    draw_centered_text(draw, 0.5 * (box_x0 + box_x1), y_tgt, tgt_txt, fonts["small_b"], tgt_col)

    # 4) Draw all 8 residual sublayer branches (Pre-RMSNorm -> Attn/FFN -> ⊕ Residual Add)
    # Note: In Pre-RMSNorm architecture, step k's write Δh is pulled back onto the sphere by
    # the NEXT sublayer's Pre-RMSNorm (k+1), or by Final RMSNorm after L4.FFN (k=7)!
    for k, st in enumerate(data["steps"]):
        yk = float(row_ys[k])
        is_done = (k < n_done)
        is_cur = (k == active_k and phase in ("write", "pull", "settle"))
        is_write = (k == active_k and phase == "write")
        is_pull_row = (k == active_k and phase == "pull")
        # Which Pre-RMSNorm pill lights up in sky-blue?
        # During Init -> L1.Attn's Pre-RMSNorm (k=0); during step m's pull -> (m+1)'s Pre-RMSNorm!
        is_norm_active = (phase == "init" and k == 0) or (phase == "pull" and k == active_k + 1)
        rgb = hex_to_rgb(st["color"])
        pastel_bg = (220, 252, 231, 255) if st["kind"] == "attn" else (254, 243, 199, 255)
        pastel_cur = (209, 250, 229, 255) if st["kind"] == "attn" else (253, 230, 138, 255)
        pastel_bd = (110, 231, 183, 255) if st["kind"] == "attn" else (252, 211, 77, 255)

        # Tap-off line from residual highway (below ⊕) into Pre-RMSNorm block
        y_tap = yk + 11 * SS
        tap_col = (2, 132, 199, 255) if is_norm_active else ((*rgb, 210) if is_write else ((148, 163, 184, 255) if is_done else (203, 213, 225, 255)))
        draw.line([(hw_x, y_tap), (norm_x0 - 8 * SS, y_tap), (norm_x0 - 8 * SS, yk), (norm_x0, yk)], fill=tap_col, width=3 if (is_write or is_norm_active) else 2)

        # Pre-RMSNorm block (lights up bright sky-blue when pulling the residual stream back to sphere!)
        n_bg = (2, 132, 199, 255) if is_norm_active else ((224, 242, 254, 255) if (is_done or is_cur) else (248, 250, 252, 255))
        n_bd = (2, 132, 199, 255) if is_norm_active else ((125, 211, 252, 255) if (is_done or is_cur) else (203, 213, 225, 255))
        n_tx = (255, 255, 255, 255) if is_norm_active else ((3, 105, 161, 255) if (is_done or is_cur) else (148, 163, 184, 255))
        draw.rounded_rectangle([norm_x0, yk - 10 * SS, norm_x1, yk + 10 * SS], radius=6 * SS, fill=n_bg, outline=n_bd, width=3 if is_norm_active else 2)
        draw_centered_text(draw, 0.5 * (norm_x0 + norm_x1), yk, "RMSNorm", fonts["tiny_b"], n_tx)

        # Short connector RMSNorm -> Attn/FFN
        draw.line([(norm_x1, yk), (mod_x0, yk)], fill=tap_col, width=3 if is_write else 2)

        # Attn (green) or FFN (orange) block: vivid ONLY when actively writing; soft pastel when done!
        if is_write:
            m_bg, m_bd, m_tx, lw = (*rgb, 255), (*rgb, 255), (255, 255, 255, 255), 3
        elif is_cur:
            m_bg, m_bd, m_tx, lw = pastel_cur, (*rgb, 255), (15, 23, 42, 255), 3
        elif is_done:
            m_bg, m_bd, m_tx, lw = pastel_bg, pastel_bd, (51, 65, 85, 255), 2
        else:
            m_bg, m_bd, m_tx, lw = (248, 250, 252, 255), (226, 232, 240, 255), (148, 163, 184, 255), 2
        draw.rounded_rectangle([mod_x0, yk - 11 * SS, mod_x1, yk + 11 * SS], radius=6 * SS, fill=m_bg, outline=m_bd, width=lw)
        mod_lbl = "Multi-Head Attn" if st["kind"] == "attn" else "SwiGLU FFN"
        draw_centered_text(draw, 0.5 * (mod_x0 + mod_x1), yk, mod_lbl, fonts["tiny_b"], m_tx)

        # Return write-back path from Attn/FFN back into ⊕ node on the residual highway
        y_ret = yk - 12 * SS
        ret_col = (*rgb, 255) if is_write else (pastel_bd if (is_done or is_cur) else (203, 213, 225, 255))
        ret_w = 4 if is_write else 2
        x_turn = mod_x1 + 6 * SS
        draw.line([(mod_x1, yk), (x_turn, yk), (x_turn, y_ret), (hw_x + 12 * SS, y_ret)], fill=ret_col, width=ret_w)
        draw_arrow(draw, (hw_x + 22 * SS, y_ret), (hw_x + 9 * SS, y_ret), ret_col, width=ret_w, head_len=9 * SS, head_w=7 * SS, halo=False)

        # ⊕ Addition node on highway at y_ret
        plus_r = 8 * SS
        p_bg = (*rgb, 255) if is_write else (255, 255, 255, 255)
        p_bd = (*rgb, 255) if is_cur else (pastel_bd if is_done else (203, 213, 225, 255))
        p_tx = (255, 255, 255, 255) if is_write else (51, 65, 85, 255)
        draw.ellipse([hw_x - plus_r, y_ret - plus_r, hw_x + plus_r, y_ret + plus_r], fill=p_bg, outline=p_bd, width=3 if is_write else 2)
        draw_centered_text(draw, hw_x, y_ret - 1, "+", fonts["small_b"], p_tx)

        # Right-side status badge inside the layer card (minimal, clean!)
        if is_write:
            st_txt = ("↗ 偏离球外" if st["r_off"] > 1.0 else "↙ 缩入球内") if lang == "zh" else ("↗ Outward" if st["r_off"] > 1.0 else "↙ Inward")
            st_col = (*rgb, 255)
        elif is_pull_row:
            st_txt = "◎ 拉回球面" if lang == "zh" else "◎ Pull-back"
            st_col = (2, 132, 199, 255)
        elif is_done:
            st_txt = "✓"
            st_col = (100, 116, 139, 255)
        else:
            st_txt = ""
            st_col = (180, 190, 204, 255)
        if st_txt:
            draw_centered_text(draw, 0.5 * (tag_x0 + tag_x1), yk, st_txt, fonts["tiny_b"], st_col)

    # 5) Compact bottom bar inside Right Card
    cur_r = state["cur_r"]
    ang_t = state["ang_to_target"]
    if abs(cur_r - 1.0) < 0.025:
        r_col = (2, 132, 199, 255)
        r_tag = "球面 r=1.00" if lang == "zh" else "On sphere r=1.00"
    elif cur_r > 1.0:
        r_col = (168, 85, 247, 255)
        r_tag = f"偏离球外 r={cur_r:.2f}" if lang == "zh" else f"Outside r={cur_r:.2f}"
    else:
        r_col = (217, 119, 6, 255)
        r_tag = f"缩入球内 r={cur_r:.2f}" if lang == "zh" else f"Inside r={cur_r:.2f}"
    draw.rounded_rectangle([box_x0, y_bar_top, box_x1, y1 - 8 * SS], radius=8 * SS, fill=(248, 250, 252, 255), outline=(226, 232, 240, 255), width=2)
    bar_txt = (
        f"{r_tag}   |   {state['op_eq']}   |   距 Target θ = {ang_t:4.1f}°"
        if lang == "zh" else
        f"{r_tag}   |   {state['op_eq']}   |   θ to Target = {ang_t:4.1f}°"
    )
    draw_centered_text(draw, 0.5 * (box_x0 + box_x1), 0.5 * (y_bar_top + y1 - 8 * SS), bar_txt, fonts["small_b"], r_col)


def build_timeline(data: dict, lang: str = "zh") -> list[dict]:
    """Init (8f) + 8 sublayer cycles [Write 6f + Pull 5f + Settle 1f = 12f] + Finale Hold (16f) = 120 frames."""
    frames = []
    h0 = data["h_hat"][0]
    r0_raw = data["raw_h0_r"]

    # 1) Init: raw Emb -> RMSNorm onto sphere (8 frames)
    for i in range(8):
        t = ease_in_out(i / 7.0)
        r_now = r0_raw + (1.0 - r0_raw) * t
        frames.append({
            "phase": "init",
            "completed_steps": 0,
            "active_step_idx": -1,
            "active_arc_frac": 0.0,
            "highway_progress": 0.0,
            "cur_vec": h0 * r_now,
            "cur_vec_col": (30, 41, 59, 255),
            "cur_vec_dashed": False,
            "prev_vec": None,
            "off_vec": h0 * r0_raw if i < 7 else None,
            "delta_start": None,
            "delta_tip": None,
            "delta_col": "#334155",
            "show_delta_label": False,
            "pull_from": h0 * r0_raw if 1 <= i < 7 else None,
            "pull_to": h0 * r_now if 1 <= i < 7 else None,
            "cur_r": r_now,
            "ang_to_target": data["ang_emb"],
            "phase_badge": "Init · Emb 经 RMSNorm 映射至单位球面" if lang == "zh" else "Init · Emb normalized onto unit sphere",
            "phase_badge_col": "#0284c7",
            "op_eq": "u0 = h0 / ||h0||",
        })

    # 2) 8 sublayer cycles across 4 Transformer layers
    for k, st in enumerate(data["steps"]):
        ang_next = st["ang_to_target"]
        if lang == "zh":
            out_or_in = "偏离球外" if st["r_off"] > 1.0 else "缩入球内"
            pull_dir = "拉回球面"
        else:
            out_or_in = "off-sphere (out)" if st["r_off"] > 1.0 else "off-sphere (in)"
            pull_dir = "pulled back to sphere"

        for i in range(6):
            t = ease_out((i + 1) / 6.0)
            tip = st["h_prev"] + t * st["delta_scaled"]
            r_now = float(np.linalg.norm(tip))
            ang_now = math.degrees(math.acos(float(np.clip(np.dot(unit(tip), data["h_hat"][-1]), -1.0, 1.0))))
            frames.append({
                "phase": "write",
                "completed_steps": k,
                "active_step_idx": k,
                "active_arc_frac": 0.0,
                "highway_progress": k + 0.45 + 0.45 * t,
                "cur_vec": tip,
                "cur_vec_col": (168, 85, 247, 255),
                "cur_vec_dashed": True,
                "prev_vec": st["h_prev"],
                "off_vec": tip if i >= 2 else None,
                "delta_start": st["h_prev"],
                "delta_tip": tip,
                "delta_col": st["color"],
                "show_delta_label": (i >= 2),
                "pull_from": None,
                "pull_to": None,
                "cur_r": r_now,
                "ang_to_target": ang_now,
                "phase_badge": f"{st['name']} 写入 Δh/||h|| → {out_or_in}" if lang == "zh" else f"{st['name']} write Δh/||h|| → {out_or_in}",
                "phase_badge_col": st["color"],
                "op_eq": "h_new = u + Δh / ||h||",
            })

        for i in range(5):
            t = ease_in_out((i + 1) / 5.0)
            r_now = st["r_off"] + (1.0 - st["r_off"]) * t
            cur_v = st["h_next"] * r_now
            frames.append({
                "phase": "pull",
                "completed_steps": k,
                "active_step_idx": k,
                "active_arc_frac": t,
                "highway_progress": k + 0.90 + 0.10 * t,
                "cur_vec": cur_v,
                "cur_vec_col": (30, 64, 175, 255) if t > 0.7 else (124, 58, 237, 255),
                "cur_vec_dashed": False,
                "prev_vec": st["h_prev"] if t < 0.65 else None,
                "off_vec": st["h_tilde"],
                "delta_start": st["h_prev"] if t < 0.5 else None,
                "delta_tip": st["h_tilde"] if t < 0.5 else None,
                "delta_col": st["color"],
                "show_delta_label": False,
                "pull_from": st["h_tilde"],
                "pull_to": cur_v,
                "cur_r": r_now,
                "ang_to_target": ang_next,
                "phase_badge": f"{st['name']} · RMSNorm 径向{pull_dir}" if lang == "zh" else f"{st['name']} · RMSNorm {pull_dir}",
                "phase_badge_col": "#0284c7",
                "op_eq": "u' = h_new / ||h_new||",
            })

        frames.append({
            "phase": "settle",
            "completed_steps": k + 1,
            "active_step_idx": k,
            "active_arc_frac": 0.0,
            "highway_progress": k + 1.0,
            "cur_vec": st["h_next"],
            "cur_vec_col": (220, 38, 38, 255) if k == len(data["steps"]) - 1 else (30, 64, 175, 255),
            "cur_vec_dashed": False,
            "prev_vec": None,
            "off_vec": None,
            "delta_start": None,
            "delta_tip": None,
            "delta_col": st["color"],
            "show_delta_label": False,
            "pull_from": None,
            "pull_to": None,
            "cur_r": 1.0,
            "ang_to_target": ang_next,
            "phase_badge": f"{st['name']} 落回球面 · θ = {ang_next:.1f}°" if lang == "zh" else f"{st['name']} on sphere · θ = {ang_next:.1f}°",
            "phase_badge_col": "#e63946" if k == len(data["steps"]) - 1 else "#1e40af",
            "op_eq": f"||u{k+1}|| = 1.00",
        })

    for _ in range(16):
        frames.append({
            "phase": "done",
            "completed_steps": len(data["steps"]),
            "active_step_idx": len(data["steps"]) - 1,
            "active_arc_frac": 0.0,
            "highway_progress": len(data["steps"]) + 1.0,
            "cur_vec": data["h_hat"][-1],
            "cur_vec_col": (230, 57, 70, 255),
            "cur_vec_dashed": False,
            "prev_vec": None,
            "off_vec": None,
            "delta_start": None,
            "delta_tip": None,
            "delta_col": "#e63946",
            "show_delta_label": False,
            "pull_from": None,
            "pull_to": None,
            "cur_r": 1.0,
            "ang_to_target": 0.0,
            "phase_badge": "逐层「写入偏离 → RMSNorm 拉回」，最终抵达 Target!" if lang == "zh" else "Layer-by-layer write & RMSNorm pull-back reaches Target!",
            "phase_badge_col": "#e63946",
            "op_eq": "u_final ≈ u_Berlin",
        })

    return frames


def render_lang(data: dict, lang: str):
    timeline = build_timeline(data, lang=lang)
    total_frames = len(timeline)
    print(f"[{lang}] Built 4-layer synchronized mechanism timeline: {total_frames} frames")

    SS = 2
    W, H = 980 * SS, 580 * SS
    RADIUS = 148 * SS
    CX_L = 246 * SS
    CY_L = 302 * SS

    fonts = {
        "title": load_font(FONT_BOLD, 20 * SS),
        "sub": load_font(FONT_REG, 12 * SS),
        "panel_t": load_font(FONT_BOLD, 14 * SS),
        "panel_s": load_font(FONT_REG, 11 * SS),
        "anchor": load_font(FONT_BOLD, 11 * SS),
        "anchor_big": load_font(FONT_BOLD, 13 * SS),
        "tag": load_font(FONT_BOLD, 10 * SS),
        "badge": load_font(FONT_BOLD, 12 * SS),
        "med_b": load_font(FONT_BOLD, 13 * SS),
        "small_b": load_font(FONT_BOLD, 11 * SS),
        "tiny_b": load_font(FONT_BOLD, 9 * SS),
        "tiny": load_font(FONT_REG, 9 * SS),
    }

    fdir = OUT_DIR / f"frames_mech_{lang}"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("frame_*.png"):
        old.unlink()

    if lang == "zh":
        title_txt = "Traveling Words：残差写入偏离球面 → RMSNorm 拉回球面"
        sub_txt = "左：新写入 Δh/||h|| 使残差向量偏离球面，再经 RMSNorm 径向拉回  ｜  右：4 层 Pre-RMSNorm 残差流同步更新"
        lt, ls = "单位球面几何演进", "绿 = Attn 写入 · 橙 = FFN 写入 · 紫虚线 = 偏离球面 · 蓝 = RMSNorm"
        rt, rs = "4 层 Pre-RMSNorm 残差流", "Attn / FFN 逐层写入残差流，与左图球面步进一一对应"
    else:
        title_txt = "Traveling Words: Residual Write Off-Sphere → RMSNorm Pull-Back"
        sub_txt = "Left: Scaled write Δh/||h|| pushes off the sphere, then RMSNorm pulls back  |  Right: 4-Layer Pre-RMSNorm Stream"
        lt, ls = "Unit-Sphere Geometry", "Green = Attn · Orange = FFN · Dashed purple = off-sphere · Blue = RMSNorm"
        rt, rs = "4-Layer Pre-RMSNorm Residual Stream", "Layer-by-layer Attn / FFN updates synced 1-to-1 with the sphere"

    for fi, st in enumerate(timeline):
        az = 10.0 + 9.0 * math.sin(2.0 * math.pi * fi / total_frames)
        el = 17.0 + 3.0 * math.cos(2.0 * math.pi * fi / total_frames)
        R = cam_matrix(az, el)

        img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)

        tb = draw.textbbox((0, 0), title_txt, font=fonts["title"])
        draw.text(((W - (tb[2] - tb[0])) // 2, 12 * SS), title_txt, font=fonts["title"], fill=(15, 23, 42, 255))
        sb = draw.textbbox((0, 0), sub_txt, font=fonts["sub"])
        draw.text(((W - (sb[2] - sb[0])) // 2, 42 * SS), sub_txt, font=fonts["sub"], fill=(71, 85, 105, 255))
        draw.line([(24 * SS, 64 * SS), (W - 24 * SS, 64 * SS)], fill=(226, 232, 240, 255), width=2)

        card_top, card_bot = 72 * SS, 562 * SS
        lx0, lx1 = 18 * SS, 474 * SS
        rx0, rx1 = 486 * SS, 962 * SS
        for x0, x1 in [(lx0, lx1), (rx0, rx1)]:
            draw.rounded_rectangle(
                [x0, card_top, x1, card_bot], radius=14 * SS,
                fill=(252, 253, 255, 255), outline=(226, 232, 240, 255), width=2,
            )

        b1 = draw.textbbox((0, 0), lt, font=fonts["panel_t"])
        b2 = draw.textbbox((0, 0), ls, font=fonts["panel_s"])
        draw.text((CX_L - (b1[2] - b1[0]) // 2, 81 * SS), lt, font=fonts["panel_t"], fill=(30, 41, 59, 255))
        draw.text((CX_L - (b2[2] - b2[0]) // 2, 101 * SS), ls, font=fonts["panel_s"], fill=(100, 116, 139, 255))

        rcx = (rx0 + rx1) // 2
        r1 = draw.textbbox((0, 0), rt, font=fonts["panel_t"])
        r2 = draw.textbbox((0, 0), rs, font=fonts["panel_s"])
        draw.text((rcx - (r1[2] - r1[0]) // 2, 81 * SS), rt, font=fonts["panel_t"], fill=(30, 41, 59, 255))
        draw.text((rcx - (r2[2] - r2[0]) // 2, 101 * SS), rs, font=fonts["panel_s"], fill=(100, 116, 139, 255))

        render_left_sphere(img, CX_L, CY_L + 10 * SS, RADIUS, R, data, st, fonts)

        draw = ImageDraw.Draw(img)
        render_right_4layer_blocks(draw, rx0, card_top + 48 * SS, rx1, card_bot, SS, data, st, fonts, lang=lang)

        out_img = img.convert("RGB").resize((W // SS, H // SS), Image.Resampling.LANCZOS)
        out_img.save(fdir / f"frame_{fi:03d}.png")

    gif_path = OUT_DIR / f"traveling_words_mechanism_{lang}.gif"
    mp4_path = OUT_DIR / f"traveling_words_mechanism_{lang}.mp4"
    palette_path = OUT_DIR / f"palette_mech_{lang}.png"

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "10", "-i", str(fdir / "frame_%03d.png"),
        "-vf", "palettegen=max_colors=192:stats_mode=diff", str(palette_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "10", "-i", str(fdir / "frame_%03d.png"),
        "-i", str(palette_path),
        "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "10", "-i", str(fdir / "frame_%03d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(mp4_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"WROTE GIF: {gif_path} ({gif_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"WROTE MP4: {mp4_path} ({mp4_path.stat().st_size / 1024 / 1024:.2f} MB)")


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="./outputs", help="Output directory for GIF/MP4 files")
    ap.add_argument("--lang", type=str, default="en", choices=["en", "zh", "both"], help="Language version to render")
    return ap.parse_args()


def main():
    data = build_4layer_trajectory()
    global OUT_DIR
    args = _parse_args()
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    langs = ("zh", "en") if args.lang == "both" else (args.lang,)
    for lang in langs:
        render_lang(data, lang)


if __name__ == "__main__":
    main()
