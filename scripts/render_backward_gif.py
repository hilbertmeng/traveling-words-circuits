"""Render a clean, Distill-grade synchronized GIF illustrating Backward Attribution
(O -> V -> Q -> K -> Full Composition) & Cross-Trajectory Information Flow
grounded in our real SmolLM2-360M ("Germany:" -> " Berlin") findings.

Left: Translucent frosted-glass 3D sphere with 4 clean token trajectories
      ('\n', ' Madrid', 'Germany', ':') and color-coded cross-trajectory arcs.
Right: Synchronized 2D Token x Layer Circuit Grid showing the exact backward trace
      from Output ' Berlin' through O (Red) -> V (Orange) -> Q (Purple) -> K (Teal)
      and finally the full Q/K/V/O composition convergence.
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
FRAME_DIR = OUT_DIR / "frames_backward"
FRAME_DIR.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

# 4 Distinct Attribution Colors (consistent across Left 3D Sphere & Right 2D Circuit Grid!)
COL_O = "#e63946"  # O attribution (Output write): Crimson Red
COL_V = "#f59e0b"  # V attribution (Value content): Amber Orange
COL_Q = "#8b5cf6"  # Q attribution (Query "who to seek"): Vivid Purple
COL_K = "#0d9488"  # K attribution (Key "why matched"): Deep Teal
COL_NEUTRAL = "#94a3b8"
COL_DARK = "#1e293b"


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


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def sph(lon_deg: float, lat_deg: float) -> np.ndarray:
    lo, la = math.radians(lon_deg), math.radians(lat_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)


def cam_matrix(azim_deg: float, elev_deg: float) -> np.ndarray:
    az, el = math.radians(azim_deg), math.radians(elev_deg)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    return np.stack([
        np.array([-sa, ca, 0.0]),
        np.array([-ca * se, -sa * se, ce]),
        np.array([ca * ce, sa * ce, se]),
    ], axis=0)


def project_pts(pts: np.ndarray, R: np.ndarray, cx: float, cy: float, radius: float):
    cam = pts @ R.T
    return cx + cam[:, 0] * radius, cy - cam[:, 1] * radius, cam[:, 2]


def project_one(pt: np.ndarray, R: np.ndarray, cx: float, cy: float, radius: float):
    c = R @ pt
    return float(cx + c[0] * radius), float(cy - c[1] * radius), float(c[2])


def build_sphere_layers(radius_px: int, R: np.ndarray):
    size = 2 * radius_px + 4
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    u = (xx - cx) / radius_px
    v = -(yy - cy) / radius_px
    r2 = u * u + v * v
    r = np.sqrt(np.maximum(r2, 0.0))
    aa = np.clip((1.0 - r) * radius_px + 0.5, 0.0, 1.0)
    nz = np.sqrt(np.maximum(1.0 - np.minimum(r2, 1.0), 0.0))

    z_wf = R[0, 2] * u + R[1, 2] * v + R[2, 2] * nz
    z_wb = R[0, 2] * u + R[1, 2] * v - R[2, 2] * nz

    def tint(zw):
        t = np.clip((zw + 1.0) * 0.5, 0.0, 1.0)
        stops = np.array([0.0, 0.45, 0.82, 1.0], dtype=np.float32)
        cols = np.array([[71, 85, 105], [147, 197, 253], [219, 234, 254], [248, 250, 252]], dtype=np.float32)
        out = np.zeros((*zw.shape, 3), dtype=np.float32)
        for ch in range(3):
            out[..., ch] = np.interp(t, stops, cols[:, ch])
        return out

    L = np.array([-0.42, 0.54, 0.73], dtype=np.float32)
    L /= np.linalg.norm(L)
    H = L + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H /= np.linalg.norm(H)

    back_rgb = tint(z_wb) * 0.92 + 18.0
    back_a = (0.10 + 0.05 * (1.0 - nz)) * aa
    back_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    back_rgba[..., :3] = np.clip(back_rgb, 0, 255).astype(np.uint8)
    back_rgba[..., 3] = np.clip(back_a * 255, 0, 255).astype(np.uint8)

    ndotl = np.clip(u * L[0] + v * L[1] + nz * L[2], 0.0, 1.0)
    ndoth = np.clip(u * H[0] + v * H[1] + nz * H[2], 0.0, 1.0)
    diffuse = 0.50 + 0.55 * ndotl
    spec = np.power(ndoth, 34.0) * 0.80
    fresnel = np.power(1.0 - nz, 2.3)

    base_rgb = tint(z_wf) * diffuse[..., None]
    rim_col = np.array([100.0, 149.0, 215.0], dtype=np.float32)
    front_rgb = base_rgb * (1.0 - 0.35 * fresnel[..., None]) + rim_col * (0.45 * fresnel[..., None]) + 255.0 * spec[..., None]
    front_a = np.clip(0.14 + 0.27 * fresnel + 0.28 * spec, 0.0, 0.68) * aa

    front_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    front_rgba[..., :3] = np.clip(front_rgb, 0, 255).astype(np.uint8)
    front_rgba[..., 3] = np.clip(front_a * 255, 0, 255).astype(np.uint8)
    return back_rgba, front_rgba


def make_grid_curves():
    curves = []
    u = np.linspace(0, 2 * np.pi, 100)
    for lat_deg in (-45, 0, 45):
        lat = math.radians(lat_deg)
        curves.append((np.stack([np.cos(lat) * np.cos(u), np.cos(lat) * np.sin(u), np.full_like(u, math.sin(lat))], axis=-1), lat_deg == 0))
    v = np.linspace(-np.pi / 2, np.pi / 2, 80)
    for lon_deg in (0, 90, 180, 270):
        lon = math.radians(lon_deg)
        curves.append((np.stack([np.cos(v) * math.cos(lon), np.cos(v) * math.sin(lon), np.sin(v)], axis=-1), False))
    return curves


GRID_CURVES = make_grid_curves()


def sample_sphere_curve(lon0, lat0, lon1, lat1, ctrl_lon, ctrl_lat, n=40) -> np.ndarray:
    """Smooth quadratic Bezier curve normalized onto unit sphere S^2 (t=0 bottom L0 -> t=1 top L32)."""
    p0 = sph(lon0, lat0)
    pc = sph(ctrl_lon, ctrl_lat)
    p1 = sph(lon1, lat1)
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        v = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * pc + t ** 2 * p1
        pts.append(unit(v))
    return np.asarray(pts)


def lifted_arc(p0: np.ndarray, p1: np.ndarray, lift: float = 0.22, n: int = 28) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        v = unit((1.0 - t) * p0 + t * p1)
        pts.append(v * (1.0 + lift * math.sin(math.pi * t)))
    return np.asarray(pts)


def draw_arrowhead(draw: ImageDraw.ImageDraw, p_prev, p_tip, color, head_len=20.0, head_w=14.0):
    dx, dy = p_tip[0] - p_prev[0], p_tip[1] - p_prev[1]
    d = math.hypot(dx, dy)
    if d < 1e-3:
        return
    ux, uy = dx / d, dy / d
    px, py = -uy, ux
    bx, by = p_tip[0] - ux * head_len, p_tip[1] - uy * head_len
    tri = [p_tip, (bx + px * head_w * 0.55, by + py * head_w * 0.55), (bx - px * head_w * 0.55, by - py * head_w * 0.55)]
    draw.polygon(tri, fill=color)


def draw_arrow_2d(draw, p0, p1, color, width=6, head_len=16.0, head_w=12.0, dashed=False):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy)
    if d < 4:
        return
    ux, uy = dx / d, dy / d
    hl = min(head_len, d * 0.42)
    sx, sy = x1 - ux * hl * 0.72, y1 - uy * hl * 0.72
    if dashed:
        pos = 0.0
        dist_s = math.hypot(sx - x0, sy - y0)
        while pos < dist_s:
            end = min(pos + 11.0, dist_s)
            draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=color, width=width)
            pos += 19.0
    else:
        draw.line([(x0, y0), (sx, sy)], fill=color, width=width)
    draw_arrowhead(draw, (sx, sy), (x1, y1), color, head_len=hl, head_w=head_w * (hl / head_len))


def draw_curved_2d_arrow(draw, p0, p1, bend_y: float, color, width=6, frac=1.0, reverse_arrow=False, head_len=16.0):
    """Draw a smooth quadratic Bezier arrow between p0 and p1 in 2D, optionally animated by frac in (0,1]."""
    if frac <= 0.01:
        return
    x0, y0 = p0
    x1, y1 = p1
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1) + bend_y
    n = 28
    m = max(2, int(round(frac * n)) + 1)
    ts = np.linspace(0.0, frac, m)
    pts = [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1,
            (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1) for t in ts]
    draw.line(pts, fill=color, width=width)
    if len(pts) >= 2:
        if reverse_arrow:
            draw_arrowhead(draw, pts[1], pts[0], color, head_len=head_len, head_w=head_len * 0.75)
        else:
            draw_arrowhead(draw, pts[-2], pts[-1], color, head_len=head_len, head_w=head_len * 0.75)


def draw_diamond(draw, x, y, r, fill, outline, w=3):
    poly = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
    draw.polygon(poly, fill=fill)
    draw.line(poly + [poly[0]], fill=outline, width=w)


def draw_pill(draw, x, y, text, font, text_color, bg=(255, 255, 255, 240), border=(226, 232, 240, 240), px=8, py=4):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle([x - px, y - py, x + tw + px, y + th + py], radius=8, fill=bg, outline=border, width=2)
    draw.text((x - bb[0], y - bb[1]), text, font=font, fill=text_color)


def draw_centered_text(draw, cx, cy, text, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - tw * 0.5 - bb[0], cy - th * 0.5 - bb[1]), text, font=font, fill=fill)


def build_sphere_geometry(lang: str = "zh"):
    """4 clean, well-separated smooth 3D token trajectories on the front hemisphere of S^2."""
    tracks = {
        "madrid": {
            "label": "Madrid", "base_col": "#7c3aed",
            "pts": sample_sphere_curve(-56, -36, -48, 32, -60, 0, n=33),
        },
        "nl": {
            "label": "'\\n'", "base_col": "#64748b",
            "pts": sample_sphere_curve(-26, -42, -20, 34, -30, -2, n=33),
        },
        "germany": {
            "label": "Germany", "base_col": "#2563eb",
            "pts": sample_sphere_curve(8, -42, 6, 36, 12, -2, n=33),
        },
        "colon": {
            "label": "':' (末尾)" if lang == "zh" else "':' (last)", "base_col": "#1e293b",
            "pts": sample_sphere_curve(42, -38, 42, 46, 52, 4, n=33),
        },
    }
    return tracks


def build_timeline(lang: str = "zh"):
    """5 crystal-clear stages playing BACKWARDS from Output 'Berlin' -> O -> V -> Q -> K -> Full Composition."""
    frames = []

    if lang == "zh":
        s1_h, s1_s, s1_b = "① O 归因（红）· 谁最先写入 ' Berlin'？", "L26H10 (Attn) 决定性一击 → L26–28 FFN 接力放大（P = 85.6%）", "① O 归因：L26H10 点火 + L26–28 FFN 放大"
        s2_h, s2_s, s2_b = "② V 归因（橙）· 从谁搬来了什么 Value？", "L26H10 把 90% 注意力给到 Germany → 其 L21–23 / L00 FFN 早已写入德国知识", "② V 归因：跨轨迹回溯 Germany 的 FFN 知识"
        s3_h, s3_s, s3_b = "③ Q 归因（紫）· 为什么 ':' 偏偏去找 Germany？", "先读 Madrid 写入「找国家→首都」任务 Query → L24–25 锁定当前 Germany", "③ Q 归因：Madrid 注入任务 Query → L24–25 锁定"
        s4_h, s4_s, s4_b = "④ K 归因（青）· 为什么 Germany 刚好被命中？", "L00 FFN 国家词性 + 读 '\\n' 打行首标记 + RoPE 紧邻位置，共同亮出 Key", "④ K 归因：'\\n' 行首标记 + 国家词性 → 命中 QK"
        s5_h, s5_s, s5_b = "⑤ 四归因复合闭环：Q × K 匹配 → V 搬运 → O 放大输出", "倒推找清分工（O 写入 / V 内容 / Q 发问 / K 匹配），顺推即完整 Circuit", "⑤ 复合闭环：Q×K 命中 L26H10 → V 搬运 → O 输出 Berlin"
    else:
        s1_h, s1_s, s1_b = "① O-Attribution (Red): Who Writes ' Berlin' First?", "L26H10 (Attn) fires the decisive write → L26–28 FFN amplifies (P = 85.6%)", "① O: L26H10 writes + L26–28 FFN amplifies"
        s2_h, s2_s, s2_b = "② V-Attribution (Orange): What Content Is Moved?", "L26H10 puts 90% attn on 'Germany' → value pre-written by L21–23 & L00 FFN", "② V: Cross-token pull of Germany's FFN value"
        s3_h, s3_s, s3_b = "③ Q-Attribution (Purple): Why Does ':' Seek Germany?", "L18–22 reads 'Madrid' for the capital-task Query → L24–25 locks onto Germany", "③ Q: 'Madrid' task Query → L24–25 targets Germany"
        s4_h, s4_s, s4_b = "④ K-Attribution (Teal): Why Does Germany Match?", "L00 FFN country feature + reading '\\n' (line-start) + RoPE proximity form the Key", "④ K: '\\n' line-start + country feature → QK match"
        s5_h, s5_s, s5_b = "⑤ Full Circuit Composition: Q × K Match → V Copy → O Output", "Backward attribution separates roles; forward composition completes the circuit", "⑤ Full Loop: Q×K at L26H10 → V copy → O outputs Berlin"

    for i in range(22):
        p = ease_in_out(i / 14.0)
        frames.append({"stage": 1, "stage_col": COL_O, "o_frac": p, "v_frac": 0.0, "q_frac": 0.0, "k_frac": 0.0, "fwd_pulse": -1.0, "headline": s1_h, "sub_note": s1_s, "badge_l": s1_b})
    for i in range(25):
        p = ease_in_out(i / 17.0)
        frames.append({"stage": 2, "stage_col": COL_V, "o_frac": 1.0, "v_frac": p, "q_frac": 0.0, "k_frac": 0.0, "fwd_pulse": -1.0, "headline": s2_h, "sub_note": s2_s, "badge_l": s2_b})
    for i in range(27):
        p = ease_in_out(i / 19.0)
        frames.append({"stage": 3, "stage_col": COL_Q, "o_frac": 1.0, "v_frac": 1.0, "q_frac": p, "k_frac": 0.0, "fwd_pulse": -1.0, "headline": s3_h, "sub_note": s3_s, "badge_l": s3_b})
    for i in range(24):
        p = ease_in_out(i / 16.0)
        frames.append({"stage": 4, "stage_col": COL_K, "o_frac": 1.0, "v_frac": 1.0, "q_frac": 1.0, "k_frac": p, "fwd_pulse": -1.0, "headline": s4_h, "sub_note": s4_s, "badge_l": s4_b})
    for i in range(28):
        fp = (i / 22.0) if i < 23 else 1.0
        frames.append({"stage": 5, "stage_col": "#1e40af", "o_frac": 1.0, "v_frac": 1.0, "q_frac": 1.0, "k_frac": 1.0, "fwd_pulse": fp, "headline": s5_h, "sub_note": s5_s, "badge_l": s5_b})

    return frames


def draw_sphere_partial_track(draw, pts_all, idx_a, idx_b, frac, R, cx, cy, radius, color, width=9, reverse=False):
    """Draw an animated highlight segment along a 3D trajectory between layer idx_a and idx_b."""
    if frac <= 0.01:
        return
    seg = pts_all[min(idx_a, idx_b):max(idx_a, idx_b) + 1]
    if reverse:
        seg = seg[::-1]
    m = max(2, int(round(frac * (len(seg) - 1))) + 1)
    sub = seg[:m]
    px, py, _ = project_pts(sub, R, cx, cy, radius)
    pts2d = list(zip(px, py))
    draw.line(pts2d, fill=(255, 255, 255, 195), width=width + 5)
    draw.line(pts2d, fill=color, width=width)
    if len(pts2d) >= 2:
        draw_arrowhead(draw, pts2d[-2], pts2d[-1], color, head_len=19, head_w=14)


def draw_sphere_cross_arc(draw, p_start, p_end, frac, R, cx, cy, radius, color, lift=0.22, width=8, halo=True):
    """Draw an animated lifted 3D cross-trajectory arc from p_start -> p_end."""
    if frac <= 0.01:
        return
    arc = lifted_arc(p_start, p_end, lift=lift, n=28)
    m = max(2, int(round(frac * (len(arc) - 1))) + 1)
    sub = arc[:m]
    px, py, _ = project_pts(sub, R, cx, cy, radius)
    pts2d = list(zip(px, py))
    if halo:
        draw.line(pts2d, fill=(255, 255, 255, 190), width=width + 5)
    draw.line(pts2d, fill=color, width=width)
    if len(pts2d) >= 2:
        draw_arrowhead(draw, pts2d[-2], pts2d[-1], color, head_len=21, head_w=15)


def render_left_sphere(img: Image.Image, cx, cy, radius, R, tracks, st, fonts):
    # Soft drop shadow
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sh_y = cy + radius * 1.07
    for k, a in [(1.0, 8), (0.76, 12), (0.52, 16)]:
        sd.ellipse([cx - radius * 0.68 * k, sh_y - radius * 0.10 * k, cx + radius * 0.68 * k, sh_y + radius * 0.10 * k], fill=(15, 23, 42, a))
    img.alpha_composite(sh)

    back_rgba, front_rgba = build_sphere_layers(radius, R)
    half = back_rgba.shape[0] // 2
    ox, oy = int(cx - half), int(cy - half)
    img.alpha_composite(Image.fromarray(back_rgba, "RGBA"), dest=(ox, oy))

    # Back grid
    bl = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(bl)
    for pts, is_eq in GRID_CURVES:
        px, py, pz = project_pts(pts, R, cx, cy, radius)
        col = (71, 85, 105, 40) if is_eq else (100, 116, 139, 22)
        for i in range(len(pts) - 1):
            if 0.5 * (pz[i] + pz[i + 1]) < 0.0:
                bd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=3 if is_eq else 2)
    img.alpha_composite(bl)

    # Front glass shell
    img.alpha_composite(Image.fromarray(front_rgba, "RGBA"), dest=(ox, oy))

    # Front grid + 4 clean token trajectories + animated backward attribution traces!
    fl = Image.new("RGBA", img.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(fl)

    for pts, is_eq in GRID_CURVES:
        px, py, pz = project_pts(pts, R, cx, cy, radius)
        col = (30, 41, 59, 88) if is_eq else (71, 85, 105, 46)
        for i in range(len(pts) - 1):
            if 0.5 * (pz[i] + pz[i + 1]) >= 0.0:
                fd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=3 if is_eq else 2)

    # Base semi-transparent trajectories for the 4 tokens (always visible so context is clear!)
    for key, tr in tracks.items():
        px, py, _ = project_pts(tr["pts"], R, cx, cy, radius)
        rgb = hex_to_rgb(tr["base_col"])
        lw = 6 if key == "colon" else 4
        al = 135 if key == "colon" else 88
        fd.line(list(zip(px, py)), fill=(*rgb, al), width=lw)
        # Start dot at bottom (L0) + clean label pill at bottom
        fd.ellipse([px[0] - 6, py[0] - 6, px[0] + 6, py[0] + 6], fill=(*rgb, 210), outline=(255, 255, 255, 230), width=2)
        bb = fd.textbbox((0, 0), tr["label"], font=fonts["tag"])
        tw = bb[2] - bb[0]
        y_off = 14 if key in ("madrid", "germany") else 10
        draw_pill(fd, px[0] - tw * 0.5, py[0] + y_off, tr["label"], fonts["tag"], (*rgb, 240), px=6, py=2)

    # Target Berlin diamond at top of ':' trajectory (L32)
    bx, by, _ = project_one(tracks["colon"]["pts"][32], R, cx, cy, radius)
    fd.ellipse([bx - 24, by - 24, bx + 24, by + 24], fill=(*hex_to_rgb(COL_O), 48))
    draw_diamond(fd, bx, by, 14, fill=(*hex_to_rgb(COL_O), 255), outline=(255, 255, 255, 255), w=4)
    draw_pill(fd, bx - 30, by - 46, "Output: Berlin", fonts["anc_b"], (*hex_to_rgb(COL_O), 255), px=8, py=3)

    # L26H10 Hub node on ':' trajectory (idx 26)
    hx, hy, _ = project_one(tracks["colon"]["pts"][26], R, cx, cy, radius)

    is_s5 = (st["stage"] == 5)
    # --- Stage 1: O 归因 (Red) — backward from Berlin(32) -> L26H10(26) on ':' ---
    if st["o_frac"] > 0:
        al_o = 255 if st["stage"] in (1, 5) else 175
        col_o = (*hex_to_rgb(COL_O), al_o)
        draw_sphere_partial_track(
            fd, tracks["colon"]["pts"], 26, 32, st["o_frac"], R, cx, cy, radius,
            col_o, width=10 if st["stage"] in (1, 5) else 7, reverse=(not is_s5),
        )
        if st["o_frac"] > 0.75:
            fd.ellipse([hx - 15, hy - 15, hx + 15, hy + 15], fill=(*hex_to_rgb(COL_O), 65))
            fd.ellipse([hx - 10, hy - 10, hx + 10, hy + 10], fill=(*hex_to_rgb(COL_O), 255), outline=(255, 255, 255, 255), width=3)
            draw_pill(fd, hx + 16, hy - 14, "L26H10", fonts["tag"], (*hex_to_rgb(COL_O), 255), bg=(254, 242, 242, 245), border=(252, 165, 165, 255), px=6, py=2)

    # --- Stage 2: V 归因 (Orange) — backward across ':'(26) -> Germany(26) -> down to Germany(21) ---
    if st["v_frac"] > 0:
        al_v = 255 if st["stage"] in (2, 5) else 165
        col_v = (*hex_to_rgb(COL_V), al_v)
        lw_v = 9 if st["stage"] in (2, 5) else 6
        f_arc = min(1.0, st["v_frac"] / 0.55)
        f_down = max(0.0, (st["v_frac"] - 0.45) / 0.55)
        if is_s5:
            # Forward direction in Stage 5!
            draw_sphere_partial_track(fd, tracks["germany"]["pts"], 18, 26, 1.0, R, cx, cy, radius, col_v, width=lw_v, reverse=False)
            draw_sphere_cross_arc(fd, tracks["germany"]["pts"][26], tracks["colon"]["pts"][26], 1.0, R, cx, cy, radius, col_v, lift=0.24, width=lw_v)
        else:
            # Backward trace in Stage 2: ':'(26) -> Germany(26), then Germany(26) -> down to L18..L23 FFN!
            draw_sphere_cross_arc(fd, tracks["colon"]["pts"][26], tracks["germany"]["pts"][26], f_arc, R, cx, cy, radius, col_v, lift=0.24, width=lw_v)
            draw_sphere_partial_track(fd, tracks["germany"]["pts"], 18, 26, f_down, R, cx, cy, radius, col_v, width=lw_v, reverse=True)
        if f_arc > 0.8:
            gx, gy, _ = project_one(tracks["germany"]["pts"][26], R, cx, cy, radius)
            fd.ellipse([gx - 9, gy - 9, gx + 9, gy + 9], fill=col_v, outline=(255, 255, 255, 255), width=3)

    # --- Stage 3: Q 归因 (Purple) — backward ':'(26)->':'(20) then across ':'(20)->Madrid(20) ---
    if st["q_frac"] > 0:
        al_q = 255 if st["stage"] in (3, 5) else 165
        col_q = (*hex_to_rgb(COL_Q), al_q)
        lw_q = 9 if st["stage"] in (3, 5) else 6
        f_down = min(1.0, st["q_frac"] / 0.48)
        f_arc = max(0.0, (st["q_frac"] - 0.40) / 0.60)
        if is_s5:
            draw_sphere_cross_arc(fd, tracks["madrid"]["pts"][20], tracks["colon"]["pts"][20], 1.0, R, cx, cy, radius, col_q, lift=0.28, width=lw_q)
            draw_sphere_partial_track(fd, tracks["colon"]["pts"], 20, 26, 1.0, R, cx, cy, radius, col_q, width=lw_q, reverse=False)
        else:
            draw_sphere_partial_track(fd, tracks["colon"]["pts"], 20, 26, f_down, R, cx, cy, radius, col_q, width=lw_q, reverse=True)
            draw_sphere_cross_arc(fd, tracks["colon"]["pts"][20], tracks["madrid"]["pts"][20], f_arc, R, cx, cy, radius, col_q, lift=0.28, width=lw_q)
        if f_arc > 0.8:
            mx, my, _ = project_one(tracks["madrid"]["pts"][20], R, cx, cy, radius)
            fd.ellipse([mx - 9, my - 9, mx + 9, my + 9], fill=col_q, outline=(255, 255, 255, 255), width=3)

    # --- Stage 4: K 归因 (Teal) — backward Germany(26)->Germany(16) then across Germany(16)->'\n'(16) ---
    if st["k_frac"] > 0:
        al_k = 255 if st["stage"] in (4, 5) else 165
        col_k = (*hex_to_rgb(COL_K), al_k)
        lw_k = 8 if st["stage"] in (4, 5) else 5
        f_down = min(1.0, st["k_frac"] / 0.48)
        f_arc = max(0.0, (st["k_frac"] - 0.40) / 0.60)
        if is_s5:
            draw_sphere_cross_arc(fd, tracks["nl"]["pts"][16], tracks["germany"]["pts"][16], 1.0, R, cx, cy, radius, col_k, lift=0.22, width=lw_k)
            draw_sphere_partial_track(fd, tracks["germany"]["pts"], 14, 26, 1.0, R, cx, cy, radius, col_k, width=lw_k, reverse=False)
        else:
            draw_sphere_partial_track(fd, tracks["germany"]["pts"], 14, 26, f_down, R, cx, cy, radius, col_k, width=lw_k, reverse=True)
            draw_sphere_cross_arc(fd, tracks["germany"]["pts"][16], tracks["nl"]["pts"][16], f_arc, R, cx, cy, radius, col_k, lift=0.22, width=lw_k)
        if f_arc > 0.8:
            nx, ny, _ = project_one(tracks["nl"]["pts"][16], R, cx, cy, radius)
            fd.ellipse([nx - 8, ny - 8, nx + 8, ny + 8], fill=col_k, outline=(255, 255, 255, 255), width=3)

    # Stage 5 glowing forward convergence pulse dots!
    if is_s5 and 0.0 <= st["fwd_pulse"] <= 1.0:
        fp = st["fwd_pulse"]
        if fp < 0.55:
            s = fp / 0.55
            # Pulse along Q arc (Madrid -> ':' -> L26H10) and K arc ('\n' -> Germany -> L26H10)
            arc_q = lifted_arc(tracks["madrid"]["pts"][20], tracks["colon"]["pts"][20], lift=0.28, n=28)
            pq = arc_q[min(27, int(s * 27))]
            pxq, pyq, _ = project_one(pq, R, cx, cy, radius)
            fd.ellipse([pxq - 12, pyq - 12, pxq + 12, pyq + 12], fill=(*hex_to_rgb(COL_Q), 240), outline=(255, 255, 255, 255), width=3)

            arc_k = lifted_arc(tracks["nl"]["pts"][16], tracks["germany"]["pts"][16], lift=0.22, n=28)
            pk = arc_k[min(27, int(s * 27))]
            pxk, pyk, _ = project_one(pk, R, cx, cy, radius)
            fd.ellipse([pxk - 11, pyk - 11, pxk + 11, pyk + 11], fill=(*hex_to_rgb(COL_K), 240), outline=(255, 255, 255, 255), width=3)
        elif fp < 0.80:
            s = (fp - 0.55) / 0.25
            arc_v = lifted_arc(tracks["germany"]["pts"][26], tracks["colon"]["pts"][26], lift=0.24, n=28)
            pv = arc_v[min(27, int(s * 27))]
            pxv, pyv, _ = project_one(pv, R, cx, cy, radius)
            fd.ellipse([pxv - 13, pyv - 13, pxv + 13, pyv + 13], fill=(*hex_to_rgb(COL_V), 255), outline=(255, 255, 255, 255), width=3)
        else:
            s = (fp - 0.80) / 0.20
            idx = 26 + int(round(s * 6))
            po = tracks["colon"]["pts"][min(32, idx)]
            pxo, pyo, _ = project_one(po, R, cx, cy, radius)
            fd.ellipse([pxo - 14, pyo - 14, pxo + 14, pyo + 14], fill=(*hex_to_rgb(COL_O), 255), outline=(255, 255, 255, 255), width=3)

    # Bottom status badge on Left Card
    b_txt = st["badge_l"]
    b_col = st["stage_col"]
    bb = fd.textbbox((0, 0), b_txt, font=fonts["sm_b"])
    draw_pill(fd, cx - (bb[2] - bb[0]) * 0.5, cy + radius + 44, b_txt, fonts["sm_b"], (*hex_to_rgb(b_col), 255), border=(*hex_to_rgb(b_col), 175), px=12, py=5)

    img.alpha_composite(fl)


def render_right_circuit_grid(draw: ImageDraw.ImageDraw, rx0, ry0, rx1, ry1, SS, st, fonts, lang: str = "zh"):
    """Synchronized 2D Token x Layer Backward Attribution Circuit Grid."""
    xs = {
        "madrid":  rx0 + 82 * SS,
        "nl":      rx0 + 180 * SS,
        "germany": rx0 + 286 * SS,
        "colon":   rx0 + 402 * SS,
    }
    col_meta = [
        ("madrid",  "Madrid",  "#7c3aed"),
        ("nl",      "'\\n'",   "#64748b"),
        ("germany", "Germany", "#2563eb"),
        ("colon",   "':'",     "#1e293b"),
    ]

    y_out   = ry0 + 28 * SS
    y_ffn26 = ry0 + 82 * SS
    y_l26   = ry0 + 146 * SS
    y_l23   = ry0 + 216 * SS
    y_l18   = ry0 + 286 * SS
    y_l00   = ry0 + 350 * SS
    y_bot   = ry0 + 394 * SS

    for yl, l_txt in [(y_ffn26, "L26–28"), (y_l26, "L26"), (y_l23, "L21–25"), (y_l18, "L16–22"), (y_l00, "L00")]:
        draw.line([(rx0 + 44 * SS, yl), (rx1 - 10 * SS, yl)], fill=(241, 245, 249, 255), width=2)
        draw.text((rx0 + 2 * SS, yl - 6 * SS), l_txt, font=fonts["tiny"], fill=(148, 163, 184, 255))

    for k, lbl, c_hex in col_meta:
        x = xs[k]
        rgb = hex_to_rgb(c_hex)
        draw.line([(x, y_bot - 14 * SS), (x, y_out + 18 * SS)], fill=(226, 232, 240, 255), width=5 * SS)
        draw.rounded_rectangle([x - 36 * SS, y_bot - 12 * SS, x + 36 * SS, y_bot + 12 * SS], radius=7 * SS, fill=(248, 250, 252, 255), outline=(*rgb, 175), width=2)
        draw_centered_text(draw, x, y_bot, lbl, fonts["sm_b"], (*rgb, 255))

    # Helper to draw a sleek module node box centered at (x, y)
    def node_box(x, y, w_half, h_half, title, sub, active_col: str | None, active_strong: bool = False):
        if active_col:
            rgb = hex_to_rgb(active_col)
            bg = (*rgb, 255) if active_strong else (
                (254, 242, 242, 255) if active_col == COL_O else
                (255, 251, 235, 255) if active_col == COL_V else
                (245, 243, 255, 255) if active_col == COL_Q else
                (240, 253, 250, 255)
            )
            bd = (*rgb, 255)
            tc = (255, 255, 255, 255) if active_strong else (15, 23, 42, 255)
            sc = (255, 255, 255, 230) if active_strong else (*rgb, 255)
            lw = 3
        else:
            bg, bd, tc, sc, lw = (255, 255, 255, 255), (203, 213, 225, 255), (148, 163, 184, 255), (180, 190, 204, 255), 2
        draw.rounded_rectangle([x - w_half, y - h_half, x + w_half, y + h_half], radius=8 * SS, fill=bg, outline=bd, width=lw)
        if sub:
            draw_centered_text(draw, x, y - 6 * SS, title, fonts["tiny_b"], tc)
            draw_centered_text(draw, x, y + 7 * SS, sub, fonts["tiny"], sc)
        else:
            draw_centered_text(draw, x, y, title, fonts["sm_b"], tc)

    stg = st["stage"]
    is_s5 = (stg == 5)

    # --- 1) Draw Arrows FIRST (behind nodes so boxes stay crisp!) ---
    # O-Attribution (Red): Output(y_out) <-> L26-28 FFN(y_ffn26) <-> L26H10(y_l26) on ':' column
    if st["o_frac"] > 0:
        f = st["o_frac"]
        al = 255 if stg in (1, 5) else 175
        col = (*hex_to_rgb(COL_O), al)
        w = 6 * SS if stg in (1, 5) else 4 * SS
        if is_s5:
            draw_arrow_2d(draw, (xs["colon"], y_l26 - 18 * SS), (xs["colon"], y_ffn26 + 16 * SS), col, width=w)
            draw_arrow_2d(draw, (xs["colon"], y_ffn26 - 16 * SS), (xs["colon"], y_out + 15 * SS), col, width=w)
        else:
            # Backward arrow downwards!
            f1 = min(1.0, f / 0.5)
            f2 = max(0.0, (f - 0.45) / 0.55)
            if f1 > 0.05:
                y_to = y_out + 15 * SS + f1 * ((y_ffn26 - 16 * SS) - (y_out + 15 * SS))
                draw_arrow_2d(draw, (xs["colon"], y_out + 15 * SS), (xs["colon"], y_to), col, width=w)
            if f2 > 0.05:
                y_to2 = y_ffn26 + 16 * SS + f2 * ((y_l26 - 19 * SS) - (y_ffn26 + 16 * SS))
                draw_arrow_2d(draw, (xs["colon"], y_ffn26 + 16 * SS), (xs["colon"], y_to2), col, width=w)

    # V-Attribution (Orange): L26H10(colon, y_l26) <-> Germany(y_l26) <-> L21-23 FFN(germany, y_l23) <-> L00 FFN(germany, y_l00)
    if st["v_frac"] > 0:
        f = st["v_frac"]
        al = 255 if stg in (2, 5) else 170
        col = (*hex_to_rgb(COL_V), al)
        w = 6 * SS if stg in (2, 5) else 4 * SS
        f1 = min(1.0, f / 0.48)
        f2 = max(0.0, (f - 0.40) / 0.60)
        if is_s5:
            draw_arrow_2d(draw, (xs["germany"], y_l00 - 16 * SS), (xs["germany"], y_l23 + 17 * SS), col, width=w - 1)
            draw_arrow_2d(draw, (xs["germany"], y_l23 - 17 * SS), (xs["germany"], y_l26 + 8 * SS), col, width=w)
            draw_curved_2d_arrow(draw, (xs["germany"] + 16 * SS, y_l26 - 6 * SS), (xs["colon"] - 50 * SS, y_l26 - 6 * SS), -20 * SS, col, width=w, frac=1.0)
        else:
            # Backward: L26H10 -> Germany(L26) -> down to L21-23 FFN!
            draw_curved_2d_arrow(draw, (xs["colon"] - 50 * SS, y_l26 - 6 * SS), (xs["germany"] + 10 * SS, y_l26 - 6 * SS), -20 * SS, col, width=w, frac=f1)
            if f2 > 0.05:
                y_to = y_l26 + 4 * SS + f2 * ((y_l23 - 17 * SS) - (y_l26 + 4 * SS))
                draw_arrow_2d(draw, (xs["germany"], y_l26 + 4 * SS), (xs["germany"], y_to), col, width=w)
                if f2 > 0.65:
                    f3 = (f2 - 0.65) / 0.35
                    y_to3 = y_l23 + 17 * SS + f3 * ((y_l00 - 16 * SS) - (y_l23 + 17 * SS))
                    draw_arrow_2d(draw, (xs["germany"], y_l23 + 17 * SS), (xs["germany"], y_to3), col, width=w - 1)
        if f1 > 0.65:
            v_lbl = "V · OV 搬运" if lang == "zh" else "V · OV copy"
            draw_pill(draw, 0.5 * (xs["germany"] + xs["colon"]) - 28 * SS, y_l26 - 30 * SS, v_lbl, fonts["tiny_b"], (*hex_to_rgb(COL_V), 255), bg=(255, 251, 235, 245), border=(252, 211, 77, 255), px=5, py=2)

    # Q-Attribution (Purple): L26H10(colon, y_l26) <-> L24-25(colon, y_l23) <-> L20-23(colon, y_l18) <-> Madrid(y_l18)
    if st["q_frac"] > 0:
        f = st["q_frac"]
        al = 255 if stg in (3, 5) else 170
        col = (*hex_to_rgb(COL_Q), al)
        w = 6 * SS if stg in (3, 5) else 4 * SS
        f1 = min(1.0, f / 0.45)
        f2 = max(0.0, (f - 0.38) / 0.62)
        if is_s5:
            draw_curved_2d_arrow(draw, (xs["madrid"] + 36 * SS, y_l18 + 6 * SS), (xs["colon"] - 46 * SS, y_l18 + 6 * SS), 34 * SS, col, width=w, frac=1.0)
            draw_arrow_2d(draw, (xs["colon"], y_l18 - 16 * SS), (xs["colon"], y_l23 + 17 * SS), col, width=w)
            draw_arrow_2d(draw, (xs["colon"], y_l23 - 17 * SS), (xs["colon"], y_l26 + 19 * SS), col, width=w)
        else:
            if f1 > 0.05:
                y_to = y_l26 + 19 * SS + f1 * ((y_l23 - 17 * SS) - (y_l26 + 19 * SS))
                draw_arrow_2d(draw, (xs["colon"], y_l26 + 19 * SS), (xs["colon"], y_to), col, width=w)
            if f2 > 0.05:
                f2a = min(1.0, f2 / 0.42)
                y_to2 = y_l23 + 17 * SS + f2a * ((y_l18 - 16 * SS) - (y_l23 + 17 * SS))
                draw_arrow_2d(draw, (xs["colon"], y_l23 + 17 * SS), (xs["colon"], y_to2), col, width=w)
                f2b = max(0.0, (f2 - 0.35) / 0.65)
                draw_curved_2d_arrow(draw, (xs["colon"] - 46 * SS, y_l18 + 6 * SS), (xs["madrid"] + 36 * SS, y_l18 + 6 * SS), 34 * SS, col, width=w, frac=f2b)
        if f2 > 0.65:
            q_lbl = "Q · 任务 Query" if lang == "zh" else "Q · Task Query"
            draw_pill(draw, 0.5 * (xs["madrid"] + xs["colon"]) - 42 * SS, y_l18 + 20 * SS, q_lbl, fonts["tiny_b"], (*hex_to_rgb(COL_Q), 255), bg=(245, 243, 255, 245), border=(196, 181, 253, 255), px=5, py=2)

    # K-Attribution (Teal): L26H10(K) <-> Germany(y_l26+8) & adjacent '\n'(15) <-> Germany(16) (ZERO crossing!)
    if st["k_frac"] > 0:
        f = st["k_frac"]
        al = 255 if stg in (4, 5) else 170
        col = (*hex_to_rgb(COL_K), al)
        w = 5 * SS if stg in (4, 5) else 3 * SS
        f1 = min(1.0, f / 0.45)
        f2 = max(0.0, (f - 0.38) / 0.62)
        if is_s5:
            draw_curved_2d_arrow(draw, (xs["nl"] + 32 * SS, y_l18 - 4 * SS), (xs["germany"] - 44 * SS, y_l18 - 4 * SS), -18 * SS, col, width=w, frac=1.0)
            draw_curved_2d_arrow(draw, (xs["germany"] + 16 * SS, y_l26 + 8 * SS), (xs["colon"] - 50 * SS, y_l26 + 8 * SS), 20 * SS, col, width=w, frac=1.0)
        else:
            draw_curved_2d_arrow(draw, (xs["colon"] - 50 * SS, y_l26 + 8 * SS), (xs["germany"] + 10 * SS, y_l26 + 8 * SS), 20 * SS, col, width=w, frac=f1)
            if f2 > 0.05:
                draw_curved_2d_arrow(draw, (xs["germany"] - 44 * SS, y_l18 - 4 * SS), (xs["nl"] + 32 * SS, y_l18 - 4 * SS), -18 * SS, col, width=w, frac=f2)
        if f1 > 0.65:
            k_lbl = "K · QK 匹配" if lang == "zh" else "K · QK match"
            k_off = 28 * SS if lang == "zh" else 39 * SS
            draw_pill(draw, 0.5 * (xs["germany"] + xs["colon"]) - k_off, y_l26 + 16 * SS, k_lbl, fonts["tiny_b"], (*hex_to_rgb(COL_K), 255), bg=(240, 253, 250, 245), border=(94, 234, 212, 255), px=5, py=2)

    # --- 2) Draw Module Nodes ON TOP of arrows (clean, minimal, matched to Section 1.4!) ---
    node_box(xs["colon"], y_out, 68 * SS, 15 * SS, "Output: Berlin (85.6%)", "", COL_O, active_strong=(stg in (1, 5)))
    node_box(xs["colon"], y_ffn26, 48 * SS, 16 * SS, "L26–28 FFN", "接力放大输出" if lang == "zh" else "Amplifies logit", COL_O if st["o_frac"] > 0.35 else None, active_strong=(stg == 1 and st["o_frac"] < 0.7))
    hub_col = COL_O if st["o_frac"] > 0.75 else None
    node_box(xs["colon"], y_l26, 52 * SS, 19 * SS, "L26H10 (Attn)", "决定性 OV 写入" if lang == "zh" else "Key OV write", hub_col, active_strong=(stg in (1, 5)))

    node_box(xs["colon"], y_l23, 50 * SS, 17 * SS, "L24–25 (Attn/FFN)", "锁定 Germany" if lang == "zh" else "Targets Germany", COL_Q if st["q_frac"] > 0.35 else None, active_strong=(stg == 3 and st["q_frac"] < 0.65))
    node_box(xs["colon"], y_l18, 48 * SS, 16 * SS, "L18–22 Attn", "写入首都任务 Q" if lang == "zh" else "Capital task Q", COL_Q if st["q_frac"] > 0.60 else None, active_strong=(stg == 3 and st["q_frac"] >= 0.60))

    node_box(xs["germany"], y_l23, 46 * SS, 17 * SS, "L21–23 FFN", "预写德国知识 V" if lang == "zh" else "Germany value V", COL_V if st["v_frac"] > 0.65 else None, active_strong=(stg == 2 and st["v_frac"] > 0.65))
    node_box(xs["germany"], y_l18, 46 * SS, 16 * SS, "L16–22 Attn", "读 '\\n' 打行首 K" if lang == "zh" else "Line-start Key", COL_K if st["k_frac"] > 0.50 else None, active_strong=(stg == 4 and st["k_frac"] > 0.50))
    l00_col = COL_K if stg == 4 else (COL_V if st["v_frac"] > 0.85 else None)
    node_box(xs["germany"], y_l00, 44 * SS, 16 * SS, "L00 FFN", "国家词性 V & K" if lang == "zh" else "Country V & K", l00_col, active_strong=False)

    node_box(xs["madrid"], y_l18, 36 * SS, 16 * SS, "示范首都 KV" if lang == "zh" else "Demo KV", "L18–22 读入" if lang == "zh" else "Read L18–22", COL_Q if st["q_frac"] > 0.78 else None, active_strong=(stg == 3 and st["q_frac"] > 0.78))
    node_box(xs["nl"], y_l18, 32 * SS, 16 * SS, "换行 KV" if lang == "zh" else "'\\n' KV", "行首结构" if lang == "zh" else "Line-start", COL_K if st["k_frac"] > 0.75 else None, active_strong=(stg == 4 and st["k_frac"] > 0.75))


def render_lang(lang: str):
    tracks = build_sphere_geometry(lang=lang)
    timeline = build_timeline(lang=lang)
    total_frames = len(timeline)
    print(f"[{lang}] Built backward attribution timeline: {total_frames} frames")

    SS = 2
    W, H = 1040 * SS, 610 * SS
    RADIUS = 158 * SS
    CX_L = 256 * SS
    CY_L = 328 * SS

    fonts = {
        "title": load_font(FONT_BOLD, 19 * SS),
        "sub": load_font(FONT_REG, 11 * SS),
        "pt": load_font(FONT_BOLD, 13 * SS),
        "ps": load_font(FONT_REG, 10 * SS),
        "anc_b": load_font(FONT_BOLD, 12 * SS),
        "sm_b": load_font(FONT_BOLD, 11 * SS),
        "tag": load_font(FONT_BOLD, 10 * SS),
        "tiny_b": load_font(FONT_BOLD, 9 * SS),
        "tiny": load_font(FONT_REG, 9 * SS),
    }

    fdir = OUT_DIR / f"frames_backward_{lang}"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("frame_*.png"):
        old.unlink()

    if lang == "zh":
        legend_items = [
            (1, COL_O, "O 归因 · 谁写入答案"),
            (2, COL_V, "V 归因 · 搬什么内容"),
            (3, COL_Q, "Q 归因 · 为何找它"),
            (4, COL_K, "K 归因 · 为何被命中"),
        ]
        lt, ls = "球面多 Token 轨迹与跨轨迹信息流", "4 条独立残差轨迹并排前传 · 彩色弧线 = 倒推发现的跨轨迹线索"
        rt, rs = "二维电路展开：O → V → Q → K 倒推归因与复合", "SmolLM2-360M ('Germany:' → ' Berlin') 实测电路（纵轴 = 层数，横轴 = Token）"
    else:
        legend_items = [
            (1, COL_O, "O · Who writes"),
            (2, COL_V, "V · What is copied"),
            (3, COL_Q, "Q · Why it seeks"),
            (4, COL_K, "K · Why it matches"),
        ]
        lt, ls = "3D Sphere: Multi-Token Trajectories & Cross-Token Flow", "4 token streams on the sphere · Colored arcs = attributed cross-token links"
        rt, rs = "2D Circuit Grid: Backward O → V → Q → K Composition", "SmolLM2-360M ('Germany:' → ' Berlin') circuit (Y = Layer, X = Token)"

    for fi, st in enumerate(timeline):
        az = 4.0 + 8.0 * math.sin(2.0 * math.pi * fi / total_frames)
        el = 15.0 + 2.5 * math.cos(2.0 * math.pi * fi / total_frames)
        R = cam_matrix(az, el)

        img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)

        hl = st["headline"]
        hb = draw.textbbox((0, 0), hl, font=fonts["title"])
        draw.text(((W - (hb[2] - hb[0])) // 2, 10 * SS), hl, font=fonts["title"], fill=(*hex_to_rgb(st["stage_col"]), 255))

        sn = st["sub_note"]
        sb = draw.textbbox((0, 0), sn, font=fonts["sub"])
        draw.text(((W - (sb[2] - sb[0])) // 2, 39 * SS), sn, font=fonts["sub"], fill=(51, 65, 85, 255))

        lx = 115 * SS
        ly = 62 * SS
        for sid, scol, stxt in legend_items:
            is_hi = (st["stage"] == sid or st["stage"] == 5)
            rgb = hex_to_rgb(scol)
            bg = (*rgb, 255) if is_hi else (248, 250, 252, 255)
            tc = (255, 255, 255, 255) if is_hi else (*rgb, 220)
            draw.rounded_rectangle([lx, ly, lx + 190 * SS, ly + 22 * SS], radius=11 * SS, fill=bg, outline=(*rgb, 220), width=2)
            draw_centered_text(draw, lx + 95 * SS, ly + 11 * SS, stxt, fonts["tag"], tc)
            lx += 206 * SS

        draw.line([(20 * SS, 92 * SS), (W - 20 * SS, 92 * SS)], fill=(226, 232, 240, 255), width=2)

        ct, cb = 100 * SS, 594 * SS
        lx0, lx1 = 18 * SS, 496 * SS
        rx0, rx1 = 508 * SS, 1022 * SS
        for x0, x1 in [(lx0, lx1), (rx0, rx1)]:
            draw.rounded_rectangle([x0, ct, x1, cb], radius=14 * SS, fill=(252, 253, 255, 255), outline=(226, 232, 240, 255), width=2)

        b1 = draw.textbbox((0, 0), lt, font=fonts["pt"])
        b2 = draw.textbbox((0, 0), ls, font=fonts["ps"])
        draw.text((CX_L - (b1[2] - b1[0]) // 2, 109 * SS), lt, font=fonts["pt"], fill=(30, 41, 59, 255))
        draw.text((CX_L - (b2[2] - b2[0]) // 2, 128 * SS), ls, font=fonts["ps"], fill=(100, 116, 139, 255))

        rcx = (rx0 + rx1) // 2
        r1 = draw.textbbox((0, 0), rt, font=fonts["pt"])
        r2 = draw.textbbox((0, 0), rs, font=fonts["ps"])
        draw.text((rcx - (r1[2] - r1[0]) // 2, 109 * SS), rt, font=fonts["pt"], fill=(30, 41, 59, 255))
        draw.text((rcx - (r2[2] - r2[0]) // 2, 128 * SS), rs, font=fonts["ps"], fill=(100, 116, 139, 255))

        render_left_sphere(img, CX_L, CY_L + 16 * SS, RADIUS, R, tracks, st, fonts)

        draw = ImageDraw.Draw(img)
        render_right_circuit_grid(draw, rx0 + 14 * SS, 152 * SS, rx1 - 10 * SS, cb - 8 * SS, SS, st, fonts, lang=lang)

        out_img = img.convert("RGB").resize((W // SS, H // SS), Image.Resampling.LANCZOS)
        out_img.save(fdir / f"frame_{fi:03d}.png")

    gif_path = OUT_DIR / f"backward_attribution_ovqk_{lang}.gif"
    mp4_path = OUT_DIR / f"backward_attribution_ovqk_{lang}.mp4"
    palette_path = OUT_DIR / f"palette_backward_{lang}.png"

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "9", "-i", str(fdir / "frame_%03d.png"),
        "-vf", "palettegen=max_colors=192:stats_mode=diff", str(palette_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "9", "-i", str(fdir / "frame_%03d.png"),
        "-i", str(palette_path),
        "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "9", "-i", str(fdir / "frame_%03d.png"),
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
    global OUT_DIR
    args = _parse_args()
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    langs = ("zh", "en") if args.lang == "both" else (args.lang,)
    for lang in langs:
        render_lang(lang)


if __name__ == "__main__":
    main()
