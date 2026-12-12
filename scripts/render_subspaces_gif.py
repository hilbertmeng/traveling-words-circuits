"""Render a high-craft side-by-side translucent 3D glass sphere GIF comparing
View B (3D Spherical PCA) and View C (5-Capital Contrastive Subspace) for SmolLM2-360M Case 1.
Runs on elderberry (GPU 0, llm conda env) using exact model traces + analytical 2-pass glass rendering.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer


OUT_DIR = Path(os.environ.get("OUT_DIR", "./outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR = OUT_DIR / "frames_bc"
FRAME_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M"
PROMPT = "France: Paris\nJapan: Tokyo\nChina: Beijing\nSpain: Madrid\nGermany:"
TARGET_STR = " Berlin"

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


# Exact Turbo colormap polynomial approximation (Google AI Turbo)
def turbo_rgb(t: float) -> tuple[int, int, int]:
    t = float(np.clip(t, 0.0, 1.0))
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return (int(np.clip(r, 0, 1) * 255), int(np.clip(g, 0, 1) * 255), int(np.clip(b, 0, 1) * 255))


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rms_norm_apply(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * weight


@torch.no_grad()
def extract_view_bc_data() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32, local_files_only=True
    ).to(device).eval()

    n_layers = model.config.num_hidden_layers
    eps = model.config.rms_norm_eps

    def single_token_id(s: str) -> int:
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"{s!r} -> {ids}"
        return ids[0]

    enc = tok(PROMPT, return_tensors="pt").to(device)
    cache = {"h_emb": None, "h_post_attn": [None] * n_layers, "h_post_ffn": [None] * n_layers, "attn_out": [None] * n_layers}
    handles = [
        model.model.embed_tokens.register_forward_hook(lambda m, i, o: cache.__setitem__("h_emb", o[0, -1].detach().clone()))
    ]
    for l, layer in enumerate(model.model.layers):
        def make_attn_h(li):
            return lambda m, i, o: cache["attn_out"].__setitem__(li, o[0][0, -1].detach().clone())
        def make_layer_h(li):
            def fn(m, i, o):
                h_in = i[0][0, -1].detach().clone()
                cache["h_post_attn"][li] = h_in + cache["attn_out"][li]
                cache["h_post_ffn"][li] = o[0][0, -1].detach().clone()
            return fn
        handles.append(layer.self_attn.register_forward_hook(make_attn_h(l)))
        handles.append(layer.register_forward_hook(make_layer_h(l)))
    try:
        model(**enc)
    finally:
        for h in handles:
            h.remove()

    steps = [("Emb", 0.0, cache["h_emb"])]
    for l in range(n_layers):
        steps.append((f"L{l:02d}.Attn", l + 0.5, cache["h_post_attn"][l]))
        steps.append((f"L{l:02d}.FFN", l + 1.0, cache["h_post_ffn"][l]))

    H_raw = torch.stack([s[2] for s in steps], dim=0)
    gamma = model.model.norm.weight.detach()
    W_U = model.lm_head.weight.detach()
    W_U_unit = F.normalize(W_U, dim=-1)
    H_normed = rms_norm_apply(H_raw, gamma, eps)
    Z_unit = F.normalize(H_normed, dim=-1)
    probs = torch.softmax(H_normed @ W_U.T, dim=-1)
    tgt_id = single_token_id(TARGET_STR)
    p_berlin = probs[:, tgt_id].cpu().numpy()

    # --- View B: 3D Spherical PCA ---
    Z_np = Z_unit.cpu().numpy()
    pca = PCA(n_components=3)
    P_pca = pca.fit_transform(Z_np)
    traj_b = P_pca / (np.linalg.norm(P_pca, axis=-1, keepdims=True) + 1e-12)
    evr_sum = float(pca.explained_variance_ratio_.sum() * 100.0)

    anchors_b_cfg = [
        (" Berlin", "#e63946", "Berlin"),
        ("Germany", "#1d4ed8", "Germany"),
        (":", "#475569", "':'"),
        (" Frankfurt", "#f59e0b", "Frankfurt"),
        (" Madrid", "#8b5cf6", "Madrid"),
        (" Paris", "#0f766e", "Paris"),
    ]
    anchors_b = []
    for raw_s, col, disp in anchors_b_cfg:
        u = W_U_unit[single_token_id(raw_s)].cpu().numpy()
        p = pca.transform(u[None, :])[0]
        p = p / (np.linalg.norm(p) + 1e-12)
        anchors_b.append({"label": disp, "color": col, "pos": p, "is_target": raw_s == " Berlin"})

    # --- View C: 5-Capital Contrastive Subspace ---
    capitals_cfg = [
        (" Berlin", "#e63946", "Berlin"),
        (" Paris", "#1d4ed8", "Paris"),
        (" Tokyo", "#f59e0b", "Tokyo"),
        (" Beijing", "#0f766e", "Beijing"),
        (" Madrid", "#7c3aed", "Madrid"),
    ]
    c_ids = [single_token_id(s) for s, _, _ in capitals_cfg]
    U_c = W_U[c_ids]
    U_centered = U_c - U_c.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(U_centered, full_matrices=False)
    rank = int((S > 1e-5).sum().item())
    Q_full = Vh[:rank]
    Q3 = Vh[:3]

    U_full_unit = F.normalize(U_centered @ Q_full.T, dim=-1)
    H_full_unit = F.normalize(H_normed @ Q_full.T, dim=-1)
    cos_c_berlin = (H_full_unit @ U_full_unit[0]).clamp(-1.0, 1.0).cpu().numpy()
    deg_c_berlin = np.degrees(np.arccos(cos_c_berlin))
    deg_c_final_others = [
        float(np.degrees(np.arccos((H_full_unit[-1] @ U_full_unit[i]).clamp(-1.0, 1.0).item())))
        for i in range(1, len(capitals_cfg))
    ]

    U_3d = F.normalize(U_centered @ Q3.T, dim=-1).cpu().numpy()
    H_3d_raw = (H_normed @ Q3.T).cpu().numpy()
    traj_c = H_3d_raw / (np.linalg.norm(H_3d_raw, axis=-1, keepdims=True) + 1e-12)
    # SVD sign is arbitrary: orient Z so target 'Berlin' sits in the sunlit upper hemisphere (+z)
    if U_3d[0, 2] < 0:
        U_3d[:, 2] *= -1.0
        traj_c[:, 2] *= -1.0
    anchors_c = [
        {"label": disp, "color": col, "pos": U_3d[i], "is_target": (i == 0)}
        for i, (_, col, disp) in enumerate(capitals_cfg)
    ]

    # Full-space angle to Berlin for View B readout
    cos_full_berlin = (Z_unit @ W_U_unit[tgt_id]).clamp(-1.0, 1.0).cpu().numpy()
    deg_full_berlin = np.degrees(np.arccos(cos_full_berlin))

    return {
        "labels": [s[0] for s in steps],
        "depths": [s[1] for s in steps],
        "p_berlin": p_berlin,
        "deg_full_berlin": deg_full_berlin,
        "deg_c_berlin": deg_c_berlin,
        "deg_c_others_min": min(deg_c_final_others),
        "deg_c_others_max": max(deg_c_final_others),
        "evr_sum": evr_sum,
        "traj_b": traj_b,
        "anchors_b": anchors_b,
        "traj_c": traj_c,
        "anchors_c": anchors_c,
    }


def cam_matrix(azim_deg: float, elev_deg: float) -> np.ndarray:
    """World -> Camera 3x3 rotation matrix. Camera looks along -z_cam (+z_cam is towards viewer)."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Rotate around world Z by -az, then tilt by elev
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    # x_cam right, y_cam up, z_cam out-of-screen towards viewer
    right = np.array([-sa, ca, 0.0])
    forward = np.array([ca * ce, sa * ce, se])  # camera position unit vector (out of screen)
    up = np.array([-ca * se, -sa * se, ce])
    return np.stack([right, up, forward], axis=0)


def build_sphere_layers(radius_px: int, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytical per-pixel translucent frosted-glass sphere RGBA (back shell & front shell)."""
    size = 2 * radius_px + 4
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    u = (xx - cx) / radius_px
    v = -(yy - cy) / radius_px  # +y up
    r2 = u * u + v * v
    # Antialiased edge mask
    r = np.sqrt(np.maximum(r2, 0.0))
    aa = np.clip((1.0 - r) * radius_px + 0.5, 0.0, 1.0)
    nz = np.sqrt(np.maximum(1.0 - np.minimum(r2, 1.0), 0.0))

    # World-space z for cool-slate -> sky-blue -> ice-white gradient (front & back hemispheres)
    # p_world = R^T @ [u, v, ±nz]
    z_world_front = R[0, 2] * u + R[1, 2] * v + R[2, 2] * nz
    z_world_back = R[0, 2] * u + R[1, 2] * v - R[2, 2] * nz

    def tint_from_z(zw: np.ndarray) -> np.ndarray:
        t = np.clip((zw + 1.0) * 0.5, 0.0, 1.0)
        # 4-stop colorscale matching View C: #475569 -> #93c5fd -> #dbeafe -> #f8fafc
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

    # Lighting vectors in camera space
    L = np.array([-0.42, 0.54, 0.73], dtype=np.float32)
    L /= np.linalg.norm(L)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = L + V
    H /= np.linalg.norm(H)

    # Back shell (soft interior tinted translucency)
    back_rgb = tint_from_z(z_world_back) * 0.92 + 18.0
    back_alpha = (0.11 + 0.06 * (1.0 - nz)) * aa
    back_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    back_rgba[..., :3] = np.clip(back_rgb, 0, 255).astype(np.uint8)
    back_rgba[..., 3] = np.clip(back_alpha * 255, 0, 255).astype(np.uint8)

    # Front glass shell (Blinn-Phong + Schlick Fresnel crystal rim + specular sheen)
    ndotl = np.clip(u * L[0] + v * L[1] + nz * L[2], 0.0, 1.0)
    ndoth = np.clip(u * H[0] + v * H[1] + nz * H[2], 0.0, 1.0)
    diffuse = 0.50 + 0.55 * ndotl
    spec = np.power(ndoth, 34.0) * 0.85
    fresnel = np.power(1.0 - nz, 2.3)

    base_rgb = tint_from_z(z_world_front) * diffuse[..., None]
    # Add crisp white specular + cool Fresnel glass rim glow
    rim_col = np.array([100.0, 149.0, 215.0], dtype=np.float32)
    front_rgb = base_rgb * (1.0 - 0.35 * fresnel[..., None]) + rim_col * (0.45 * fresnel[..., None]) + 255.0 * spec[..., None]
    front_alpha = np.clip(0.16 + 0.28 * fresnel + 0.32 * spec, 0.0, 0.72) * aa

    front_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    front_rgba[..., :3] = np.clip(front_rgb, 0, 255).astype(np.uint8)
    front_rgba[..., 3] = np.clip(front_alpha * 255, 0, 255).astype(np.uint8)
    return back_rgba, front_rgba


def make_grid_curves() -> list[tuple[np.ndarray, bool]]:
    """Return list of (points [N, 3], is_equator) for minimal sphere reference arcs."""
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


def project_pts(pts: np.ndarray, R: np.ndarray, cx: float, cy: float, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthographic projection onto (px, py) with depth z_cam."""
    cam = pts @ R.T
    px = cx + cam[:, 0] * radius
    py = cy - cam[:, 1] * radius
    pz = cam[:, 2]
    return px, py, pz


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


def draw_diamond(draw: ImageDraw.ImageDraw, x: float, y: float, r: float, fill, outline, outline_w: int = 2):
    poly = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
    draw.polygon(poly, fill=fill)
    draw.line(poly + [poly[0]], fill=outline, width=outline_w, joint="curve")


def geodesic_subdivide(pts: np.ndarray, sub: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide unit-sphere polyline along great-circle arcs so trajectory hugs the sphere surface."""
    out_pts = []
    out_t = []
    n = len(pts)
    for i in range(n - 1):
        p0, p1 = pts[i], pts[i + 1]
        dot = float(np.clip(np.dot(p0, p1), -1.0, 1.0))
        omega = math.acos(dot)
        for k in range(sub):
            s = k / sub
            if omega < 1e-4 or omega > math.pi - 1e-3:
                v = (1.0 - s) * p0 + s * p1
                v = v / (np.linalg.norm(v) + 1e-12)
            else:
                so = math.sin(omega)
                v = (math.sin((1.0 - s) * omega) / so) * p0 + (math.sin(s * omega) / so) * p1
            out_pts.append(v)
            out_t.append((i + s) / max(n - 1, 1))
    out_pts.append(pts[-1])
    out_t.append(1.0)
    return np.asarray(out_pts, dtype=np.float64), np.asarray(out_t, dtype=np.float64)


def draw_label_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font, text_color, alpha: int = 235):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 8, 4
    rx0, ry0 = x - pad_x, y - pad_y
    rx1, ry1 = x + tw + pad_x, y + th + pad_y
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=8, fill=(255, 255, 255, alpha), outline=(226, 232, 240, alpha), width=2)
    draw.text((x - bbox[0], y - bbox[1]), text, font=font, fill=text_color)


def resolve_label_overlaps(items: list[dict], min_gap: float = 6.0):
    """Greedy vertical de-overlapping of 2D label pill boxes, keeping highest-priority labels closest to anchor."""
    # Sort by priority (target & End first), then y
    placed: list[tuple[float, float, float, float]] = []
    for it in items:
        x0, y0, w, h = it["lx"], it["ly"], it["tw"] + 16, it["th"] + 8
        # Try small vertical shifts alternating down/up until free of overlap
        best_y = y0
        for step in range(28):
            for sign in ((0,) if step == 0 else (1, -1)):
                cand_y = y0 + sign * step * (h * 0.45 + min_gap)
                bx0, by0, bx1, by1 = x0 - 8, cand_y - 4, x0 + w - 8, cand_y + h - 4
                overlap = any(
                    not (bx1 + min_gap < px0 or bx0 - min_gap > px1 or by1 + min_gap < py0 or by0 - min_gap > py1)
                    for px0, py0, px1, py1 in placed
                )
                if not overlap:
                    best_y = cand_y
                    placed.append((bx0, by0, bx1, by1))
                    break
            else:
                continue
            break
        else:
            placed.append((x0 - 8, best_y - 4, x0 + w - 8, best_y + h - 4))
        it["ly"] = best_y


def render_sphere_panel(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: int,
    R: np.ndarray,
    traj: np.ndarray,
    anchors: list[dict],
    step_idx: int,
    font_anchor: ImageFont.FreeTypeFont,
    font_anchor_big: ImageFont.FreeTypeFont,
    font_tag: ImageFont.FreeTypeFont,
):
    """Render one translucent frosted-glass 3D sphere using true 2-pass back/front compositing."""
    # 0) Soft ground shadow below floating sphere
    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    sh_y = cy + radius * 1.07
    for k, a in [(1.0, 8), (0.78, 12), (0.55, 16)]:
        rx = radius * 0.68 * k
        ry = radius * 0.11 * k
        sd.ellipse([cx - rx, sh_y - ry, cx + rx, sh_y + ry], fill=(15, 23, 42, a))
    canvas.alpha_composite(shadow_layer)

    back_rgba, front_rgba = build_sphere_layers(radius, R)
    half = back_rgba.shape[0] // 2
    ox, oy = int(cx - half), int(cy - half)

    # 1) Back hemisphere glass shell
    canvas.alpha_composite(Image.fromarray(back_rgba, "RGBA"), dest=(ox, oy))

    # 2) Back-side grid + back-side trajectory + interior radial rays + back-side anchors
    back_draw_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(back_draw_layer)

    # Back-side grid arcs (z_cam < 0)
    for pts, is_eq in GRID_CURVES:
        px, py, pz = project_pts(pts, R, cx, cy, radius)
        col = (71, 85, 105, 45) if is_eq else (100, 116, 139, 28)
        w = 3 if is_eq else 2
        for i in range(len(pts) - 1):
            if 0.5 * (pz[i] + pz[i + 1]) < 0.0:
                bd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=w)

    # Interior center-to-anchor rays (always inside glass sphere!)
    for a in anchors:
        px, py, pz = project_pts(a["pos"][None, :], R, cx, cy, radius)
        rgb = hex_to_rgb(a["color"])
        ray_alpha = 185 if a["is_target"] else 110
        draw_dashed_line(bd, (cx, cy), (float(px[0]), float(py[0])), (*rgb, ray_alpha), width=5 if a["is_target"] else 3, dash_len=10, gap_len=9)
    # Center dot
    bd.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(30, 41, 59, 145))

    # Back-side trajectory segments (geodesic great-circle arcs hugging the sphere surface)
    n_pts = step_idx + 1
    if n_pts >= 2:
        g_pts, g_t = geodesic_subdivide(traj[:n_pts], sub=8)
        g_t_scaled = g_t * (step_idx / 64.0)
    else:
        g_pts = traj[:1]
        g_t_scaled = np.array([0.0])
    gx, gy, gz = project_pts(g_pts, R, cx, cy, radius)
    tx, ty, tz = project_pts(traj[:n_pts], R, cx, cy, radius)
    for i in range(len(g_pts) - 1):
        if 0.5 * (gz[i] + gz[i + 1]) < 0.0:
            rgb = turbo_rgb(float(g_t_scaled[i]))
            bd.line([(gx[i], gy[i]), (gx[i + 1], gy[i + 1])], fill=(*rgb, 115), width=8)

    # Back-side anchors (muted through glass)
    back_labels = []
    front_anchors = []
    for a in anchors:
        px, py, pz = project_pts(a["pos"][None, :], R, cx, cy, radius)
        item = (float(px[0]), float(py[0]), float(pz[0]), a)
        if pz[0] < 0.0:
            rgb = hex_to_rgb(a["color"])
            r_m = 15 if a["is_target"] else 11
            draw_diamond(bd, item[0], item[1], r_m, fill=(*rgb, 135), outline=(255, 255, 255, 160), outline_w=3)
            back_labels.append(item)
        else:
            front_anchors.append(item)

    canvas.alpha_composite(back_draw_layer)

    # 3) Front hemisphere frosted glass shell (creates genuine depth separation!)
    canvas.alpha_composite(Image.fromarray(front_rgba, "RGBA"), dest=(ox, oy))

    # 4) Front-side grid + front-side trajectory + glowing head + front-side anchors + labels
    front_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(front_layer)

    # Front-side grid arcs (z_cam >= 0)
    for pts, is_eq in GRID_CURVES:
        px, py, pz = project_pts(pts, R, cx, cy, radius)
        col = (30, 41, 59, 105) if is_eq else (71, 85, 105, 58)
        w = 4 if is_eq else 2
        for i in range(len(pts) - 1):
            if 0.5 * (pz[i] + pz[i + 1]) >= 0.0:
                fd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=w)

    # Front-side trajectory segments (vivid Turbo, hugging sphere surface)
    for i in range(len(g_pts) - 1):
        if 0.5 * (gz[i] + gz[i + 1]) >= 0.0:
            rgb = turbo_rgb(float(g_t_scaled[i]))
            fd.line([(gx[i], gy[i]), (gx[i + 1], gy[i + 1])], fill=(*rgb, 245), width=10)
            r_j = 4
            fd.ellipse([gx[i + 1] - r_j, gy[i + 1] - r_j, gx[i + 1] + r_j, gy[i + 1] + r_j], fill=(*rgb, 245))

    # Start marker (Emb)
    sx, sy, sz = float(tx[0]), float(ty[0]), float(tz[0])
    s_alpha = 235 if sz >= 0 else 135
    fd.rectangle([sx - 10, sy - 10, sx + 10, sy + 10], fill=(33, 37, 41, s_alpha), outline=(255, 255, 255, s_alpha), width=3)

    # Current active step glowing head orb
    ex, ey, ez = float(tx[-1]), float(ty[-1]), float(tz[-1])
    head_rgb = turbo_rgb(step_idx / 64.0)
    h_alpha = 255 if ez >= 0 else 170
    fd.ellipse([ex - 20, ey - 20, ex + 20, ey + 20], fill=(*head_rgb, 70))
    fd.ellipse([ex - 13, ey - 13, ex + 13, ey + 13], fill=(*head_rgb, h_alpha), outline=(255, 255, 255, 255), width=4)

    # Front-side anchors sorted back-to-front
    front_anchors.sort(key=lambda t: t[2])
    for ax, ay, az, a in front_anchors:
        rgb = hex_to_rgb(a["color"])
        r_m = 18 if a["is_target"] else 13
        if a["is_target"]:
            fd.ellipse([ax - 26, ay - 26, ax + 26, ay + 26], fill=(*rgb, 42))
        draw_diamond(fd, ax, ay, r_m, fill=(*rgb, 255), outline=(255, 255, 255, 255), outline_w=4)

    # Labels with automatic collision avoidance so city tags & End(L32) never overlap
    label_items = []
    for is_front, bucket in [(True, front_anchors), (False, back_labels)]:
        for ax, ay, az, a in bucket:
            rgb = hex_to_rgb(a["color"])
            fnt = font_anchor_big if a["is_target"] else font_anchor
            dx, dy = ax - cx, ay - cy
            d = math.hypot(dx, dy) + 1e-6
            off = 28 if a["is_target"] else 22
            lx = ax + (dx / d) * off
            ly = ay + (dy / d) * off - 14
            bbox = fd.textbbox((0, 0), a["label"], font=fnt)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if dx < -20:
                lx -= tw
            elif abs(dx) <= 20:
                lx -= tw * 0.5
            label_items.append({
                "prio": 0 if a["is_target"] else (1 if is_front else 2),
                "ax": ax, "ay": ay, "lx": lx, "ly": ly, "tw": tw, "th": th,
                "text": a["label"], "font": fnt,
                "color": (*rgb, 255 if is_front else 170),
                "pill_a": 238 if is_front else 170,
                "rgb": rgb,
            })

    if step_idx == 64:
        eb = fd.textbbox((0, 0), "End (L32)", font=font_tag)
        etw, eth = eb[2] - eb[0], eb[3] - eb[1]
        # Place End (L32) away from target anchor side
        elx = ex - etw - 22 if ex >= cx else ex + 22
        ely = ey + 14
        label_items.append({
            "prio": 0,
            "ax": ex, "ay": ey, "lx": elx, "ly": ely, "tw": etw, "th": eth,
            "text": "End (L32)", "font": font_tag,
            "color": (217, 4, 41, 255), "pill_a": 240, "rgb": (217, 4, 41),
        })

    label_items.sort(key=lambda it: (it["prio"], it["ly"]))
    resolve_label_overlaps(label_items, min_gap=8.0)

    # Draw subtle leader ticks if a pill was shifted, then draw pills (back first, front on top)
    for it in reversed(label_items):
        px_mid = it["lx"] + it["tw"] * 0.5
        py_mid = it["ly"] + it["th"] * 0.5
        if math.hypot(px_mid - it["ax"], py_mid - it["ay"]) > 44:
            fd.line([(it["ax"], it["ay"]), (px_mid, py_mid)], fill=(*it["rgb"], 95), width=2)
        draw_label_pill(fd, it["lx"], it["ly"], it["text"], it["font"], it["color"], alpha=it["pill_a"])

    canvas.alpha_composite(front_layer)


def best_azim_for_target(target_pos: np.ndarray) -> float:
    """Azimuth (deg) that puts target_pos squarely in front-right of camera."""
    ang = math.degrees(math.atan2(target_pos[1], target_pos[0]))
    return ang - 28.0


def render_lang(data: dict, lang: str):
    # 2x supersampled canvas (1920 x 1120 -> downsampled to 960 x 560 for crisp retina + compact GIF)
    SS = 2
    W, H = 960 * SS, 560 * SS
    RADIUS = 168 * SS
    CY = 296 * SS
    CX_B = 248 * SS
    CX_C = 712 * SS

    f_title = load_font(FONT_BOLD, 20 * SS)
    f_sub = load_font(FONT_REG, 12 * SS)
    f_panel_t = load_font(FONT_BOLD, 14 * SS)
    f_panel_s = load_font(FONT_REG, 11 * SS)
    f_anchor = load_font(FONT_BOLD, 11 * SS)
    f_anchor_big = load_font(FONT_BOLD, 14 * SS)
    f_tag = load_font(FONT_BOLD, 10 * SS)
    f_footer = load_font(FONT_BOLD, 12 * SS)
    f_footer_s = load_font(FONT_REG, 11 * SS)

    n_grow = 65
    n_hold = 23
    total_frames = n_grow + n_hold
    deg_per_frame = 1.65

    az_end_b = best_azim_for_target(data["anchors_b"][0]["pos"])
    az_end_c = best_azim_for_target(data["anchors_c"][0]["pos"])
    az0_b = az_end_b - 64 * deg_per_frame
    az0_c = az_end_c - 64 * deg_per_frame

    fdir = OUT_DIR / f"frames_subspaces_{lang}"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("frame_*.png"):
        old.unlink()

    if lang == "zh":
        title_txt = "SmolLM2-360M：同一残差流轨迹（L0 → L32）在两种语义子空间中的投影"
        sub_txt = "案例：France: Paris ... Germany: → ' Berlin'  ｜  左看全局主变化（PCA），右看剥离背景后的 5 首都对比"
        pt_b = "全局主成分空间（3D Spherical PCA）"
        ps_b = f"解释方差 {data['evr_sum']:.1f}% · 城市共享公共语义锥体"
        pt_c = "5 首都去均值对比空间（span{u_c - ū}）"
        ps_c = f"剥离公共背景 · 终点距 Berlin {data['deg_c_berlin'][-1]:.1f}°，其余 {data['deg_c_others_min']:.0f}°–{data['deg_c_others_max']:.0f}°"
    else:
        title_txt = "SmolLM2-360M: One Residual Trajectory (L0 → L32) in Two Subspaces"
        sub_txt = "Case: France: Paris ... Germany: → ' Berlin'  |  Left: Global PCA  |  Right: Centered 5-Capital Contrast"
        pt_b = "Global PCA Subspace (3D Spherical PCA)"
        ps_b = f"{data['evr_sum']:.1f}% global variance · capitals cluster in one semantic cone"
        pt_c = "Centered 5-Capital Subspace (span{u_c - ū})"
        ps_c = f"Common mode removed · lands {data['deg_c_berlin'][-1]:.1f}° from Berlin ({data['deg_c_others_min']:.0f}°–{data['deg_c_others_max']:.0f}° others)"

    print(f"[{lang}] Rendering {total_frames} frames ({W}x{H} -> {W//SS}x{H//SS})...")
    for fi in range(total_frames):
        step_idx = min(fi, 64)
        az_b = az0_b + fi * deg_per_frame
        az_c = az0_c + fi * deg_per_frame
        elev = 21.0 + 4.0 * math.sin(2.0 * math.pi * fi / total_frames)

        img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)

        tb = draw.textbbox((0, 0), title_txt, font=f_title)
        draw.text(((W - (tb[2] - tb[0])) // 2, 14 * SS), title_txt, font=f_title, fill=(15, 23, 42, 255))
        sb = draw.textbbox((0, 0), sub_txt, font=f_sub)
        draw.text(((W - (sb[2] - sb[0])) // 2, 44 * SS), sub_txt, font=f_sub, fill=(71, 85, 105, 255))
        draw.line([(28 * SS, 67 * SS), (W - 28 * SS, 67 * SS)], fill=(226, 232, 240, 255), width=2)

        card_top, card_bot = 76 * SS, 500 * SS
        for x0, x1 in [(22 * SS, 474 * SS), (486 * SS, 938 * SS)]:
            draw.rounded_rectangle(
                [x0, card_top, x1, card_bot], radius=14 * SS,
                fill=(252, 253, 255, 255), outline=(226, 232, 240, 255), width=2,
            )

        b1 = draw.textbbox((0, 0), pt_b, font=f_panel_t)
        b2 = draw.textbbox((0, 0), ps_b, font=f_panel_s)
        draw.text((CX_B - (b1[2] - b1[0]) // 2, 85 * SS), pt_b, font=f_panel_t, fill=(30, 41, 59, 255))
        draw.text((CX_B - (b2[2] - b2[0]) // 2, 106 * SS), ps_b, font=f_panel_s, fill=(100, 116, 139, 255))

        c1 = draw.textbbox((0, 0), pt_c, font=f_panel_t)
        c2 = draw.textbbox((0, 0), ps_c, font=f_panel_s)
        draw.text((CX_C - (c1[2] - c1[0]) // 2, 85 * SS), pt_c, font=f_panel_t, fill=(30, 41, 59, 255))
        draw.text((CX_C - (c2[2] - c2[0]) // 2, 106 * SS), ps_c, font=f_panel_s, fill=(100, 116, 139, 255))

        render_sphere_panel(
            img, CX_B, CY + 12 * SS, RADIUS, cam_matrix(az_b, elev),
            data["traj_b"], data["anchors_b"], step_idx, f_anchor, f_anchor_big, f_tag,
        )
        render_sphere_panel(
            img, CX_C, CY + 12 * SS, RADIUS, cam_matrix(az_c, elev),
            data["traj_c"], data["anchors_c"], step_idx, f_anchor, f_anchor_big, f_tag,
        )

        draw = ImageDraw.Draw(img)
        fy = 512 * SS
        lbl = data["labels"][step_idx]
        p_b = data["p_berlin"][step_idx]
        ang_c = data["deg_c_berlin"][step_idx]
        ang_full = data["deg_full_berlin"][step_idx]

        status_txt = (
            f"当前：{lbl:8s}   |   P(' Berlin') = {p_b*100:5.1f}%   |   全局 θ = {ang_full:4.1f}°   |   对比空间 θ = {ang_c:4.1f}°"
            if lang == "zh" else
            f"Step: {lbl:8s}   |   P(' Berlin') = {p_b*100:5.1f}%   |   Global θ = {ang_full:4.1f}°   |   Contrast θ = {ang_c:4.1f}°"
        )
        draw.text((28 * SS, fy), status_txt, font=f_footer, fill=(15, 23, 42, 255))

        bar_x0, bar_x1, bar_y0, bar_y1 = 28 * SS, 635 * SS, 536 * SS, 545 * SS
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4 * SS, fill=(226, 232, 240, 255))
        frac = step_idx / 64.0
        fill_x1 = bar_x0 + max(10 * SS, int((bar_x1 - bar_x0) * frac))
        n_seg = 48
        for k in range(n_seg):
            sx0 = bar_x0 + int((bar_x1 - bar_x0) * (k / n_seg))
            sx1 = bar_x0 + int((bar_x1 - bar_x0) * ((k + 1) / n_seg))
            if sx0 >= fill_x1:
                break
            sx1 = min(sx1, fill_x1)
            rgb = turbo_rgb((k + 0.5) / n_seg)
            draw.rectangle([sx0, bar_y0, sx1, bar_y1], fill=(*rgb, 255))

        cb_x0, cb_x1, cb_y0, cb_y1 = 720 * SS, 932 * SS, 528 * SS, 539 * SS
        draw.text((cb_x0 - 44 * SS, 524 * SS), "Layer:", font=f_footer_s, fill=(71, 85, 105, 255))
        for k in range(64):
            sx0 = cb_x0 + int((cb_x1 - cb_x0) * (k / 64))
            sx1 = cb_x0 + int((cb_x1 - cb_x0) * ((k + 1) / 64)) + 1
            draw.rectangle([sx0, cb_y0, sx1, cb_y1], fill=(*turbo_rgb(k / 63.0), 255))
        draw.text((cb_x0, 541 * SS), "Emb", font=f_tag, fill=(100, 116, 139, 255))
        draw.text(((cb_x0 + cb_x1) // 2 - 10 * SS, 541 * SS), "L16", font=f_tag, fill=(100, 116, 139, 255))
        draw.text((cb_x1 - 20 * SS, 541 * SS), "L32", font=f_tag, fill=(100, 116, 139, 255))

        out_img = img.convert("RGB").resize((W // SS, H // SS), Image.Resampling.LANCZOS)
        out_img.save(fdir / f"frame_{fi:03d}.png")

    gif_path = OUT_DIR / f"smollm2_subspaces_{lang}.gif"
    mp4_path = OUT_DIR / f"smollm2_subspaces_{lang}.mp4"
    palette_path = OUT_DIR / f"palette_subspaces_{lang}.png"

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "12", "-i", str(fdir / "frame_%03d.png"),
        "-vf", "palettegen=max_colors=176:stats_mode=diff", str(palette_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "12", "-i", str(fdir / "frame_%03d.png"),
        "-i", str(palette_path),
        "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "12", "-i", str(fdir / "frame_%03d.png"),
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
    print("Extracting SmolLM2-360M PCA & Contrastive Subspace trajectories on GPU...")
    data = extract_view_bc_data()
    global OUT_DIR
    args = _parse_args()
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    langs = ("zh", "en") if args.lang == "both" else (args.lang,)
    for lang in langs:
        render_lang(data, lang)


if __name__ == "__main__":
    main()
