"""Render a synchronized View B+ (3D Spherical PCA + Multi-Token KV-Cache Trajectories +
Cross-Token Attention Flow Arcs) animated GIF for SmolLM2-360M Case 1 on elderberry.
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
FRAME_DIR = OUT_DIR / "frames_kvflow"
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


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def turbo_rgb(t: float) -> tuple[int, int, int]:
    t = float(np.clip(t, 0.0, 1.0))
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return (int(np.clip(r, 0, 1) * 255), int(np.clip(g, 0, 1) * 255), int(np.clip(b, 0, 1) * 255))


def rms_norm_apply(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * weight


@torch.no_grad()
def extract_kvflow_data() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32, local_files_only=True
    ).to(device).eval()

    cfg = model.config
    L, H, HKV, D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size
    DH = D // H
    G = H // HKV
    eps = cfg.rms_norm_eps

    def single_id(s: str) -> int:
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1
        return ids[0]

    enc = tok(PROMPT, return_tensors="pt").to(device)
    tokens = [tok.decode([i]) for i in enc["input_ids"][0].tolist()]
    T = len(tokens)

    h_emb = None
    h_post_ffn = [None] * L
    v_cache = [None] * L
    attn_probs = [None] * L

    handles = [
        model.model.embed_tokens.register_forward_hook(lambda m, i, o: nonlocal_set("emb", o[0].detach().clone()))
    ]
    box = {"emb": None}
    def nonlocal_set(k, v):
        box[k] = v

    for l, layer in enumerate(model.model.layers):
        def make_vh(li):
            def fn(m, i, o):
                v_cache[li] = o[0].detach().view(T, HKV, DH).repeat_interleave(G, dim=1)
            return fn
        def make_ah(li):
            def fn(m, i, o):
                attn_probs[li] = o[1][0].detach()
            return fn
        def make_lh(li):
            def fn(m, i, o):
                h_post_ffn[li] = o[0][0].detach().clone()
            return fn
        handles.append(layer.self_attn.v_proj.register_forward_hook(make_vh(l)))
        handles.append(layer.self_attn.register_forward_hook(make_ah(l)))
        handles.append(layer.register_forward_hook(make_lh(l)))

    try:
        model(**enc, output_attentions=True)
    finally:
        for h in handles:
            h.remove()

    h_emb = box["emb"]  # [T, D]
    gamma = model.model.norm.weight.detach()
    W_U = model.lm_head.weight.detach()
    W_U_unit = F.normalize(W_U, dim=-1)
    tgt_id = single_id(TARGET_STR)
    other_ids = [single_id(c) for c in [" Paris", " Tokyo", " Beijing", " Madrid"]]
    u_berlin = W_U[tgt_id] * gamma
    u_contrast = (W_U[tgt_id] - W_U[other_ids].mean(0)) * gamma

    # Fit View B PCA on the last token's 33-layer trajectory (matches Notebook View B closely!)
    # Use 65-step or 33-layer; let's match exact 33-layer states [Emb, L0..L31] for clean layer-by-layer KV bridges
    hs_last = torch.stack([h_emb[-1]] + [h_post_ffn[l][-1] for l in range(L)], dim=0)  # [33, D]
    H_norm_last = rms_norm_apply(hs_last, gamma, eps)
    Z_last = F.normalize(H_norm_last, dim=-1).cpu().numpy()
    p_berlin = torch.softmax(H_norm_last @ W_U.T, dim=-1)[:, tgt_id].cpu().numpy()

    pca = PCA(n_components=3)
    P_last = pca.fit_transform(Z_last)
    traj_last = P_last / (np.linalg.norm(P_last, axis=-1, keepdims=True) + 1e-12)
    evr_sum = float(pca.explained_variance_ratio_.sum() * 100.0)

    def proj_tok_traj(pos_idx: int) -> np.ndarray:
        hs = torch.stack([h_emb[pos_idx]] + [h_post_ffn[l][pos_idx] for l in range(L)], dim=0)
        Zt = F.normalize(rms_norm_apply(hs, gamma, eps), dim=-1).cpu().numpy()
        Pt = pca.transform(Zt)
        return Pt / (np.linalg.norm(Pt, axis=-1, keepdims=True) + 1e-12)

    clue_sources = [
        {"pos": 16, "name": "Germany",   "role": "核心实体线索", "color": "#2563eb"},
        {"pos": 14, "name": "Madrid",    "role": "首都任务向量", "color": "#9338ec"},
        {"pos": 2,  "name": "Paris",     "role": "早期首都线索", "color": "#0d9488"},
        {"pos": 13, "name": "prev ':'",  "role": "前序冒号槽位", "color": "#d97706"},
    ]
    for s in clue_sources:
        s["traj"] = proj_tok_traj(s["pos"])

    # Compute exact per-layer OV flow norm and bridge metrics
    ov_norm_curve = np.zeros((L, T), dtype=np.float64)
    bridge_spec = [
        (9,  0,  13, "L09H00 · 对齐冒号槽位",     "L09H00 · Slot alignment",   "#d97706", False),
        (14, 8,  13, "L14H08 · 强化冒号槽位",     "L14H08 · Slot reinforcement", "#d97706", False),
        (17, 9,  16, "L17H09 · 读 Germany 线索",  "L17H09 · Read Germany",     "#2563eb", False),
        (18, 10, 2,  "L18H10 · 读 Paris 示范",    "L18H10 · Read Paris",       "#0d9488", False),
        (20, 8,  14, "L20H08 · 读 Madrid 任务",   "L20H08 · Read Madrid",      "#9338ec", False),
        (23, 1,  14, "L23H01 · 注入首都任务",     "L23H01 · Capital task",     "#9338ec", False),
        (24, 12, 16, "L24H12 · Germany 线索萌芽", "L24H12 · Germany onset",    "#ef4444", False),
        (26, 10, 16, "L26H10 · 拉取 Germany KV",  "L26H10 · Pull Germany KV",  "#dc2626", True),
        (30, 11, 16, "L30H11 · 终层巩固 Germany", "L30H11 · Final refine",     "#ef4444", False),
    ]
    bridges = []
    for l in range(L):
        W_o = model.model.layers[l].self_attn.o_proj.weight.detach().view(D, H, DH)
        v = v_cache[l]
        att = attn_probs[l][:, -1, :]
        ov = torch.einsum("thd,ohd->tho", v, W_o)
        w_ov = att.unsqueeze(-1) * ov.permute(1, 0, 2)
        ov_norm_curve[l] = w_ov.norm(dim=-1).sum(dim=0).cpu().numpy()
        for bl, bh, bj, blabel_zh, blabel_en, bcol, bhero in bridge_spec:
            if bl == l:
                vec = w_ov[bh, bj]
                bridges.append({
                    "layer": bl, "head": bh, "src_pos": bj,
                    "src_name": tokens[bj].strip() or ":",
                    "label_zh": blabel_zh, "label_en": blabel_en,
                    "color": bcol, "is_hero": bhero,
                    "attn": float(att[bh, bj].item()),
                    "ov_norm": float(vec.norm().item()),
                    "berlin_push": float(torch.dot(vec, u_berlin).item()),
                    "contrast_push": float(torch.dot(vec, u_contrast).item()),
                })

    # Anchors on View B sphere
    anchor_cfg = [
        (" Berlin", "#e63946", "Berlin", True),
        ("Germany", "#1d4ed8", "Germany", False),
        (":", "#475569", "':'", False),
        (" Madrid", "#9338ec", "Madrid", False),
        (" Paris", "#0d9488", "Paris", False),
    ]
    anchors = []
    for raw_s, col, disp, is_t in anchor_cfg:
        u = W_U_unit[single_id(raw_s)].cpu().numpy()
        p = pca.transform(u[None, :])[0]
        p = p / (np.linalg.norm(p) + 1e-12)
        anchors.append({"label": disp, "color": col, "pos": p, "is_target": is_t})

    return {
        "evr_sum": evr_sum,
        "traj_last": traj_last,
        "p_berlin": p_berlin,
        "clue_sources": clue_sources,
        "bridges": bridges,
        "ov_norm_curve": ov_norm_curve,
        "anchors": anchors,
    }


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
        curves.append((np.stack([np.cos(v) * np.cos(lon), np.cos(v) * np.sin(lon), np.sin(v)], axis=-1), False))
    return curves


GRID_CURVES = make_grid_curves()


def lifted_arc(p0: np.ndarray, p1: np.ndarray, lift: float = 0.20, n: int = 24) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        v = (1.0 - t) * p0 + t * p1
        v = v / (np.linalg.norm(v) + 1e-12)
        pts.append(v * (1.0 + lift * math.sin(math.pi * t)))
    return np.asarray(pts)


def geodesic_sub(pts: np.ndarray, sub: int = 5):
    out_p, out_t = [], []
    n = len(pts)
    for i in range(n - 1):
        p0, p1 = pts[i], pts[i + 1]
        dot = float(np.clip(np.dot(p0, p1), -1.0, 1.0))
        om = math.acos(dot)
        for k in range(sub):
            s = k / sub
            if om < 1e-4 or om > math.pi - 1e-3:
                v = (1.0 - s) * p0 + s * p1
                v /= (np.linalg.norm(v) + 1e-12)
            else:
                so = math.sin(om)
                v = (math.sin((1.0 - s) * om) / so) * p0 + (math.sin(s * om) / so) * p1
            out_p.append(v)
            out_t.append((i + s) / max(n - 1, 1))
    out_p.append(pts[-1])
    out_t.append(1.0)
    return np.asarray(out_p), np.asarray(out_t)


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


def draw_diamond(draw, x, y, r, fill, outline, w=3):
    poly = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
    draw.polygon(poly, fill=fill)
    draw.line(poly + [poly[0]], fill=outline, width=w)


def draw_pill(draw, x, y, text, font, text_color, bg=(255, 255, 255, 238), border=(226, 232, 240, 238), px=8, py=4):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle([x - px, y - py, x + tw + px, y + th + py], radius=8, fill=bg, outline=border, width=2)
    draw.text((x - bb[0], y - bb[1]), text, font=font, fill=text_color)


def resolve_overlaps(items, min_gap=6.0):
    placed = []
    for it in items:
        x0, y0, w, h = it["lx"], it["ly"], it["tw"] + 16, it["th"] + 8
        best_y = y0
        for step in range(28):
            for sign in ((0,) if step == 0 else (1, -1)):
                cy = y0 + sign * step * (h * 0.45 + min_gap)
                bx0, by0, bx1, by1 = x0 - 8, cy - 4, x0 + w - 8, cy + h - 4
                if not any(not (bx1 + min_gap < px0 or bx0 - min_gap > px1 or by1 + min_gap < py0 or by0 - min_gap > py1) for px0, py0, px1, py1 in placed):
                    best_y = cy
                    placed.append((bx0, by0, bx1, by1))
                    break
            else:
                continue
            break
        it["ly"] = best_y


def render_lang(data: dict, lang: str):
    SS = 2
    W, H = 1020 * SS, 590 * SS
    RADIUS = 172 * SS
    CX = 282 * SS
    CY = 314 * SS

    f_title = load_font(FONT_BOLD, 20 * SS)
    f_sub = load_font(FONT_REG, 12 * SS)
    f_pt = load_font(FONT_BOLD, 14 * SS)
    f_ps = load_font(FONT_REG, 11 * SS)
    f_anc = load_font(FONT_BOLD, 11 * SS)
    f_anc_b = load_font(FONT_BOLD, 13 * SS)
    f_tag = load_font(FONT_BOLD, 10 * SS)
    f_sm = load_font(FONT_BOLD, 11 * SS)
    f_sm_r = load_font(FONT_REG, 10 * SS)
    f_tiny = load_font(FONT_REG, 9 * SS)

    layer_seq = []
    for l in range(33):
        reps = 4 if l in (23, 24, 26) else (3 if l in (14, 17, 18, 20) else 2)
        layer_seq.extend([l] * reps)
    layer_seq.extend([32] * 16)
    total_frames = len(layer_seq)

    berlin_pos = data["anchors"][0]["pos"]
    az_end = math.degrees(math.atan2(berlin_pos[1], berlin_pos[0])) - 26.0
    deg_step = 1.15
    az0 = az_end - (total_frames - 24) * deg_step

    src_by_pos = {s["pos"]: s for s in data["clue_sources"]}

    fdir = OUT_DIR / f"frames_kvflow_{lang}"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("frame_*.png"):
        old.unlink()

    if lang == "zh":
        t_txt = "SmolLM2-360M：球面多 Token 轨迹与跨 Token KV 信息流"
        s_txt = "末尾 ':' 按层接力读取前序 Token 留下的 KV 线索，在 L26 经 L26H10 拉取 'Germany' 后急转向 ' Berlin'"
        lt = "多 Token 球面轨迹叠加（3D Spherical PCA）"
        ls = "彩线 = 末尾 ':' 主轨迹 · 细线 = 前序 Token · 弧线 = 跨 Token KV 信息流"
        rt = "各源 Token 注入末尾 ':' 的 KV 信息流强度"
        rs = "曲线 = 注意力 OV 写入范数 ||w_OV|| · 红峰 = L26H10 (attn 0.90)"
        stages = [
            (9, 15,  "阶段 1 (L9–L14) · 对齐问答槽位",   "读取前一行 ':' 的 KV 线索", "#d97706"),
            (18, 23, "阶段 2 (L18–L23) · 注入任务信号", "读取 'Paris' / 'Madrid' 的 KV 线索", "#9338ec"),
            (24, 32, "阶段 3 (L24–L26) · 锁定核心实体", "L26H10 从 'Germany' 拉取关键 KV (attn 0.90)", "#dc2626"),
        ]
    else:
        t_txt = "SmolLM2-360M: Multi-Token Trajectories & Cross-Token KV Flow"
        s_txt = "Final ':' pulls prior tokens' KV caches layer by layer, turning sharply toward ' Berlin' via L26H10"
        lt = "Multi-Token Trajectories on Sphere (3D PCA)"
        ls = "Bold = ':' trajectory · Thin = source tokens · Arcs = cross-token KV flow"
        rt = "Cross-Token KV Injection Strength into ':'"
        rs = "Curves = attention OV write norm ||w_OV|| · Peak = L26H10 (attn 0.90)"
        stages = [
            (9, 15,  "Stage 1 (L9–L14) · Slot Alignment",   "Reads prior ':' KV cache", "#d97706"),
            (18, 23, "Stage 2 (L18–L23) · Task Signal",     "Reads 'Paris' / 'Madrid' KV caches", "#9338ec"),
            (24, 32, "Stage 3 (L24–L26) · Entity Retrieval", "L26H10 pulls 'Germany' KV (attn 0.90)", "#dc2626"),
        ]

    print(f"[{lang}] Rendering {total_frames} frames ({W}x{H} -> {W//SS}x{H//SS})...")
    for fi, cur_l in enumerate(layer_seq):
        az = az0 + fi * deg_step
        el = 20.0 + 4.0 * math.sin(2.0 * math.pi * fi / total_frames)
        R = cam_matrix(az, el)

        img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)

        tb = draw.textbbox((0, 0), t_txt, font=f_title)
        draw.text(((W - (tb[2] - tb[0])) // 2, 12 * SS), t_txt, font=f_title, fill=(15, 23, 42, 255))
        sb = draw.textbbox((0, 0), s_txt, font=f_sub)
        draw.text(((W - (sb[2] - sb[0])) // 2, 42 * SS), s_txt, font=f_sub, fill=(71, 85, 105, 255))
        draw.line([(24 * SS, 64 * SS), (W - 24 * SS, 64 * SS)], fill=(226, 232, 240, 255), width=2)

        ct, cb = 74 * SS, 570 * SS
        lx0, lx1 = 20 * SS, 546 * SS
        rx0, rx1 = 558 * SS, 1000 * SS
        for x0, x1 in [(lx0, lx1), (rx0, rx1)]:
            draw.rounded_rectangle([x0, ct, x1, cb], radius=14 * SS, fill=(252, 253, 255, 255), outline=(226, 232, 240, 255), width=2)

        b1 = draw.textbbox((0, 0), lt, font=f_pt)
        b2 = draw.textbbox((0, 0), ls, font=f_ps)
        draw.text((CX - (b1[2] - b1[0]) // 2, 83 * SS), lt, font=f_pt, fill=(30, 41, 59, 255))
        draw.text((CX - (b2[2] - b2[0]) // 2, 103 * SS), ls, font=f_ps, fill=(100, 116, 139, 255))

        # --- Render Left 3D Translucent Sphere ---
        sh_l = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh_l)
        sh_y = CY + RADIUS * 1.07
        for k, a in [(1.0, 8), (0.76, 12), (0.52, 16)]:
            sd.ellipse([CX - RADIUS * 0.68 * k, sh_y - RADIUS * 0.10 * k, CX + RADIUS * 0.68 * k, sh_y + RADIUS * 0.10 * k], fill=(15, 23, 42, a))
        img.alpha_composite(sh_l)

        back_rgba, front_rgba = build_sphere_layers(RADIUS, R)
        half = back_rgba.shape[0] // 2
        ox, oy = int(CX - half), int(CY - half)
        img.alpha_composite(Image.fromarray(back_rgba, "RGBA"), dest=(ox, oy))

        back_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        bd = ImageDraw.Draw(back_layer)

        # Back grid
        for pts, is_eq in GRID_CURVES:
            px, py, pz = project_pts(pts, R, CX, CY, RADIUS)
            col = (71, 85, 105, 42) if is_eq else (100, 116, 139, 24)
            w = 3 if is_eq else 2
            for i in range(len(pts) - 1):
                if 0.5 * (pz[i] + pz[i + 1]) < 0.0:
                    bd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=w)

        bd.ellipse([CX - 6, CY - 6, CX + 6, CY + 6], fill=(30, 41, 59, 135))

        # Precompute source & main trajectories
        src_proj = {}
        for s in data["clue_sources"]:
            gp, _ = geodesic_sub(s["traj"], sub=4)
            src_proj[s["pos"]] = project_pts(gp, R, CX, CY, RADIUS)
            px, py, pz = src_proj[s["pos"]]
            rgb = hex_to_rgb(s["color"])
            a_bk = 85 if s["pos"] == 16 else 52
            w_bk = 5 if s["pos"] == 16 else 3
            for i in range(len(gp) - 1):
                if 0.5 * (pz[i] + pz[i + 1]) < 0.0:
                    bd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=(*rgb, a_bk), width=w_bk)

        # Main query trajectory up to cur_l (back half)
        if cur_l >= 1:
            mgp, mgt = geodesic_sub(data["traj_last"][:cur_l + 1], sub=5)
            mgt = mgt * (cur_l / 32.0)
        else:
            mgp, mgt = data["traj_last"][:1], np.array([0.0])
        mx, my, mz = project_pts(mgp, R, CX, CY, RADIUS)
        for i in range(len(mgp) - 1):
            if 0.5 * (mz[i] + mz[i + 1]) < 0.0:
                bd.line([(mx[i], my[i]), (mx[i + 1], my[i + 1])], fill=(*turbo_rgb(float(mgt[i])), 115), width=8)

        img.alpha_composite(back_layer)
        img.alpha_composite(Image.fromarray(front_rgba, "RGBA"), dest=(ox, oy))

        front_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        fd = ImageDraw.Draw(front_layer)

        # Front grid
        for pts, is_eq in GRID_CURVES:
            px, py, pz = project_pts(pts, R, CX, CY, RADIUS)
            col = (30, 41, 59, 95) if is_eq else (71, 85, 105, 50)
            w = 4 if is_eq else 2
            for i in range(len(pts) - 1):
                if 0.5 * (pz[i] + pz[i + 1]) >= 0.0:
                    fd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=col, width=w)

        # Front source KV trajectories (thin semi-transparent tracks)
        for s in data["clue_sources"]:
            px, py, pz = src_proj[s["pos"]]
            rgb = hex_to_rgb(s["color"])
            a_fr = 165 if s["pos"] == 16 else 105
            w_fr = 5 if s["pos"] == 16 else 3
            for i in range(len(px) - 1):
                if 0.5 * (pz[i] + pz[i + 1]) >= 0.0:
                    fd.line([(px[i], py[i]), (px[i + 1], py[i + 1])], fill=(*rgb, a_fr), width=w_fr)

        # Front main trajectory (vibrant Turbo)
        for i in range(len(mgp) - 1):
            if 0.5 * (mz[i] + mz[i + 1]) >= 0.0:
                rgb = turbo_rgb(float(mgt[i]))
                fd.line([(mx[i], my[i]), (mx[i + 1], my[i + 1])], fill=(*rgb, 248), width=10)
                fd.ellipse([mx[i + 1] - 4, my[i + 1] - 4, mx[i + 1] + 4, my[i + 1] + 4], fill=(*rgb, 248))

        # Active head dot on main trajectory
        hx, hy, hz = project_one(data["traj_last"][cur_l], R, CX, CY, RADIUS)
        h_rgb = turbo_rgb(cur_l / 32.0)
        fd.ellipse([hx - 18, hy - 18, hx + 18, hy + 18], fill=(*h_rgb, 75))
        fd.ellipse([hx - 11, hy - 11, hx + 11, hy + 11], fill=(*h_rgb, 255), outline=(255, 255, 255, 255), width=4)

        # Cross-token KV-cache lifted arcs for all bridges with layer <= cur_l!
        active_bridge = None
        for br in data["bridges"]:
            bl = br["layer"]
            if bl > cur_l:
                continue
            is_firing = (bl == cur_l)
            if is_firing:
                active_bridge = br
            p_src = src_by_pos[br["src_pos"]]["traj"][bl]
            p_dst = data["traj_last"][bl]
            arc = lifted_arc(p_src, p_dst, lift=0.25 if br["is_hero"] else 0.16, n=24)
            ax, ay, az = project_pts(arc, R, CX, CY, RADIUS)
            rgb = hex_to_rgb(br["color"])
            if is_firing:
                lw = 11 if br["is_hero"] else 8
                al = 255
            elif br["is_hero"]:
                lw = 9
                al = 235
            else:
                lw = 4
                al = 145
            # Soft white halo for firing or hero arc
            if is_firing or br["is_hero"]:
                for i in range(len(arc) - 1):
                    fd.line([(ax[i], ay[i]), (ax[i + 1], ay[i + 1])], fill=(255, 255, 255, 180), width=lw + 5)
            for i in range(len(arc) - 1):
                fd.line([(ax[i], ay[i]), (ax[i + 1], ay[i + 1])], fill=(*rgb, al), width=lw)
            # Arrowhead at destination!
            draw_arrowhead(fd, (ax[-3], ay[-3]), (ax[-1], ay[-1]), (*rgb, min(255, al + 20)), head_len=24 if (is_firing or br["is_hero"]) else 16, head_w=17 if (is_firing or br["is_hero"]) else 12)
            # Glowing source KV-cache bead
            r_b = 12 if (is_firing or br["is_hero"]) else 7
            if is_firing or br["is_hero"]:
                fd.ellipse([ax[0] - r_b - 7, ay[0] - r_b - 7, ax[0] + r_b + 7, ay[0] + r_b + 7], fill=(*rgb, 65))
            fd.ellipse([ax[0] - r_b, ay[0] - r_b, ax[0] + r_b, ay[0] + r_b], fill=(*rgb, 255), outline=(255, 255, 255, 255), width=3)

        # Anchors + collision-free labels
        lbl_items = []
        for a in data["anchors"]:
            ax, ay, az = project_one(a["pos"], R, CX, CY, RADIUS)
            rgb = hex_to_rgb(a["color"])
            is_f = (az >= 0)
            rm = 16 if a["is_target"] else 11
            if a["is_target"]:
                fd.ellipse([ax - 24, ay - 24, ax + 24, ay + 24], fill=(*rgb, 45))
            draw_diamond(fd, ax, ay, rm, fill=(*rgb, 255 if is_f else 145), outline=(255, 255, 255, 255 if is_f else 170), w=3)
            fnt = f_anc_b if a["is_target"] else f_anc
            bb = fd.textbbox((0, 0), a["label"], font=fnt)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            dx, dy = ax - CX, ay - CY
            d = math.hypot(dx, dy) + 1e-6
            off = 24 if a["is_target"] else 18
            lx = ax + (dx / d) * off
            ly = ay + (dy / d) * off - 12
            if dx < -15:
                lx -= tw
            lbl_items.append({
                "prio": 0 if a["is_target"] else (1 if is_f else 2),
                "lx": lx, "ly": ly, "tw": tw, "th": th,
                "text": a["label"], "font": fnt,
                "color": (*rgb, 255 if is_f else 165), "pill_a": 235 if is_f else 165,
            })
        lbl_items.sort(key=lambda it: (it["prio"], it["ly"]))
        resolve_overlaps(lbl_items, min_gap=7.0)
        for it in reversed(lbl_items):
            draw_pill(fd, it["lx"], it["ly"], it["text"], it["font"], it["color"], bg=(255, 255, 255, it["pill_a"]), border=(226, 232, 240, it["pill_a"]), px=7, py=3)

        # Bottom live badge on left card
        if active_bridge is not None:
            blbl = active_bridge["label_zh"] if lang == "zh" else active_bridge["label_en"]
            b_txt = f"{blbl} (attn = {active_bridge['attn']:.2f})"
            b_col = active_bridge["color"]
        elif cur_l == 32:
            b_txt = (
                f"L32 终点：聚合三阶段跨 Token 线索 → P(' Berlin') = {data['p_berlin'][cur_l]*100:.1f}%"
                if lang == "zh" else
                f"L32 End: After 3-stage KV flow → P(' Berlin') = {data['p_berlin'][cur_l]*100:.1f}%"
            )
            b_col = "#dc2626"
        else:
            b_txt = (
                f"当前层 L{cur_l:02d} · P(' Berlin') = {data['p_berlin'][cur_l]*100:.1f}%"
                if lang == "zh" else
                f"Layer L{cur_l:02d} · P(' Berlin') = {data['p_berlin'][cur_l]*100:.1f}%"
            )
            b_col = "#1e40af"
        bb = fd.textbbox((0, 0), b_txt, font=f_sm)
        draw_pill(fd, CX - (bb[2] - bb[0]) * 0.5, cb - 34 * SS, b_txt, f_sm, (*hex_to_rgb(b_col), 255), border=(*hex_to_rgb(b_col), 175), px=12, py=5)

        img.alpha_composite(front_layer)

        # --- Render Right Panel: 3-Stage Cross-Token KV-Cache Timeline ---
        draw = ImageDraw.Draw(img)
        rcx = (rx0 + rx1) // 2
        r1 = draw.textbbox((0, 0), rt, font=f_pt)
        r2 = draw.textbbox((0, 0), rs, font=f_ps)
        draw.text((rcx - (r1[2] - r1[0]) // 2, 83 * SS), rt, font=f_pt, fill=(30, 41, 59, 255))
        draw.text((rcx - (r2[2] - r2[0]) // 2, 103 * SS), rs, font=f_ps, fill=(100, 116, 139, 255))

        # Plot box
        px0, py0, px1, py1 = rx0 + 48 * SS, 134 * SS, rx1 - 24 * SS, 356 * SS
        draw.rounded_rectangle([px0, py0, px1, py1], radius=8 * SS, fill=(255, 255, 255, 255), outline=(226, 232, 240, 255), width=2)

        # Horizontal gridlines + Y ticks
        y_max = 185.0
        for yv in (0, 50, 100, 150):
            yy = py1 - (yv / y_max) * (py1 - py0 - 14 * SS) - 4 * SS
            draw.line([(px0, yy), (px1, yy)], fill=(241, 245, 249, 255), width=2)
            draw.text((px0 - 30 * SS, yy - 6 * SS), f"{yv:3d}", font=f_tiny, fill=(100, 116, 139, 255))
        # X ticks
        for xv in (0, 8, 16, 24, 31):
            xx = px0 + (xv / 31.0) * (px1 - px0 - 12 * SS) + 6 * SS
            draw.line([(xx, py0), (xx, py1)], fill=(241, 245, 249, 255), width=2)
            draw.text((xx - 10 * SS, py1 + 5 * SS), f"L{xv}", font=f_tiny, fill=(100, 116, 139, 255))

        # Plot curves up to min(cur_l, 31)
        l_lim = min(cur_l, 31)
        for s in data["clue_sources"]:
            j = s["pos"]
            rgb = hex_to_rgb(s["color"])
            pts_c = []
            for l in range(l_lim + 1):
                xx = px0 + (l / 31.0) * (px1 - px0 - 12 * SS) + 6 * SS
                val = min(float(data["ov_norm_curve"][l, j]), y_max)
                yy = py1 - (val / y_max) * (py1 - py0 - 14 * SS) - 4 * SS
                pts_c.append((xx, yy))
            if len(pts_c) >= 2:
                draw.line(pts_c, fill=(*rgb, 235), width=5 if j == 16 else 3)
            if pts_c:
                ex, ey = pts_c[-1]
                draw.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(*rgb, 255))

        # Vertical progress cursor
        cur_x = px0 + (min(cur_l, 31) / 31.0) * (px1 - px0 - 12 * SS) + 6 * SS
        draw.line([(cur_x, py0 + 2), (cur_x, py1 - 2)], fill=(220, 38, 38, 175), width=3)

        # Peak callout on L26 Germany once reached
        if cur_l >= 26:
            x26 = px0 + (26 / 31.0) * (px1 - px0 - 12 * SS) + 6 * SS
            y26 = py1 - (min(float(data["ov_norm_curve"][26, 16]), y_max) / y_max) * (py1 - py0 - 14 * SS) - 4 * SS
            draw.ellipse([x26 - 8, y26 - 8, x26 + 8, y26 + 8], fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=2)
            draw_pill(draw, x26 - 165 * SS, y26 - 4 * SS, "L26H10 (attn 0.90)", f_tag, (220, 38, 38, 255), bg=(254, 242, 242, 245), border=(252, 165, 165, 255), px=6, py=2)

        # --- Lower Right: 3 Clean Stage Cards ---
        sy = 382 * SS
        for l0, l1, st_t, st_d, st_c in stages:
            is_act = (l0 <= cur_l <= l1)
            is_past = (cur_l > l1)
            rgb = hex_to_rgb(st_c)
            bg = (254, 242, 242, 255) if (is_act and st_c == "#dc2626") else ((245, 243, 255, 255) if (is_act and st_c == "#9338ec") else ((255, 251, 235, 255) if is_act else (248, 250, 252, 255)))
            bd = (*rgb, 255) if is_act else ((*rgb, 110) if is_past else (226, 232, 240, 255))
            draw.rounded_rectangle([rx0 + 18 * SS, sy, rx1 - 18 * SS, sy + 52 * SS], radius=9 * SS, fill=bg, outline=bd, width=3 if is_act else 2)
            draw.rounded_rectangle([rx0 + 24 * SS, sy + 9 * SS, rx0 + 29 * SS, sy + 43 * SS], radius=2 * SS, fill=(*rgb, 255 if (is_act or is_past) else 110))
            mark = "  ◀" if is_act else ("  ✓" if is_past else "")
            draw.text((rx0 + 38 * SS, sy + 8 * SS), st_t + mark, font=f_sm, fill=(*rgb, 255) if (is_act or is_past) else (148, 163, 184, 255))
            draw.text((rx0 + 38 * SS, sy + 29 * SS), st_d, font=f_sm_r, fill=(51, 65, 85, 255) if (is_act or is_past) else (148, 163, 184, 255))
            sy += 60 * SS

        out_img = img.convert("RGB").resize((W // SS, H // SS), Image.Resampling.LANCZOS)
        out_img.save(fdir / f"frame_{fi:03d}.png")

    gif_path = OUT_DIR / f"smollm2_kvflow_{lang}.gif"
    mp4_path = OUT_DIR / f"smollm2_kvflow_{lang}.mp4"
    palette_path = OUT_DIR / f"palette_kvflow_{lang}.png"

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
    print("Extracting SmolLM2-360M multi-token trajectories & KV-cache flow...")
    data = extract_kvflow_data()
    global OUT_DIR
    args = _parse_args()
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    langs = ("zh", "en") if args.lang == "both" else (args.lang,)
    for lang in langs:
        render_lang(data, lang)


if __name__ == "__main__":
    main()
