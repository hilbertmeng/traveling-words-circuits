"""Pure PyTorch forward tracer, hypersphere trajectory analyzer, cross-token KV-flow
extractor, head ablation, and exact RoPE-aware backward O -> V -> Q -> K attribution
for Llama / SmolLM2 Pre-RMSNorm Transformers.

Designed to work cleanly across transformers v4.40+ and v5.x on both CPU and GPU.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer

PRESET_CASES: dict[str, dict[str, Any]] = {
    "Capitals ICL (Germany -> Berlin)": {
        "prompt": "France: Paris\nJapan: Tokyo\nChina: Beijing\nSpain: Madrid\nGermany:",
        "target": " Berlin",
        "anchors": [" Berlin", " Paris", " Tokyo", " Beijing", " Madrid"],
        "foil": " Spain",
        "description": "In-context country-to-capital retrieval: SmolLM2-360M predicts ' Berlin' (85.6%) via late-layer attention heads (led by L26H10).",
    },
    "Capitals ICL (Italy -> Rome)": {
        "prompt": "France: Paris\nJapan: Tokyo\nGermany: Berlin\nSpain: Madrid\nItaly:",
        "target": " Rome",
        "anchors": [" Rome", " Paris", " Tokyo", " Berlin", " Madrid"],
        "foil": " Spain",
        "description": "Same ICL template swapped to Italy -> Rome (92.1%); compare how the model reuses the same factual-retrieval circuit.",
    },
    "Capitals ICL (Japan -> Tokyo)": {
        "prompt": "France: Paris\nGermany: Berlin\nSpain: Madrid\nItaly: Rome\nJapan:",
        "target": " Tokyo",
        "anchors": [" Tokyo", " Paris", " Berlin", " Madrid", " Rome"],
        "foil": " China",
        "description": "Same ICL template swapped to Japan -> Tokyo (97.2%); notice the sharp late-layer convergence onto the target anchor.",
    },
    "Zero-Shot Factual (Eiffel -> Paris)": {
        "prompt": "The Eiffel Tower is located in the city of",
        "target": " Paris",
        "anchors": [" Paris", " London", " Rome", " Berlin", " Madrid"],
        "foil": " London",
        "description": "Zero-shot parametric factual recall without few-shot examples (90.7%): compare FFN vs attention dominance against ICL.",
    },
    "Antonyms ICL (hot -> cold)": {
        "prompt": "up -> down\nbig -> small\nfast -> slow\nday -> night\nhot ->",
        "target": " cold",
        "anchors": [" cold", " down", " small", " slow", " night"],
        "foil": " warm",
        "description": "Few-shot relational antonym mapping on the unit hypersphere (96.1%): separating ' cold' from both prior answers and ' warm'.",
    },
    "IOI Circuit (Mary & John -> Mary)": {
        "prompt": "When Mary and John went to the store, John gave a drink to",
        "target": " Mary",
        "anchors": [" Mary", " John", " him", " her", " the"],
        "foil": " John",
        "description": "Classic Indirect Object Identification circuit (83.1%): suppressing the duplicated subject ' John' and copying ' Mary'.",
    },
    "Induction Copy (password -> falcon)": {
        "prompt": "The password for the red box is falcon. Remember, the password for the red box is",
        "target": " falcon",
        "anchors": [" falcon", " red", " box", " password", " the"],
        "foil": " red",
        "description": "Textbook induction-head pattern copy (84.4%): matching the repeated prefix to copy the novel token ' falcon' directly via KV cache.",
    },
    "Sequential Order (Days -> Friday)": {
        "prompt": "Monday, Tuesday, Wednesday, Thursday,",
        "target": " Friday",
        "anchors": [" Friday", " Saturday", " Thursday", " Monday", " Sunday"],
        "foil": " Thursday",
        "description": "Ordinal successor prediction (97.7%): advancing along the calendar sequence from Thursday to Friday.",
    },
}


def load_model_and_tokenizer(
    model_id: str = "HuggingFaceTB/SmolLM2-360M",
    device: str | None = None,
    dtype: torch.dtype | None = None,
):
    """Load a Llama/SmolLM2 model with eager attention so attention weights are always captured."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.float32  # Exact float32 keeps residual decomposition error < 1e-6 on CPU & GPU

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(device).eval()
    return model, tokenizer


def resolve_token_id(tokenizer, text: str) -> tuple[int, str]:
    """Encode text and return its first token ID + decoded surface form."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Could not tokenize non-empty token from {text!r}")
    return int(ids[0]), tokenizer.decode([ids[0]])


def rms_norm_apply(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * weight


def _get_rope_cos_sin(model, layer, x_ref: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Version-agnostic RoPE (cos, sin) lookup for transformers 4.35+ through 5.x."""
    import inspect

    device = x_ref.device
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, T]
    rot_mod = getattr(model.model, "rotary_emb", None) or getattr(layer.self_attn, "rotary_emb", None)
    if rot_mod is None:
        raise RuntimeError("Could not locate rotary_emb on model.model or layer.self_attn")
    params = list(inspect.signature(rot_mod.forward).parameters.keys())
    if "position_ids" in params:
        cos, sin = rot_mod(x_ref, position_ids=pos_ids)
        return (cos[0] if cos.ndim == 3 else cos).float(), (sin[0] if sin.ndim == 3 else sin).float()
    cos, sin = rot_mod(x_ref, seq_len=seq_len)
    return cos[:seq_len].float(), sin[:seq_len].float()


def _rope_vec(x_vec: torch.Tensor, pos_idx: int, cos_t: torch.Tensor, sin_t: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    d = x_vec.shape[-1]
    c = cos_t[pos_idx].to(x_vec.device, x_vec.dtype)
    s = sin_t[pos_idx].to(x_vec.device, x_vec.dtype)
    x1, x2 = x_vec[: d // 2], x_vec[d // 2 :]
    rot_half = torch.cat([x2, -x1], dim=-1) if inverse else torch.cat([-x2, x1], dim=-1)
    return x_vec * c + rot_half * s


@torch.no_grad()
def trace_forward(
    model,
    tokenizer,
    prompt: str,
    ablate_heads: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Run a single forward pass capturing exact residual stream, per-head writes,
    attention probabilities, Q/K/V projections, and pre-layer hidden states.
    """
    device = next(model.parameters()).device
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
    d_model = cfg.hidden_size
    d_head = getattr(cfg, "head_dim", d_model // n_heads)
    g_gqa = n_heads // n_kv_heads
    eps = getattr(cfg, "rms_norm_eps", 1e-5)

    ablate_set = set(ablate_heads or [])
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    T = int(enc["input_ids"].shape[1])

    cache: dict[str, Any] = {
        "prompt": prompt,
        "tokens": [tokenizer.decode([i]) for i in enc["input_ids"][0].tolist()],
        "input_ids": enc["input_ids"][0].detach().cpu(),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_model": d_model,
        "d_head": d_head,
        "g_gqa": g_gqa,
        "eps": eps,
        "h_emb": None,
        "h_pre": [None] * n_layers,
        "h_post_attn": [None] * n_layers,
        "h_post_ffn": [None] * n_layers,
        "attn_out": [None] * n_layers,
        "ffn_out": [None] * n_layers,
        "head_z": [None] * n_layers,
        "head_out": [None] * n_layers,
        "attn_probs": [None] * n_layers,
        "q_proj": [None] * n_layers,
        "k_proj": [None] * n_layers,
        "v_proj": [None] * n_layers,
    }
    handles = []

    handles.append(
        model.model.embed_tokens.register_forward_hook(
            lambda mod, inp, out: cache.__setitem__("h_emb", out[0].detach().float().clone())
        )
    )

    for l_idx, layer in enumerate(model.model.layers):
        def make_layer_pre(li):
            def hook(mod, inp):
                cache["h_pre"][li] = inp[0][0].detach().float().clone()
            return hook

        def make_qkv(li):
            def q_hook(mod, inp, out):
                cache["q_proj"][li] = out[0].detach().float().view(T, n_heads, d_head).clone()
            def k_hook(mod, inp, out):
                k = out[0].detach().float().view(T, n_kv_heads, d_head)
                cache["k_proj"][li] = k.repeat_interleave(g_gqa, dim=1).clone()
            def v_hook(mod, inp, out):
                v = out[0].detach().float().view(T, n_kv_heads, d_head)
                cache["v_proj"][li] = v.repeat_interleave(g_gqa, dim=1).clone()
            return q_hook, k_hook, v_hook

        def make_oproj_pre(li):
            def hook(mod, inp):
                z = inp[0]
                if any(a_l == li for a_l, _ in ablate_set):
                    z_mod = z.clone()
                    z_view = z_mod[0].view(T, n_heads, d_head)
                    for a_l, a_h in ablate_set:
                        if a_l == li and 0 <= a_h < n_heads:
                            z_view[:, a_h, :] = 0.0
                    cache["head_z"][li] = z_view.detach().float().clone()
                    return (z_mod,)
                cache["head_z"][li] = z[0].detach().float().view(T, n_heads, d_head).clone()
                return None
            return hook

        def make_attn_hook(li):
            def hook(mod, inp, out):
                attn_hidden = out[0][0].detach().float().clone()
                attn_w = out[1][0].detach().float().clone() if (len(out) > 1 and out[1] is not None) else None
                cache["attn_out"][li] = attn_hidden
                cache["attn_probs"][li] = attn_w
                W_o = mod.o_proj.weight.detach().float().view(d_model, n_heads, d_head)
                z_h = cache["head_z"][li]
                cache["head_out"][li] = torch.einsum("thd,ohd->tho", z_h, W_o)
            return hook

        def make_mlp_hook(li):
            def hook(mod, inp, out):
                cache["ffn_out"][li] = out[0].detach().float().clone()
            return hook

        def make_layer_hook(li):
            def hook(mod, inp, out):
                h_in = inp[0][0].detach().float().clone()
                h_out = (out[0] if isinstance(out, tuple) else out)[0].detach().float().clone()
                cache["h_post_attn"][li] = h_in + cache["attn_out"][li]
                cache["h_post_ffn"][li] = h_out
            return hook

        qh, kh, vh = make_qkv(l_idx)
        handles.append(layer.register_forward_pre_hook(make_layer_pre(l_idx)))
        handles.append(layer.self_attn.q_proj.register_forward_hook(qh))
        handles.append(layer.self_attn.k_proj.register_forward_hook(kh))
        handles.append(layer.self_attn.v_proj.register_forward_hook(vh))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_oproj_pre(l_idx)))
        handles.append(layer.self_attn.register_forward_hook(make_attn_hook(l_idx)))
        handles.append(layer.mlp.register_forward_hook(make_mlp_hook(l_idx)))
        handles.append(layer.register_forward_hook(make_layer_hook(l_idx)))

    try:
        out = model(**enc, output_attentions=True, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    cache["final_logits"] = out.logits[0].detach().float().clone()
    probs = torch.softmax(cache["final_logits"][-1], dim=-1)
    topv, topi = torch.topk(probs, 8)
    cache["top_preds"] = [
        {"token": tokenizer.decode([i]), "token_id": int(i), "prob": float(v)}
        for v, i in zip(topv.tolist(), topi.tolist())
    ]
    return cache


def _absorb_final_norm_unembed(model) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (W_U_eff, W_U_unit) where final RMSNorm scale gamma is absorbed into W_U."""
    W_U = model.get_output_embeddings().weight.detach().float()  # [V, D]
    gamma = model.model.norm.weight.detach().float()             # [D]
    W_U_eff = W_U * gamma.unsqueeze(0)
    W_U_unit = W_U_eff / (W_U_eff.norm(dim=-1, keepdim=True) + 1e-12)
    return W_U_eff, W_U_unit


@torch.no_grad()
def analyze_hypersphere_trajectory(
    model,
    tokenizer,
    trace: dict[str, Any],
    target_str: str | None = None,
    anchor_strs: list[str] | None = None,
    pos: int = -1,
) -> dict[str, Any]:
    """Project the residual stream trajectory (Emb -> L0.Attn -> L0.FFN -> ... -> L_last.FFN)
    onto the unit hypersphere S^{D-1}, then compute:
      1. Global 3D Spherical PCA projection
      2. Centered contrastive subspace projection span{u_c - mean(u_c)}
      3. Logit lens probabilities & geodesic angles to target and anchors.
    """
    n_layers = trace["n_layers"]
    eps = trace["eps"]
    gamma_final = model.model.norm.weight.detach().float()
    W_U = model.get_output_embeddings().weight.detach().float()
    W_U_eff, W_U_unit = _absorb_final_norm_unembed(model)

    if target_str:
        target_id, target_disp = resolve_token_id(tokenizer, target_str)
    else:
        target_id = trace["top_preds"][0]["token_id"]
        target_disp = trace["top_preds"][0]["token"]

    anchor_ids: list[int] = [target_id]
    anchor_labels: list[str] = [target_disp]
    raw_anchors = list(anchor_strs or [])
    if len(raw_anchors) < 4:
        for p in trace["top_preds"][:6]:
            raw_anchors.append(p["token"])
    for s in raw_anchors:
        try:
            aid, adisp = resolve_token_id(tokenizer, s)
            if aid not in anchor_ids:
                anchor_ids.append(aid)
                anchor_labels.append(adisp)
            if len(anchor_ids) >= 5:
                break
        except ValueError:
            continue

    # Collect all 2*L + 1 substeps at position `pos`
    states = [trace["h_emb"][pos]]
    labels = ["Emb"]
    for l in range(n_layers):
        states.append(trace["h_post_attn"][l][pos])
        labels.append(f"L{l:02d}.Attn")
        states.append(trace["h_post_ffn"][l][pos])
        labels.append(f"L{l:02d}.FFN")
    H_seq = torch.stack(states, dim=0)  # [S, D]

    # Exact RMSNorm-normalized states & Logit Lens (matching H_normed @ W_U.T == exact logits)
    H_normed = rms_norm_apply(H_seq, gamma_final, eps)
    Z_unit = H_normed / (H_normed.norm(dim=-1, keepdim=True) + 1e-12)  # [S, D]
    W_U_raw_unit = W_U / (W_U.norm(dim=-1, keepdim=True) + 1e-12)
    logits_seq = H_normed @ W_U.T
    probs_seq = torch.softmax(logits_seq, dim=-1)
    p_target = probs_seq[:, target_id].cpu().numpy()
    top1_ids = probs_seq.argmax(dim=-1).tolist()
    top1_tokens = [tokenizer.decode([i]) for i in top1_ids]

    # Full-space geodesic angle to target in the RMSNorm output space
    u_t = W_U_raw_unit[target_id]
    cos_full = (Z_unit @ u_t).clamp(-1.0, 1.0).cpu().numpy()
    deg_full = np.degrees(np.arccos(cos_full))

    # 1) Global 3D Spherical PCA
    Z_np = Z_unit.cpu().numpy()
    pca = PCA(n_components=3)
    traj_pca = pca.fit_transform(Z_np)
    traj_pca = traj_pca / (np.linalg.norm(traj_pca, axis=-1, keepdims=True) + 1e-12)
    evr_sum = float(pca.explained_variance_ratio_.sum() * 100.0)

    anchors_pca = []
    for aid, albl in zip(anchor_ids, anchor_labels):
        u = W_U_raw_unit[aid].cpu().numpy()
        p3 = pca.transform(u[None, :])[0]
        p3 = p3 / (np.linalg.norm(p3) + 1e-12)
        anchors_pca.append({"label": albl, "token_id": aid, "pos": p3, "is_target": aid == target_id})

    # 2) Centered Contrastive Subspace span{u_c - mean(u_c)}
    U_c = W_U[anchor_ids]  # [K, D]
    U_centered = U_c - U_c.mean(dim=0, keepdim=True)
    _, S_sv, Vh = torch.linalg.svd(U_centered, full_matrices=False)
    rank = max(1, int((S_sv > 1e-5).sum().item()))
    Q_full = Vh[:rank]
    Q3 = Vh[: min(3, Vh.shape[0])]
    if Q3.shape[0] < 3:
        pad = torch.zeros((3 - Q3.shape[0], Q3.shape[1]), device=Q3.device, dtype=Q3.dtype)
        Q3 = torch.cat([Q3, pad], dim=0)

    U_full_unit = U_centered @ Q_full.T
    U_full_unit = U_full_unit / (U_full_unit.norm(dim=-1, keepdim=True) + 1e-12)
    H_full_unit = H_normed @ Q_full.T
    H_full_unit = H_full_unit / (H_full_unit.norm(dim=-1, keepdim=True) + 1e-12)
    deg_c_target = np.degrees(np.arccos((H_full_unit @ U_full_unit[0]).clamp(-1.0, 1.0).cpu().numpy()))

    U_3d = (U_centered @ Q3.T)
    U_3d = (U_3d / (U_3d.norm(dim=-1, keepdim=True) + 1e-12)).cpu().numpy()
    traj_c_raw = (H_normed @ Q3.T).cpu().numpy()
    traj_c = traj_c_raw / (np.linalg.norm(traj_c_raw, axis=-1, keepdims=True) + 1e-12)
    z_flip = bool(U_3d[0, 2] < 0)
    if z_flip:
        U_3d[:, 2] *= -1.0
        traj_c[:, 2] *= -1.0

    anchors_c = []
    other_angles = []
    for idx_a, (aid, albl) in enumerate(zip(anchor_ids, anchor_labels)):
        ang_end = float(np.degrees(np.arccos((H_full_unit[-1] @ U_full_unit[idx_a]).clamp(-1.0, 1.0).item())))
        if aid != target_id:
            other_angles.append(ang_end)
        anchors_c.append({
            "label": albl,
            "token_id": aid,
            "pos": U_3d[idx_a],
            "is_target": aid == target_id,
            "final_angle_deg": ang_end,
        })

    return {
        "labels": labels,
        "target_id": target_id,
        "target_label": target_disp,
        "anchor_ids": anchor_ids,
        "anchor_labels": anchor_labels,
        "p_target": p_target,
        "top1_tokens": top1_tokens,
        "deg_full": deg_full,
        "deg_contrast": deg_c_target,
        "other_contrast_min": min(other_angles) if other_angles else 0.0,
        "other_contrast_max": max(other_angles) if other_angles else 0.0,
        "pca": pca,
        "Q3": Q3.detach().cpu(),
        "contrast_z_flip": z_flip,
        "evr_sum": evr_sum,
        "traj_pca": traj_pca,
        "anchors_pca": anchors_pca,
        "traj_contrast": traj_c,
        "anchors_contrast": anchors_c,
    }


@torch.no_grad()
def compute_kv_flow(
    model,
    trace: dict[str, Any],
    traj_data: dict[str, Any],
    top_k_sources: int = 6,
    top_k_bridges: int = 8,
) -> dict[str, Any]:
    """Compute per-source-token OV injection curves into the final token and extract
    the strongest cross-token KV-cache bridges in the 3D PCA sphere.
    """
    n_layers = trace["n_layers"]
    n_heads = trace["n_heads"]
    d_model = trace["d_model"]
    d_head = trace["d_head"]
    T = len(trace["tokens"])
    pca = traj_data["pca"]

    ov_norm_curve = np.zeros((n_layers, T), dtype=np.float64)
    bridge_candidates = []

    for l in range(n_layers):
        W_o = model.model.layers[l].self_attn.o_proj.weight.detach().float().view(d_model, n_heads, d_head)
        v = trace["v_proj"][l]       # [T, H, d]
        att = trace["attn_probs"][l][:, -1, :]  # [H, T]
        ov = torch.einsum("thd,ohd->tho", v, W_o)  # [T, H, D]
        w_ov = att.unsqueeze(-1) * ov.permute(1, 0, 2)  # [H, T, D]
        w_norms = w_ov.norm(dim=-1)  # [H, T]
        ov_norm_curve[l] = w_norms.sum(dim=0).cpu().numpy()

        # Track top individual head -> source token KV writes (exclude BOS=0 and self=T-1)
        for h in range(n_heads):
            for j in range(1, max(1, T - 1)):
                score = float(w_norms[h, j].item())
                attn_val = float(att[h, j].item())
                if attn_val >= 0.15 and score > 0:
                    bridge_candidates.append({
                        "layer": l,
                        "head": h,
                        "src_pos": j,
                        "src_token": trace["tokens"][j],
                        "attn": attn_val,
                        "ov_norm": score,
                    })

    # Choose top-K most influential non-BOS, non-self source tokens
    if T > 2:
        total_by_pos = ov_norm_curve[:, 1 : T - 1].sum(axis=0)
        top_rel = np.argsort(total_by_pos)[::-1][:top_k_sources]
        top_positions = sorted([int(i + 1) for i in top_rel])
    else:
        top_positions = [0]

    gamma_final = model.model.norm.weight.detach().float()
    eps = trace["eps"]
    Q3 = traj_data["Q3"].to(gamma_final.device, gamma_final.dtype)
    z_flip = bool(traj_data.get("contrast_z_flip", False))

    def proj_tok_traj_both(pos_idx: int) -> tuple[np.ndarray, np.ndarray]:
        seq = [trace["h_emb"][pos_idx]] + [trace["h_post_ffn"][l][pos_idx] for l in range(n_layers)]
        H_t = rms_norm_apply(torch.stack(seq, dim=0), gamma_final, eps)
        Z_t = (H_t / (H_t.norm(dim=-1, keepdim=True) + 1e-12)).cpu().numpy()
        P_pca = pca.transform(Z_t)
        P_pca = P_pca / (np.linalg.norm(P_pca, axis=-1, keepdims=True) + 1e-12)
        P_con = (H_t @ Q3.T).cpu().numpy()
        P_con = P_con / (np.linalg.norm(P_con, axis=-1, keepdims=True) + 1e-12)
        if z_flip:
            P_con[:, 2] *= -1.0
        return P_pca, P_con

    traj_last, traj_last_contrast = proj_tok_traj_both(T - 1)
    sources = []
    for p in top_positions:
        tp_pca, tp_con = proj_tok_traj_both(p)
        sources.append({
            "pos": p,
            "token": trace["tokens"][p],
            "traj": tp_pca,
            "traj_contrast": tp_con,
            "curve": ov_norm_curve[:, p],
            "total_flow": float(ov_norm_curve[:, p].sum()),
        })

    # Pick strongest bridges coming from top_positions (dedup by layer)
    bridge_candidates.sort(key=lambda b: b["ov_norm"], reverse=True)
    bridges = []
    seen_l = set()
    for b in bridge_candidates:
        if b["src_pos"] in top_positions and b["layer"] not in seen_l:
            bridges.append(b)
            seen_l.add(b["layer"])
        if len(bridges) >= top_k_bridges:
            break
    bridges.sort(key=lambda b: b["layer"])

    return {
        "traj_last": traj_last,
        "traj_last_contrast": traj_last_contrast,
        "sources": sources,
        "bridges": bridges,
        "ov_norm_curve": ov_norm_curve,
    }


@torch.no_grad()
def rank_attention_heads(
    model,
    trace: dict[str, Any],
    target_id: int,
    foil_ids: list[int] | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Rank all (layer, head) pairs by exact direct logit contribution to target (or target - foil)."""
    n_layers = trace["n_layers"]
    n_heads = trace["n_heads"]
    eps = trace["eps"]
    gamma_final = model.model.norm.weight.detach().float()
    W_U = model.get_output_embeddings().weight.detach().float()

    h_final = trace["h_post_ffn"][-1][-1]
    final_rms = torch.sqrt(h_final.pow(2).mean() + eps)
    if foil_ids:
        u_dir = ((W_U[target_id] - W_U[foil_ids].mean(dim=0)) * gamma_final) / final_rms
    else:
        u_dir = (W_U[target_id] * gamma_final) / final_rms

    rows = []
    T = len(trace["tokens"])
    for l in range(n_layers):
        ho = trace["head_out"][l][-1]  # [H, D]
        contribs = (ho @ u_dir).cpu().tolist()
        att = trace["attn_probs"][l][:, -1, :]  # [H, T]
        for h in range(n_heads):
            # Dominant non-BOS attended token
            if T > 1:
                src_pos = int(att[h, 1:].argmax().item()) + 1
            else:
                src_pos = 0
            rows.append({
                "layer": l,
                "head": h,
                "label": f"L{l:02d}H{h:02d}",
                "delta_logit": float(contribs[h]),
                "top_src_pos": src_pos,
                "top_src_token": trace["tokens"][src_pos],
                "top_src_attn": float(att[h, src_pos].item()),
            })
    rows.sort(key=lambda r: r["delta_logit"], reverse=True)
    return rows[:top_k]


@torch.no_grad()
def backward_ovqk_attribution(
    model,
    tokenizer,
    trace: dict[str, Any],
    target_id: int,
    foil_ids: list[int] | None = None,
    focus_layer: int | None = None,
    focus_head: int | None = None,
    src_pos: int | None = None,
    foil_pos: int | None = None,
) -> dict[str, Any]:
    """Perform exact linear backward O -> V -> Q -> K attribution (with exact inverse RoPE)
    for any prompt and any chosen (focus_layer, focus_head, src_pos).
    If focus_layer/focus_head/src_pos are None, automatically picks the top O-attributed head
    and its highest-attended non-BOS source token!
    """
    n_layers = trace["n_layers"]
    n_heads = trace["n_heads"]
    n_kv_heads = trace["n_kv_heads"]
    d_model = trace["d_model"]
    d_head = trace["d_head"]
    g_gqa = trace["g_gqa"]
    eps = trace["eps"]
    T = len(trace["tokens"])
    q_pos = T - 1

    gamma_final = model.model.norm.weight.detach().float()
    W_U = model.get_output_embeddings().weight.detach().float()
    h_final = trace["h_post_ffn"][-1][q_pos]
    final_rms = torch.sqrt(h_final.pow(2).mean() + eps)

    if foil_ids:
        u_logit = ((W_U[target_id] - W_U[foil_ids].mean(dim=0)) * gamma_final) / final_rms
    else:
        u_logit = (W_U[target_id] * gamma_final) / final_rms

    # 1) O-attribution: exact per-layer Attn vs FFN direct logit contribution
    o_emb = float(torch.dot(trace["h_emb"][q_pos], u_logit).item())
    o_attn = [float(torch.dot(trace["attn_out"][l][q_pos], u_logit).item()) for l in range(n_layers)]
    o_ffn = [float(torch.dot(trace["ffn_out"][l][q_pos], u_logit).item()) for l in range(n_layers)]
    o_cum = (np.cumsum([a + f for a, f in zip(o_attn, o_ffn)]) + o_emb).tolist()

    top_heads = rank_attention_heads(model, trace, target_id, foil_ids=foil_ids, top_k=10)
    if focus_layer is None or focus_head is None:
        focus_layer = top_heads[0]["layer"]
        focus_head = top_heads[0]["head"]
    att_row = trace["attn_probs"][focus_layer][focus_head, q_pos]  # [T]
    if src_pos is None:
        src_pos = int(att_row[1:].argmax().item()) + 1 if T > 1 else 0

    lay = model.model.layers[focus_layer]
    kv_h = focus_head // g_gqa
    Wo_h = lay.self_attn.o_proj.weight.detach().float().view(d_model, n_heads, d_head)[:, focus_head, :]
    Wv_h = lay.self_attn.v_proj.weight.detach().float().view(n_kv_heads, d_head, d_model)[kv_h]
    Wq_h = lay.self_attn.q_proj.weight.detach().float().view(n_heads, d_head, d_model)[focus_head]
    Wk_h = lay.self_attn.k_proj.weight.detach().float().view(n_kv_heads, d_head, d_model)[kv_h]
    g_in = lay.input_layernorm.weight.detach().float()

    # Exact RoPE cos/sin for all positions 0..T-1
    cos_t, sin_t = _get_rope_cos_sin(model, lay, trace["h_pre"][focus_layer].unsqueeze(0), T)

    # 2) V-attribution: upstream sublayers on src_pos feeding through W_O @ W_V into u_logit
    h_src_pre = trace["h_pre"][focus_layer][src_pos]
    rms_src = torch.sqrt(h_src_pre.pow(2).mean() + eps)
    v_dir = att_row[src_pos] * ((g_in / rms_src) * (Wv_h.T @ (Wo_h.T @ u_logit)))
    v_rows = [{"sublayer": "Emb", "score": float(torch.dot(trace["h_emb"][src_pos], v_dir).item()), "kind": "Emb"}]
    for m in range(focus_layer):
        v_rows.append({"sublayer": f"L{m:02d}.Attn", "score": float(torch.dot(trace["attn_out"][m][src_pos], v_dir).item()), "kind": "Attn"})
        v_rows.append({"sublayer": f"L{m:02d}.FFN", "score": float(torch.dot(trace["ffn_out"][m][src_pos], v_dir).item()), "kind": "FFN"})
    v_rows.sort(key=lambda r: r["score"], reverse=True)

    # 3) Q-attribution: upstream sublayers on q_pos driving QK score(src_pos) - mean(other tokens)
    q_rot = _rope_vec(trace["q_proj"][focus_layer][q_pos, focus_head], q_pos, cos_t, sin_t, inverse=False)
    k_all_rot = torch.stack(
        [_rope_vec(trace["k_proj"][focus_layer][j, focus_head], j, cos_t, sin_t, inverse=False) for j in range(T)],
        dim=0,
    )
    other_idx = [j for j in range(T) if j != src_pos]
    k_diff = k_all_rot[src_pos] - (k_all_rot[other_idx].mean(dim=0) if other_idx else 0.0)
    k_diff_foil = (k_all_rot[src_pos] - k_all_rot[foil_pos]) if (foil_pos is not None and 0 <= foil_pos < T and foil_pos != src_pos) else None

    h_q_pre = trace["h_pre"][focus_layer][q_pos]
    rms_q = torch.sqrt(h_q_pre.pow(2).mean() + eps)
    q_dir = (g_in / rms_q) * (Wq_h.T @ _rope_vec(k_diff, q_pos, cos_t, sin_t, inverse=True)) / math.sqrt(d_head)
    q_dir_foil = (
        (g_in / rms_q) * (Wq_h.T @ _rope_vec(k_diff_foil, q_pos, cos_t, sin_t, inverse=True)) / math.sqrt(d_head)
        if k_diff_foil is not None else None
    )

    q_rows = [{
        "sublayer": "Emb",
        "score": float(torch.dot(trace["h_emb"][q_pos], q_dir).item()),
        "score_foil": float(torch.dot(trace["h_emb"][q_pos], q_dir_foil).item()) if q_dir_foil is not None else None,
        "kind": "Emb",
    }]
    for m in range(focus_layer):
        for kind, vec in [("Attn", trace["attn_out"][m][q_pos]), ("FFN", trace["ffn_out"][m][q_pos])]:
            q_rows.append({
                "sublayer": f"L{m:02d}.{kind}",
                "score": float(torch.dot(vec, q_dir).item()),
                "score_foil": float(torch.dot(vec, q_dir_foil).item()) if q_dir_foil is not None else None,
                "kind": kind,
            })
    q_rows.sort(key=lambda r: r["score"], reverse=True)

    # 4) K-attribution: upstream sublayers on src_pos driving QK score(q_pos -> src_pos)
    k_dir = (g_in / rms_src) * (Wk_h.T @ _rope_vec(q_rot, src_pos, cos_t, sin_t, inverse=True)) / math.sqrt(d_head)
    k_rows = [{"sublayer": "Emb", "score": float(torch.dot(trace["h_emb"][src_pos], k_dir).item()), "kind": "Emb"}]
    for m in range(focus_layer):
        k_rows.append({"sublayer": f"L{m:02d}.Attn", "score": float(torch.dot(trace["attn_out"][m][src_pos], k_dir).item()), "kind": "Attn"})
        k_rows.append({"sublayer": f"L{m:02d}.FFN", "score": float(torch.dot(trace["ffn_out"][m][src_pos], k_dir).item()), "kind": "FFN"})
    k_rows.sort(key=lambda r: r["score"], reverse=True)

    return {
        "focus_layer": focus_layer,
        "focus_head": focus_head,
        "focus_head_label": f"L{focus_layer:02d}H{focus_head:02d}",
        "q_pos": q_pos,
        "q_token": trace["tokens"][q_pos],
        "src_pos": src_pos,
        "src_token": trace["tokens"][src_pos],
        "src_attn": float(att_row[src_pos].item()),
        "top_heads": top_heads,
        "o_attn": o_attn,
        "o_ffn": o_ffn,
        "o_cum": o_cum,
        "v_upstream": v_rows,
        "q_upstream": q_rows,
        "k_upstream": k_rows,
    }
