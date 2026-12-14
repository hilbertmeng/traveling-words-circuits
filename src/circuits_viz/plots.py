"""Interactive Plotly visualizers for Traveling Words hypersphere trajectories,
cross-token KV-cache flow, Logit Lens, and backward O -> V -> Q -> K attribution.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PALETTE_SOURCES = ["#2563eb", "#9338ec", "#0d9488", "#d97706", "#e63946"]
PALETTE_ANCHORS = ["#e63946", "#2563eb", "#0d9488", "#9338ec", "#d97706"]


def _sphere_surface(radius: float = 0.99, opacity: float = 0.28) -> go.Surface:
    """Translucent glassy unit sphere with soft glacial sky-blue tint and Fresnel rim shading."""
    u = np.linspace(0, 2 * np.pi, 56)
    v = np.linspace(0, np.pi, 36)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return go.Surface(
        x=x, y=y, z=z,
        surfacecolor=z,
        colorscale=[
            [0.00, "#93c5fd"],
            [0.35, "#bfdbfe"],
            [0.72, "#dbeafe"],
            [1.00, "#f0f9ff"],
        ],
        showscale=False,
        opacity=opacity,
        hoverinfo="skip",
        lighting=dict(ambient=0.58, diffuse=0.68, specular=0.48, roughness=0.32, fresnel=0.58),
        lightposition=dict(x=2.2, y=1.8, z=2.8),
        contours=dict(
            x=dict(show=False),
            y=dict(show=False),
            z=dict(show=False),
        ),
    )


def _wireframe_traces(radius: float = 1.002) -> list[go.Scatter3d]:
    xs, ys, zs = [], [], []
    t = np.linspace(0, 2 * np.pi, 96)
    for lat in (-60, -30, 30, 60):
        rl = np.radians(lat)
        xs.extend((radius * np.cos(rl) * np.cos(t)).tolist() + [None])
        ys.extend((radius * np.cos(rl) * np.sin(t)).tolist() + [None])
        zs.extend((radius * np.full_like(t, np.sin(rl))).tolist() + [None])
    p = np.linspace(-np.pi / 2, np.pi / 2, 64)
    for lon in range(0, 180, 30):
        rl = np.radians(lon)
        xs.extend((radius * np.cos(p) * np.cos(rl)).tolist() + [None])
        ys.extend((radius * np.cos(p) * np.sin(rl)).tolist() + [None])
        zs.extend((radius * np.sin(p)).tolist() + [None])
    eq_x = (radius * np.cos(t)).tolist()
    eq_y = (radius * np.sin(t)).tolist()
    eq_z = np.zeros_like(t).tolist()
    return [
        go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines",
            line=dict(color="rgba(59,130,246,0.22)", width=1.15),
            hoverinfo="skip", showlegend=False,
        ),
        go.Scatter3d(
            x=eq_x, y=eq_y, z=eq_z, mode="lines",
            line=dict(color="rgba(37,99,235,0.34)", width=1.8),
            hoverinfo="skip", showlegend=False,
        ),
    ]


def _lifted_arc(p0: np.ndarray, p1: np.ndarray, lift: float = 0.22, n: int = 24) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n)[:, None]
    v = (1.0 - ts) * p0[None, :] + ts * p1[None, :]
    v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
    r = 1.0 + lift * np.sin(np.pi * ts)
    return v * r


def _scene_layout() -> dict[str, Any]:
    ax = dict(visible=False, range=[-1.28, 1.28])
    return dict(
        xaxis=ax, yaxis=ax, zaxis=ax,
        aspectmode="cube",
        bgcolor="white",
        camera=dict(eye=dict(x=1.45, y=1.35, z=0.85)),
    )


def plot_dual_hypersphere(traj_data: dict[str, Any], ablated_traj: dict[str, Any] | None = None) -> go.Figure:
    """Side-by-side 3D translucent hyperspheres:
      Left:  Global 3D Spherical PCA
      Right: Centered Contrastive Subspace span{u_c - mean(u_c)}
    Optionally overlays an ablated trajectory (dashed gray) for causal comparison!
    """
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"Global PCA Subspace (EVR {traj_data['evr_sum']:.1f}%)",
            f"Centered Contrastive Subspace (Final θ={traj_data['deg_contrast'][-1]:.1f}° to {traj_data['target_label']!r})",
        ),
        horizontal_spacing=0.04,
    )

    labels = traj_data["labels"]
    p_t = traj_data["p_target"]
    step_vals = np.linspace(0, 1, len(labels))

    for col_idx, (traj_key, anc_key) in enumerate([("traj_pca", "anchors_pca"), ("traj_contrast", "anchors_contrast")], start=1):
        fig.add_trace(_sphere_surface(), row=1, col=col_idx)
        for wf in _wireframe_traces():
            fig.add_trace(wf, row=1, col=col_idx)

        pts = traj_data[traj_key]
        hover = [
            f"<b>{lbl}</b><br>P({traj_data['target_label']!r}) = {pr*100:.1f}%<br>Top-1: {t1!r}"
            for lbl, pr, t1 in zip(labels, p_t, traj_data["top1_tokens"])
        ]
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="lines+markers",
                line=dict(color=step_vals, colorscale="Turbo", width=6),
                marker=dict(size=3.2, color=step_vals, colorscale="Turbo",
                            colorbar=dict(title="Depth", tickvals=[0, 0.5, 1], ticktext=["Emb", "Mid", "Final"], len=0.6) if col_idx == 2 else None,
                            showscale=(col_idx == 2)),
                text=hover, hovertemplate="%{text}<extra></extra>",
                name="Residual Trajectory",
                showlegend=(col_idx == 1),
            ),
            row=1, col=col_idx,
        )

        # Start & End markers
        fig.add_trace(
            go.Scatter3d(
                x=[pts[0, 0]], y=[pts[0, 1]], z=[pts[0, 2]],
                mode="markers+text", text=["Emb"], textposition="top center",
                marker=dict(size=6, color="#1e293b", symbol="square"),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=col_idx,
        )
        fig.add_trace(
            go.Scatter3d(
                x=[pts[-1, 0]], y=[pts[-1, 1]], z=[pts[-1, 2]],
                mode="markers+text", text=["End"], textposition="bottom center",
                marker=dict(size=7, color="#dc2626", line=dict(color="white", width=2)),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=col_idx,
        )

        # Optional ablated trajectory overlay
        if ablated_traj is not None:
            apts = ablated_traj[traj_key]
            fig.add_trace(
                go.Scatter3d(
                    x=apts[:, 0], y=apts[:, 1], z=apts[:, 2],
                    mode="lines",
                    line=dict(color="#64748b", width=4, dash="dash"),
                    name="Ablated Trajectory",
                    showlegend=(col_idx == 1),
                ),
                row=1, col=col_idx,
            )

        # Anchor tokens on the sphere
        for ai, a in enumerate(traj_data[anc_key]):
            col = PALETTE_ANCHORS[ai % len(PALETTE_ANCHORS)]
            p = a["pos"]
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, p[0]], y=[0.0, p[1]], z=[0.0, p[2]],
                    mode="lines", line=dict(color=col, width=2, dash="dot"),
                    opacity=0.45, showlegend=False, hoverinfo="skip",
                ),
                row=1, col=col_idx,
            )
            fig.add_trace(
                go.Scatter3d(
                    x=[p[0]], y=[p[1]], z=[p[2]],
                    mode="markers+text",
                    text=[a["label"].strip() or a["label"]],
                    textposition="top center",
                    textfont=dict(size=13 if a["is_target"] else 11, color=col),
                    marker=dict(size=9 if a["is_target"] else 6, color=col, symbol="diamond", line=dict(color="white", width=1.5)),
                    showlegend=False,
                    hovertemplate=f"<b>Anchor {a['label']!r}</b><extra></extra>",
                ),
                row=1, col=col_idx,
            )

    fig.update_annotations(font_size=13.5)
    fig.update_layout(
        scene=_scene_layout(),
        scene2=_scene_layout(),
        height=600,
        margin=dict(l=10, r=68, t=56, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
    )
    return fig


def plot_kv_flow_sphere_and_curves(traj_data: dict[str, Any], kv_data: dict[str, Any]) -> go.Figure:
    """Left: 3D PCA sphere with multi-token trajectories + lifted cross-token KV arcs.
    Right: Per-layer OV write norm curves ||w_OV|| from top source tokens into the final token.
    """
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=[0.54, 0.46],
        subplot_titles=(
            "Multi-Token Sphere Trajectories & Cross-Token KV Arcs",
            "Per-Layer Cross-Token OV Injection Norm ||w_OV||",
        ),
        horizontal_spacing=0.06,
    )

    fig.add_trace(_sphere_surface(), row=1, col=1)
    for wf in _wireframe_traces():
        fig.add_trace(wf, row=1, col=1)

    # Main final-token trajectory
    ml = kv_data["traj_last"]
    svals = np.linspace(0, 1, len(ml))
    fig.add_trace(
        go.Scatter3d(
            x=ml[:, 0], y=ml[:, 1], z=ml[:, 2],
            mode="lines", line=dict(color=svals, colorscale="Turbo", width=7),
            name="Final Token Trajectory",
        ),
        row=1, col=1,
    )

    # Source trajectories & right-side curves
    src_color = {}
    layers_x = list(range(kv_data["ov_norm_curve"].shape[0]))
    for idx, src in enumerate(kv_data["sources"]):
        col = PALETTE_SOURCES[idx % len(PALETTE_SOURCES)]
        src_color[src["pos"]] = col
        sp = src["traj"]
        lbl = f"pos {src['pos']}: {src['token']!r}"
        fig.add_trace(
            go.Scatter3d(
                x=sp[:, 0], y=sp[:, 1], z=sp[:, 2],
                mode="lines", line=dict(color=col, width=3), opacity=0.65,
                name=lbl, legendgroup=lbl,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=layers_x, y=src["curve"],
                mode="lines+markers", marker=dict(size=4),
                line=dict(color=col, width=2.4),
                name=lbl, legendgroup=lbl, showlegend=False,
            ),
            row=1, col=2,
        )

    # Lifted cross-token KV-cache arcs
    src_by_pos = {s["pos"]: s for s in kv_data["sources"]}
    for bi, br in enumerate(kv_data["bridges"]):
        l = br["layer"]
        col = src_color.get(br["src_pos"], "#dc2626")
        arc = _lifted_arc(src_by_pos[br["src_pos"]]["traj"][l], ml[l], lift=0.22)
        fig.add_trace(
            go.Scatter3d(
                x=arc[:, 0], y=arc[:, 1], z=arc[:, 2],
                mode="lines", line=dict(color=col, width=5 if bi == len(kv_data["bridges"]) - 1 else 3.5),
                name=f"L{l:02d}H{br['head']:02d} <- {br['src_token']!r} (attn={br['attn']:.2f})",
                showlegend=False,
                hovertemplate=f"<b>L{l:02d}H{br['head']:02d}</b><br>From pos {br['src_pos']} ({br['src_token']!r})<br>attn={br['attn']:.2f}, ||w_OV||={br['ov_norm']:.1f}<extra></extra>",
            ),
            row=1, col=1,
        )

    # Target anchor on left sphere
    ta = traj_data["anchors_pca"][0]
    fig.add_trace(
        go.Scatter3d(
            x=[ta["pos"][0]], y=[ta["pos"][1]], z=[ta["pos"][2]],
            mode="markers+text", text=[ta["label"].strip() or ta["label"]],
            textposition="top center", textfont=dict(size=13, color="#e63946"),
            marker=dict(size=9, color="#e63946", symbol="diamond", line=dict(color="white", width=1.5)),
            showlegend=False,
        ),
        row=1, col=1,
    )

    fig.update_xaxes(title_text="Layer", row=1, col=2)
    fig.update_yaxes(title_text="OV Write Norm ||w_OV||", row=1, col=2)
    fig.update_annotations(font_size=13.5)
    fig.update_layout(
        scene=_scene_layout(),
        height=575,
        margin=dict(l=10, r=24, t=56, b=80),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="center", x=0.5),
    )
    return fig


def plot_backward_ovqk(attr: dict[str, Any]) -> go.Figure:
    """4-panel backward attribution breakdown:
      1. O-Attribution: per-layer Attn vs FFN exact direct logit delta + cumulative curve
      2. V-Attribution: upstream sublayers on src_pos feeding focus head's OV write
      3. Q-Attribution: upstream sublayers on final token driving Query toward src_pos
      4. K-Attribution: upstream sublayers on src_pos driving Key match with Query
    """
    n_layers = len(attr["o_attn"])
    layers = list(range(n_layers))
    hl = attr["focus_head_label"]
    src_short = f"[{attr['src_pos']}] {attr['src_token']!r} (attn={attr['src_attn']:.2f})"

    fig = make_subplots(
        rows=2, cols=2,
        vertical_spacing=0.25,
        horizontal_spacing=0.11,
        subplot_titles=(
            f"1. O-Attribution (Final {attr['q_token']!r}): Attn vs FFN Δlogit",
            f"2. V-Attribution ({hl} ← {src_short})",
            f"3. Q-Attribution ({hl} @ Final {attr['q_token']!r}): Why Attend?",
            f"4. K-Attribution ({hl} @ {src_short}): Why Match?",
        ),
    )

    # Panel 1: O-attribution
    fig.add_trace(go.Bar(x=layers, y=attr["o_attn"], name="Attn Δlogit", marker_color="#10b981"), row=1, col=1)
    fig.add_trace(go.Bar(x=layers, y=attr["o_ffn"], name="FFN Δlogit", marker_color="#f59e0b"), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=layers, y=attr["o_cum"], mode="lines+markers", name="Cumulative",
                   line=dict(color="#1e293b", width=2), marker=dict(size=4)),
        row=1, col=1,
    )

    # Panel 2: V-attribution (Top 10)
    top_v = attr["v_upstream"][:10]
    fig.add_trace(
        go.Bar(
            x=[r["sublayer"] for r in top_v],
            y=[r["score"] for r in top_v],
            marker_color=["#f59e0b" if r["kind"] == "FFN" else ("#10b981" if r["kind"] == "Attn" else "#64748b") for r in top_v],
            showlegend=False,
        ),
        row=1, col=2,
    )

    # Panel 3: Q-attribution (Top 10)
    top_q = attr["q_upstream"][:10]
    fig.add_trace(
        go.Bar(
            x=[r["sublayer"] for r in top_q],
            y=[r["score"] for r in top_q],
            marker_color="#8b5cf6",
            name="Q vs all tokens",
            showlegend=False,
        ),
        row=2, col=1,
    )

    # Panel 4: K-attribution (Top 10)
    top_k = attr["k_upstream"][:10]
    fig.add_trace(
        go.Bar(
            x=[r["sublayer"] for r in top_k],
            y=[r["score"] for r in top_k],
            marker_color="#0d9488",
            name="K match score",
            showlegend=False,
        ),
        row=2, col=2,
    )

    fig.update_xaxes(title_text="Layer", row=1, col=1)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=10.5), row=1, col=2)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=10.5), row=2, col=1)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=10.5), row=2, col=2)
    fig.update_yaxes(title_text="Δlogit", row=1, col=1)
    fig.update_yaxes(title_text="Δlogit via OV", row=1, col=2)
    fig.update_yaxes(title_text="ΔQK score", row=2, col=1)
    fig.update_yaxes(title_text="QK score", row=2, col=2)
    fig.update_annotations(font_size=13)
    fig.update_layout(
        height=760,
        barmode="group",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=55, r=24, t=58, b=106),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
    )
    return fig


def plot_logit_lens(traj_data: dict[str, Any], ablated_traj: dict[str, Any] | None = None) -> go.Figure:
    """Layer-by-layer Logit Lens probability & geodesic angle curves."""
    xs = list(range(len(traj_data["labels"])))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=xs, y=traj_data["p_target"] * 100.0,
            mode="lines+markers", name=f"P({traj_data['target_label']!r}) %",
            line=dict(color="#e63946", width=2.8), marker=dict(size=4),
            text=traj_data["labels"],
            hovertemplate="<b>%{text}</b><br>P = %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    if ablated_traj is not None:
        fig.add_trace(
            go.Scatter(
                x=xs, y=ablated_traj["p_target"] * 100.0,
                mode="lines", name="Ablated P(target) %",
                line=dict(color="#64748b", width=2.4, dash="dash"),
            ),
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=xs, y=traj_data["deg_contrast"],
            mode="lines", name="Contrastive Angle θ (°)",
            line=dict(color="#2563eb", width=2.2, dash="dot"),
        ),
        secondary_y=True,
    )
    tick_idx = list(range(0, len(xs), 8))
    fig.update_xaxes(tickvals=tick_idx, ticktext=[traj_data["labels"][i] for i in tick_idx], title_text="Sublayer Step")
    fig.update_yaxes(title_text="Probability (%)", range=[-2, 105], secondary_y=False)
    fig.update_yaxes(title_text="Angle to Target (°)", range=[0, 150], secondary_y=True)
    fig.update_layout(
        title=dict(
            text="Logit Lens: Target Probability & Contrastive Angle Across Sublayers",
            x=0.5, xanchor="center", y=0.96, font=dict(size=13.5, color="#0f172a"),
        ),
        height=385,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=55, r=55, t=54, b=86),
        legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5),
    )
    return fig
