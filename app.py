"""Interactive HuggingFace Space (Gradio + Plotly) for Traveling Words Hypersphere
Trajectories, Cross-Token KV-Cache Flow, Head Ablation, and Backward O -> V -> Q -> K Attribution
on HuggingFaceTB/SmolLM2-360M (runs fast on free CPU Basic!).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import pandas as pd

from circuits_viz.tracer import (
    PRESET_CASES,
    analyze_hypersphere_trajectory,
    backward_ovqk_attribution,
    compute_kv_flow,
    load_model_and_tokenizer,
    resolve_token_id,
    trace_forward,
)
from circuits_viz.plots import (
    plot_backward_ovqk,
    plot_dual_hypersphere,
    plot_kv_flow_sphere_and_curves,
    plot_logit_lens,
)

MODEL_ID = os.environ.get("CIRCUITS_MODEL_ID", "HuggingFaceTB/SmolLM2-360M")
_MODEL_CACHE: dict[str, object] = {}


def get_model():
    if "model" not in _MODEL_CACHE:
        model, tok = load_model_and_tokenizer(MODEL_ID)
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["tok"] = tok
    return _MODEL_CACHE["model"], _MODEL_CACHE["tok"]


def parse_ablate_heads(text: str) -> list[tuple[int, int]]:
    """Parse head specs like 'L26H10, L24H12' or '26:10, 24:12'."""
    heads: list[tuple[int, int]] = []
    if not text or not text.strip():
        return heads
    for raw in text.replace(";", ",").split(","):
        s = raw.strip().upper()
        if not s:
            continue
        try:
            if s.startswith("L") and "H" in s:
                l_s, h_s = s[1:].split("H", 1)
                heads.append((int(l_s), int(h_s)))
            elif ":" in s:
                l_s, h_s = s.split(":", 1)
                heads.append((int(l_s), int(h_s)))
            elif "." in s:
                l_s, h_s = s.replace("L", "").replace("H", "").split(".", 1)
                heads.append((int(l_s), int(h_s)))
        except ValueError:
            continue
    return heads


def load_preset(preset_name: str):
    cfg = PRESET_CASES[preset_name]
    anchors_csv = ", ".join(cfg["anchors"])
    return cfg["prompt"], cfg["target"], anchors_csv, "", ""


def run_analysis(
    prompt: str,
    target_str: str,
    anchors_csv: str,
    focus_head_str: str,
    ablate_heads_str: str,
):
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a non-empty prompt.")

    model, tok = get_model()
    trace = trace_forward(model, tok, prompt)

    anchor_list = [a for a in anchors_csv.split(",") if a.strip()] if anchors_csv else []
    target_clean = target_str if target_str else None
    traj_data = analyze_hypersphere_trajectory(
        model, tok, trace, target_str=target_clean, anchor_strs=anchor_list
    )

    # Optional causal head ablation
    ablate_list = parse_ablate_heads(ablate_heads_str)
    ablated_traj = None
    ablate_note = ""
    if ablate_list:
        tr_ab = trace_forward(model, tok, prompt, ablate_heads=ablate_list)
        ablated_traj = analyze_hypersphere_trajectory(
            model, tok, tr_ab, target_str=traj_data["target_label"], anchor_strs=traj_data["anchor_labels"]
        )
        p0 = traj_data["p_target"][-1] * 100.0
        p1 = ablated_traj["p_target"][-1] * 100.0
        top1_ab = tr_ab["top_preds"][0]["token"]
        ablate_note = (
            f" | **Ablated `{ablate_heads_str}`**: "
            f"`P({traj_data['target_label']!r})`: **{p0:.1f}% → {p1:.1f}%** (new Top-1: `{top1_ab}`)"
        )

    kv_data = compute_kv_flow(model, trace, traj_data)

    # Determine optional custom focus head
    focus_heads = parse_ablate_heads(focus_head_str)
    fl, fh = focus_heads[0] if focus_heads else (None, None)
    foil_ids = [aid for aid in traj_data["anchor_ids"] if aid != traj_data["target_id"]]
    attr = backward_ovqk_attribution(
        model, tok, trace,
        target_id=traj_data["target_id"],
        foil_ids=foil_ids or None,
        focus_layer=fl,
        focus_head=fh,
    )

    # Build interactive Plotly figures
    fig_sphere = plot_dual_hypersphere(traj_data, ablated_traj=ablated_traj)
    fig_lens = plot_logit_lens(traj_data, ablated_traj=ablated_traj)
    fig_kv = plot_kv_flow_sphere_and_curves(traj_data, kv_data)
    fig_back = plot_backward_ovqk(attr)

    # Summary markdown
    top_preds_str = " · ".join(
        f"`{p['token']}` ({p['prob']*100:.1f}%)" for p in trace["top_preds"][:5]
    )
    tok_list_str = " ".join(f"`[{i}]{t}`" for i, t in enumerate(trace["tokens"]))
    summary_md = (
        f"### Prediction & Circuit Summary (`{MODEL_ID}`)\n"
        f"- **Top-5 Next Tokens**: {top_preds_str}\n"
        f"- **Target `{traj_data['target_label']}`**: `P = {traj_data['p_target'][-1]*100:.1f}%` | "
        f"Contrastive angle = **{traj_data['deg_contrast'][-1]:.1f}°** "
        f"(others: {traj_data['other_contrast_min']:.0f}°–{traj_data['other_contrast_max']:.0f}°){ablate_note}\n"
        f"- **Backward Attribution Focus**: **`{attr['focus_head_label']}`** pulls from "
        f"`pos {attr['src_pos']}` (`{attr['src_token']}`, attn = **{attr['src_attn']:.2f}**) | "
        f"Top V source: `{attr['v_upstream'][0]['sublayer']}` | "
        f"Top Q source: `{attr['q_upstream'][0]['sublayer']}` | "
        f"Top K source: `{attr['k_upstream'][0]['sublayer']}`\n"
        f"- **Tokenized Prompt ({len(trace['tokens'])} tokens)**: {tok_list_str}"
    )

    df_heads = pd.DataFrame([
        {
            "Head": h["label"],
            "Direct Δlogit": round(h["delta_logit"], 3),
            "Top Attended Token": f"[{h['top_src_pos']}] {h['top_src_token']!r}",
            "Attn Weight": round(h["top_src_attn"], 3),
        }
        for h in attr["top_heads"]
    ])

    return summary_md, fig_sphere, fig_lens, fig_kv, fig_back, df_heads


def build_demo() -> gr.Blocks:
    default_name = list(PRESET_CASES.keys())[0]
    d_cfg = PRESET_CASES[default_name]

    with gr.Blocks(title="Traveling Words & QKVO Circuits Explorer", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Traveling Words & Backward `O → V → Q → K` Circuits Explorer
            Inspect how a real Pre-RMSNorm Transformer (**`SmolLM2-360M`**) walks on the unit hypersphere layer by layer,
            pulls cross-token **KV-Cache** clues, and composes **O / V / Q / K** circuits — with live **head ablation**.
            """
        )

        with gr.Row():
            preset_dd = gr.Dropdown(
                choices=list(PRESET_CASES.keys()),
                value=default_name,
                label="Preset Case",
                scale=2,
            )
            run_btn = gr.Button("Run Circuit Trace", variant="primary", scale=1)

        with gr.Row():
            prompt_tb = gr.Textbox(value=d_cfg["prompt"], lines=5, label="Prompt", scale=3)
            with gr.Column(scale=2):
                target_tb = gr.Textbox(
                    value=d_cfg["target"],
                    label="Target Token (include leading space if needed, e.g. ' Berlin'; leave blank for Top-1)",
                )
                anchors_tb = gr.Textbox(
                    value=", ".join(d_cfg["anchors"]),
                    label="Contrastive Anchor Tokens (comma-separated, up to 5)",
                )
                with gr.Row():
                    focus_tb = gr.Textbox(
                        value="",
                        placeholder="Auto (Top O-head, e.g. L26H10)",
                        label="Focus Head for V/Q/K (optional)",
                    )
                    ablate_tb = gr.Textbox(
                        value="",
                        placeholder="e.g. L26H10, L24H12",
                        label="Causal Head Ablation (optional)",
                    )

        summary_out = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("1. Hypersphere Trajectory & Logit Lens"):
                sphere_plot = gr.Plot(label="3D Translucent Hyperspheres (Drag to Rotate)")
                lens_plot = gr.Plot(label="Logit Lens Probability & Contrastive Angle")
            with gr.Tab("2. Cross-Token KV-Cache Flow"):
                kv_plot = gr.Plot(label="Multi-Token Trajectories & Per-Layer OV Injection")
            with gr.Tab("3. Backward O → V → Q → K Attribution"):
                back_plot = gr.Plot(label="Exact Linear Backward Attribution (with Inverse RoPE)")
                heads_df = gr.Dataframe(label="Top-10 Attention Heads by Direct Logit Contribution")

        preset_dd.change(
            fn=load_preset,
            inputs=[preset_dd],
            outputs=[prompt_tb, target_tb, anchors_tb, focus_tb, ablate_tb],
        )
        run_btn.click(
            fn=run_analysis,
            inputs=[prompt_tb, target_tb, anchors_tb, focus_tb, ablate_tb],
            outputs=[summary_out, sphere_plot, lens_plot, kv_plot, back_plot, heads_df],
        )
        demo.load(
            fn=run_analysis,
            inputs=[prompt_tb, target_tb, anchors_tb, focus_tb, ablate_tb],
            outputs=[summary_out, sphere_plot, lens_plot, kv_plot, back_plot, heads_df],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
