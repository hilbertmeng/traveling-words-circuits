"""Build a zero-backend, Distill-grade English interactive static explorer (`docs/index.html`)
for GitHub Pages / Cloudflare Pages / Vercel + Google Colab.

Features:
  - 8 diverse real HuggingFaceTB/SmolLM2-360M circuit cases
  - True Fresnel-lit translucent 3D unit hyperspheres (Global PCA + Centered Contrastive)
  - Optional interactive context-token trajectory overlays (master toggle + per-token chips)
  - Optional lifted 3D cross-token KV-cache flow arcs & causal head-ablation comparison
  - Smooth interactive layer playback slider (Emb -> L00 -> ... -> L31) preserving 3D camera
  - Exact RoPE-aware backward O -> V -> Q -> K attribution & Logit Lens curves
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from circuits_viz import (
    PRESET_CASES,
    analyze_hypersphere_trajectory,
    backward_ovqk_attribution,
    compute_kv_flow,
    load_model_and_tokenizer,
    plot_backward_ovqk,
    plot_logit_lens,
    trace_forward,
)


def rlist(arr, ndigits: int = 4):
    return np.round(np.asarray(arr, dtype=np.float64), ndigits).tolist()


def fig_to_dict(fig) -> dict:
    return json.loads(fig.to_json())


def main():
    model_id = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-360M")
    device = os.environ.get("DEVICE", None)
    model, tok = load_model_and_tokenizer(model_id, device=device)

    bundle = {}
    for name, cfg in PRESET_CASES.items():
        tr = trace_forward(model, tok, cfg["prompt"])
        traj = analyze_hypersphere_trajectory(
            model, tok, tr, target_str=cfg["target"], anchor_strs=cfg["anchors"]
        )
        kv = compute_kv_flow(model, tr, traj, top_k_sources=6, top_k_bridges=8)
        foils = [a for a in traj["anchor_ids"] if a != traj["target_id"]]
        attr = backward_ovqk_attribution(
            model, tok, tr, target_id=traj["target_id"], foil_ids=foils
        )

        top2 = [
            (attr["top_heads"][0]["layer"], attr["top_heads"][0]["head"]),
            (attr["top_heads"][1]["layer"], attr["top_heads"][1]["head"]),
        ]
        top2_lbl = ", ".join(f"L{l:02d}H{h:02d}" for l, h in top2)
        tr_ab = trace_forward(model, tok, cfg["prompt"], ablate_heads=top2)
        traj_ab = analyze_hypersphere_trajectory(
            model, tok, tr_ab, target_str=cfg["target"], anchor_strs=cfg["anchors"]
        )

        # Compact raw coordinates for live JS translucent-sphere rendering + toggles + playback
        sources_payload = []
        for s in kv["sources"]:
            sources_payload.append({
                "pos": int(s["pos"]),
                "token": s["token"],
                "traj_pca": rlist(s["traj"], 4),
                "traj_contrast": rlist(s["traj_contrast"], 4),
                "curve": rlist(s["curve"], 3),
                "total_flow": round(float(s["total_flow"]), 2),
            })

        bridges_payload = []
        for b in kv["bridges"]:
            bridges_payload.append({
                "layer": int(b["layer"]),
                "head": int(b["head"]),
                "src_pos": int(b["src_pos"]),
                "src_token": b["src_token"],
                "attn": round(float(b["attn"]), 3),
                "ov_norm": round(float(b["ov_norm"]), 2),
            })

        bundle[name] = {
            "prompt": cfg["prompt"],
            "description": cfg["description"],
            "tokens": tr["tokens"],
            "target": traj["target_label"],
            "p_native": round(float(traj["p_target"][-1] * 100.0), 1),
            "p_ablated": round(float(traj_ab["p_target"][-1] * 100.0), 1),
            "ablate_heads": top2_lbl,
            "new_top1": tr_ab["top_preds"][0]["token"],
            "evr": round(float(traj["evr_sum"]), 1),
            "angle_contrast": round(float(traj["deg_contrast"][-1]), 1),
            "other_min": round(float(traj["other_contrast_min"]), 0),
            "other_max": round(float(traj["other_contrast_max"]), 0),
            "focus_head": attr["focus_head_label"],
            "src_pos": int(attr["src_pos"]),
            "src_token": attr["src_token"],
            "src_attn": round(float(attr["src_attn"]), 2),
            "top_preds": [
                {"token": p["token"], "prob": round(p["prob"] * 100.0, 1)}
                for p in tr["top_preds"][:5]
            ],
            "top_heads": [
                {
                    "head": h["label"],
                    "delta": round(h["delta_logit"], 3),
                    "src": f"[{h['top_src_pos']}] {h['top_src_token']!r}",
                    "attn": round(h["top_src_attn"], 2),
                }
                for h in attr["top_heads"][:8]
            ],
            # Raw 3D sphere trajectory arrays (65 substeps: Emb, L00.Attn, L00.FFN, ..., L31.FFN)
            "labels": traj["labels"],
            "p_target_seq": rlist(traj["p_target"] * 100.0, 2),
            "top1_seq": traj["top1_tokens"],
            "traj_pca": rlist(traj["traj_pca"], 4),
            "traj_contrast": rlist(traj["traj_contrast"], 4),
            "traj_pca_ablate": rlist(traj_ab["traj_pca"], 4),
            "traj_contrast_ablate": rlist(traj_ab["traj_contrast"], 4),
            "traj_last_layers_pca": rlist(kv["traj_last"], 4),
            "traj_last_layers_contrast": rlist(kv["traj_last_contrast"], 4),
            "anchors_pca": [
                {"label": a["label"], "pos": rlist(a["pos"], 4), "is_target": bool(a["is_target"])}
                for a in traj["anchors_pca"]
            ],
            "anchors_contrast": [
                {
                    "label": a["label"],
                    "pos": rlist(a["pos"], 4),
                    "is_target": bool(a["is_target"]),
                    "angle": round(float(a["final_angle_deg"]), 1),
                }
                for a in traj["anchors_contrast"]
            ],
            "sources": sources_payload,
            "bridges": bridges_payload,
            "fig_lens_native": fig_to_dict(plot_logit_lens(traj)),
            "fig_lens_ablate": fig_to_dict(plot_logit_lens(traj, ablated_traj=traj_ab)),
            "fig_back": fig_to_dict(plot_backward_ovqk(attr)),
        }
        print(
            f"Built case: {name:38s} | P={bundle[name]['p_native']:5.1f}% -> {bundle[name]['p_ablated']:5.1f}% "
            f"(ablate {top2_lbl}) | sources={len(sources_payload)}, bridges={len(bridges_payload)}",
            flush=True,
        )

    data_json = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    html = build_html(data_json)

    out_path = ROOT / "docs" / "index.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote static explorer to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def build_html(data_json: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Traveling Words &amp; Backward QKVO Circuits Explorer (SmolLM2-360M)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --red: #dc2626;
      --red-soft: #fef2f2;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1340px; margin: 0 auto; padding: 22px 20px 56px; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 14px;
      margin-bottom: 18px;
    }}
    h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.025em; color: #0f172a; }}
    .sub {{ margin: 5px 0 0; color: var(--muted); font-size: 14px; max-width: 780px; }}
    .links {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      text-decoration: none;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      cursor: pointer;
      transition: all 0.14s ease;
    }}
    .btn.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .btn.colab {{ background: #f97316; color: #fff; border-color: #ea580c; }}
    .btn:hover {{ filter: brightness(0.95); transform: translateY(-1px); }}

    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 15px 18px;
      margin-bottom: 14px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }}
    .section-label {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 7px; }}
    .pill {{
      padding: 6px 12px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: #f1f5f9;
      color: #334155;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.12s ease;
    }}
    .pill:hover {{ background: #e2e8f0; }}
    .pill.active {{
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
      box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
    }}

    .summary {{
      display: grid;
      grid-template-columns: 1.15fr 1.85fr;
      gap: 16px;
    }}
    @media (max-width: 900px) {{ .summary {{ grid-template-columns: 1fr; }} }}
    pre.prompt {{
      margin: 0;
      padding: 11px 13px;
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 13px;
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #0f172a;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px;
      margin-bottom: 10px;
    }}
    .metric {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 12px;
    }}
    .metric .k {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; font-weight: 700; letter-spacing: 0.03em; }}
    .metric .v {{ font-size: 17px; font-weight: 800; margin-top: 2px; }}

    .tabs {{ display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
    .tab {{
      padding: 9px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #fff;
      color: #334155;
      font-size: 13.5px;
      font-weight: 700;
      cursor: pointer;
    }}
    .tab.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}

    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 14px;
      padding: 11px 14px;
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 11px;
      margin-bottom: 10px;
    }}
    .chk {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12.8px;
      font-weight: 600;
      color: #1e293b;
      padding: 5px 11px;
      border-radius: 9px;
      border: 1px solid #cbd5e1;
      background: #fff;
      cursor: pointer;
      user-select: none;
    }}
    .chk.red {{ background: var(--red-soft); border-color: #fecaca; color: #991b1b; }}
    .chk.blue {{ background: var(--accent-soft); border-color: #bfdbfe; color: #1e40af; }}
    .chk input {{ cursor: pointer; accent-color: var(--accent); }}

    .token-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      padding: 9px 14px;
      background: #ffffff;
      border: 1px dashed #cbd5e1;
      border-radius: 10px;
      margin-bottom: 10px;
    }}
    .tok-chip {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1.5px solid #cbd5e1;
      background: #f8fafc;
      color: #475569;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.12s ease;
    }}
    .tok-chip .dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
      display: inline-block;
    }}
    .tok-chip.on {{
      background: #ffffff;
      color: #0f172a;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }}
    .tok-chip:not(.on) {{ opacity: 0.55; }}

    .playback {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 14px;
      padding: 9px 14px;
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 10px;
      font-size: 12.8px;
    }}
    .playback input[type="range"] {{ flex: 1; min-width: 180px; accent-color: var(--accent); cursor: pointer; }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 7px;
      background: #e2e8f0;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      font-weight: 700;
      color: #0f172a;
    }}
    .opacity-ctl {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12.2px;
      font-weight: 600;
      color: #475569;
      margin-left: auto;
    }}
    .opacity-ctl input {{ width: 86px; accent-color: var(--accent); }}

    .sphere-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 12px;
    }}
    .kv-grid {{
      display: grid;
      grid-template-columns: 1.08fr 0.92fr;
      gap: 14px;
    }}
    @media (max-width: 960px) {{
      .sphere-grid, .kv-grid {{ grid-template-columns: 1fr; }}
    }}
    .plot-box {{
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 12px 6px;
      overflow: hidden;
    }}
    .plot-title {{
      margin: 0 0 2px;
      font-size: 14.5px;
      font-weight: 700;
      color: #0f172a;
      text-align: center;
      line-height: 1.35;
    }}
    .plot-sub {{
      margin: 0 0 4px;
      font-size: 12px;
      color: var(--muted);
      text-align: center;
    }}
    .legend-strip {{
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: center;
      gap: 12px 18px;
      padding: 7px 12px;
      margin-bottom: 12px;
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 12px;
      color: #334155;
    }}
    .leg-item {{ display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }}
    .leg-bar {{
      width: 44px; height: 7px; border-radius: 99px;
      background: linear-gradient(90deg, #1e3a8a, #0ea5e9, #f59e0b, #dc2626);
      display: inline-block;
    }}
    .leg-dash {{
      width: 24px; height: 0; border-top: 2.5px dashed #475569; display: inline-block;
    }}
    .leg-diamond {{
      width: 9px; height: 9px; transform: rotate(45deg); background: #e63946; display: inline-block;
    }}

    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ background: #f8fafc; color: #475569; font-weight: 700; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 5px; font-size: 12.5px; }}
    footer {{
      margin-top: 22px;
      text-align: center;
      font-size: 12.5px;
      color: var(--muted);
    }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Traveling Words &amp; Backward <code>O → V → Q → K</code> Circuits Explorer</h1>
      <p class="sub">
        Interactive translucent 3D hyperspheres, optional context-token trajectories, cross-token KV-cache flow, and exact RoPE-aware backward circuit attribution on <b>HuggingFaceTB/SmolLM2-360M</b>. Drag any sphere to rotate.
      </p>
    </div>
    <div class="links">
      <a class="btn primary" id="blogBtn" target="_blank" rel="noopener" href="https://hilbertmeng.github.io/blog/from-mi-to-loomformer/">📖 Read Full Blog: From MI to LoomFormer</a>
      <a class="btn colab" id="colabBtn" target="_blank" rel="noopener" href="https://colab.research.google.com/github/hilbertmeng/traveling-words-circuits/blob/main/notebooks/smollm2_circuits_colab.ipynb">▶ Run Custom Prompts in Google Colab</a>
      <a class="btn" id="repoBtn" target="_blank" rel="noopener" href="https://github.com/hilbertmeng/traveling-words-circuits">GitHub Repo</a>
    </div>
  </header>

  <div class="card">
    <div class="section-label">Select Case (8 Verified SmolLM2-360M Circuits)</div>
    <div class="pills" id="casePills"></div>
  </div>

  <div class="card summary">
    <div>
      <div class="section-label">Prompt</div>
      <pre class="prompt" id="promptBox"></pre>
      <p style="font-size:12.8px;color:#475569;margin:8px 0 0;" id="descBox"></p>
    </div>
    <div>
      <div class="metrics" id="metricsBox"></div>
      <div style="font-size:13px;color:#334155;" id="topPredsBox"></div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="t1">1. Translucent 3D Hyperspheres &amp; Logit Lens</button>
    <button class="tab" data-tab="t2">2. Cross-Token KV-Cache Flow &amp; OV Curves</button>
    <button class="tab" data-tab="t3">3. Backward O → V → Q → K Attribution</button>
  </div>

  <!-- TAB 1 -->
  <div class="card panel active" id="t1">
    <div class="toolbar">
      <label class="chk blue">
        <input type="checkbox" id="tokOverlayToggle" />
        <span>Overlay Context Token Trajectories</span>
      </label>
      <label class="chk blue">
        <input type="checkbox" id="kvArcToggle" />
        <span>Show Cross-Token KV Arcs</span>
      </label>
      <label class="chk red">
        <input type="checkbox" id="ablateToggle" />
        <span id="ablateLabel">Overlay Causal Head Ablation</span>
      </label>
      <div class="opacity-ctl">
        <span>Sphere Glass:</span>
        <input type="range" id="opacitySlider" min="0.12" max="0.52" step="0.02" value="0.28" />
        <span id="opacityVal">0.28</span>
      </div>
    </div>

    <div class="token-bar" id="tokenBar">
      <span style="font-size:12px;font-weight:700;color:#475569;margin-right:4px;">Context Tokens (click to toggle individually):</span>
      <div id="tokenChips" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
    </div>

    <div class="playback">
      <button class="btn primary" id="playBtn" style="padding:5px 12px;font-size:12.5px;">▶ Play Layer Journey</button>
      <button class="btn" id="resetBtn" style="padding:5px 10px;font-size:12.5px;">Full Path</button>
      <input type="range" id="stepSlider" min="0" max="64" value="64" />
      <span class="badge" id="stepBadge">L31.FFN (64/64)</span>
      <span id="liveStepInfo" style="font-size:12.5px;color:#334155;"></span>
    </div>

    <div class="sphere-grid">
      <div class="plot-box">
        <h3 class="plot-title" id="pcaTitle">Global PCA Subspace</h3>
        <p class="plot-sub" id="pcaSub">Top-3 principal components of the 32-layer unit-norm trajectory</p>
        <div id="plotSpherePCA" style="height:470px;"></div>
      </div>
      <div class="plot-box">
        <h3 class="plot-title" id="conTitle">Centered Contrastive Subspace</h3>
        <p class="plot-sub" id="conSub">Orthogonalized anchor space span(u_c - mean) removing shared background</p>
        <div id="plotSphereCon" style="height:470px;"></div>
      </div>
    </div>

    <div class="legend-strip" id="sphereLegend">
      <span class="leg-item"><span class="leg-bar"></span>Residual Stream Depth (Emb → L16 → Final)</span>
      <span class="leg-item"><span class="leg-diamond"></span>Target Anchor</span>
      <span class="leg-item" id="legAblateItem" style="display:none;"><span class="leg-dash"></span>Ablated Trajectory</span>
    </div>

    <div id="plotLens" style="margin-top:6px;"></div>
  </div>

  <!-- TAB 2 -->
  <div class="card panel" id="t2">
    <div class="toolbar">
      <span style="font-size:12.5px;font-weight:700;color:#334155;">Click tokens below to filter trajectories &amp; KV-cache bridges in both panels:</span>
      <div id="tokenChipsTab2" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
    </div>
    <div class="kv-grid">
      <div class="plot-box">
        <h3 class="plot-title">Multi-Token Translucent Sphere &amp; KV-Cache Arcs</h3>
        <p class="plot-sub">Lifted 3D bridges connect attended source tokens into the final token at peak OV layers</p>
        <div id="plotKVSphere" style="height:490px;"></div>
      </div>
      <div class="plot-box">
        <h3 class="plot-title">Per-Layer Cross-Token OV Injection Norm ||w_OV||</h3>
        <p class="plot-sub">Exact norm of weighted OV writes from each source token into the final position</p>
        <div id="plotKVCurve" style="height:490px;"></div>
      </div>
    </div>
  </div>

  <!-- TAB 3 -->
  <div class="card panel" id="t3">
    <div id="plotBack"></div>
    <div style="margin-top:14px;font-weight:700;font-size:14px;">Top Attention Heads by Direct Logit Contribution</div>
    <table>
      <thead>
        <tr><th>Head</th><th>Direct Δlogit</th><th>Top Attended Source Token</th><th>Attention Weight</th></tr>
      </thead>
      <tbody id="headsBody"></tbody>
    </table>
  </div>

  <footer>
    Zero-backend static explorer powered by Plotly WebGL · Model: <code>HuggingFaceTB/SmolLM2-360M</code> · For arbitrary prompts &amp; GIF export, launch the linked Google Colab notebook.
  </footer>
</div>

<script>
const DATA = {data_json};
const CASE_NAMES = Object.keys(DATA);
const PALETTE_ANCHORS = ["#e63946", "#2563eb", "#0d9488", "#9333ea", "#d97706"];
const PALETTE_SOURCES = ["#2563eb", "#9333ea", "#0d9488", "#d97706", "#ec4899", "#0284c7"];
// Explicit high-contrast depth colorscale (Plotly.js does not support Python's named "Turbo" string)
const DEPTH_COLORSCALE = [
  [0.00, "#1e3a8a"],
  [0.20, "#2563eb"],
  [0.40, "#06b6d4"],
  [0.60, "#10b981"],
  [0.80, "#f59e0b"],
  [1.00, "#dc2626"]
];

// Auto-resolve GitHub & Colab URLs when forked to another <user>.github.io/<repo>/
(function configureLinks() {{
  const host = window.location.hostname || "";
  const pathParts = (window.location.pathname || "/").split("/").filter(Boolean);
  let ghOwner = "hilbertmeng";
  let ghRepo = "traveling-words-circuits";
  if (host.endsWith(".github.io")) {{
    ghOwner = host.replace(".github.io", "");
    if (pathParts.length > 0 && !pathParts[0].endsWith(".html")) {{
      ghRepo = pathParts[0];
    }}
  }}
  document.getElementById("repoBtn").href = `https://github.com/${{ghOwner}}/${{ghRepo}}`;
  document.getElementById("colabBtn").href = `https://colab.research.google.com/github/${{ghOwner}}/${{ghRepo}}/blob/main/notebooks/smollm2_circuits_colab.ipynb`;
}})();

// Precompute unit translucent sphere mesh & wireframe once
const SPHERE_MESH = (function buildSphereMesh() {{
  const nu = 52, nv = 34, r = 0.99;
  const x = [], y = [], z = [];
  for (let i = 0; i < nu; i++) {{
    const u = (2 * Math.PI * i) / (nu - 1);
    const xr = [], yr = [], zr = [];
    for (let j = 0; j < nv; j++) {{
      const v = (Math.PI * j) / (nv - 1);
      xr.push(r * Math.cos(u) * Math.sin(v));
      yr.push(r * Math.sin(u) * Math.sin(v));
      zr.push(r * Math.cos(v));
    }}
    x.push(xr); y.push(yr); z.push(zr);
  }}
  return {{ x, y, z }};
}})();

const WIREFRAME = (function buildWireframe() {{
  const r = 1.002;
  const xs = [], ys = [], zs = [];
  const nt = 88;
  [-60, -30, 30, 60].forEach(lat => {{
    const rl = (lat * Math.PI) / 180;
    for (let i = 0; i <= nt; i++) {{
      const t = (2 * Math.PI * i) / nt;
      xs.push(r * Math.cos(rl) * Math.cos(t));
      ys.push(r * Math.cos(rl) * Math.sin(t));
      zs.push(r * Math.sin(rl));
    }}
    xs.push(null); ys.push(null); zs.push(null);
  }});
  const np = 56;
  for (let lon = 0; lon < 180; lon += 30) {{
    const rl = (lon * Math.PI) / 180;
    for (let i = 0; i <= np; i++) {{
      const p = -Math.PI / 2 + (Math.PI * i) / np;
      xs.push(r * Math.cos(p) * Math.cos(rl));
      ys.push(r * Math.cos(p) * Math.sin(rl));
      zs.push(r * Math.sin(p));
    }}
    xs.push(null); ys.push(null); zs.push(null);
  }}
  const eqx = [], eqy = [], eqz = [];
  for (let i = 0; i <= nt; i++) {{
    const t = (2 * Math.PI * i) / nt;
    eqx.push(r * Math.cos(t));
    eqy.push(r * Math.sin(t));
    eqz.push(0);
  }}
  return {{ xs, ys, zs, eqx, eqy, eqz }};
}})();

function liftedArc(p0, p1, lift = 0.22, n = 22) {{
  const x = [], y = [], z = [];
  for (let i = 0; i < n; i++) {{
    const t = i / (n - 1);
    let vx = (1 - t) * p0[0] + t * p1[0];
    let vy = (1 - t) * p0[1] + t * p1[1];
    let vz = (1 - t) * p0[2] + t * p1[2];
    const norm = Math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-12;
    const rad = 1.0 + lift * Math.sin(Math.PI * t);
    x.push((vx / norm) * rad);
    y.push((vy / norm) * rad);
    z.push((vz / norm) * rad);
  }}
  return {{ x, y, z }};
}}

function makeTranslucentSphereTraces(sceneId, opacity) {{
  return [
    {{
      type: "surface",
      x: SPHERE_MESH.x,
      y: SPHERE_MESH.y,
      z: SPHERE_MESH.z,
      surfacecolor: SPHERE_MESH.z,
      colorscale: [
        [0.00, "#93c5fd"],
        [0.35, "#bfdbfe"],
        [0.72, "#dbeafe"],
        [1.00, "#f0f9ff"]
      ],
      showscale: false,
      opacity: opacity,
      hoverinfo: "skip",
      lighting: {{ ambient: 0.58, diffuse: 0.68, specular: 0.48, roughness: 0.32, fresnel: 0.60 }},
      lightposition: {{ x: 2.2, y: 1.8, z: 2.8 }},
      contours: {{ x: {{ show: false }}, y: {{ show: false }}, z: {{ show: false }} }},
      scene: sceneId
    }},
    {{
      type: "scatter3d",
      x: WIREFRAME.xs, y: WIREFRAME.ys, z: WIREFRAME.zs,
      mode: "lines",
      line: {{ color: "rgba(59,130,246,0.22)", width: 1.15 }},
      hoverinfo: "skip", showlegend: false, scene: sceneId
    }},
    {{
      type: "scatter3d",
      x: WIREFRAME.eqx, y: WIREFRAME.eqy, z: WIREFRAME.eqz,
      mode: "lines",
      line: {{ color: "rgba(37,99,235,0.34)", width: 1.8 }},
      hoverinfo: "skip", showlegend: false, scene: sceneId
    }}
  ];
}}

function defaultSingleScene() {{
  const ax = {{ visible: false, range: [-1.22, 1.22] }};
  return {{
    domain: {{ x: [0.0, 1.0], y: [0.0, 1.0] }},
    xaxis: ax, yaxis: ax, zaxis: ax,
    aspectmode: "cube",
    bgcolor: "white",
    camera: {{ eye: {{ x: 1.32, y: 1.24, z: 0.78 }} }}
  }};
}}

function escHtml(s) {{
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

// Application state
let curCase = CASE_NAMES[0];
let curTab = "t1";
let showTokOverlay = false;
let showKvArcs = false;
let showAblate = false;
let sphereOpacity = 0.28;
let curStep = 64;
let playTimer = null;
let activeTokensByCase = {{}};

function initActiveTokens(caseName) {{
  if (!activeTokensByCase[caseName]) {{
    const set = new Set();
    DATA[caseName].sources.forEach(s => set.add(s.pos));
    activeTokensByCase[caseName] = set;
  }}
  return activeTokensByCase[caseName];
}}

function fmtTok(s) {{
  return JSON.stringify(s);
}}

function renderCasePills() {{
  const box = document.getElementById("casePills");
  box.innerHTML = "";
  CASE_NAMES.forEach(name => {{
    const b = document.createElement("button");
    b.className = "pill" + (name === curCase ? " active" : "");
    b.textContent = name;
    b.onclick = () => {{
      stopPlay();
      curCase = name;
      curStep = DATA[curCase].labels.length - 1;
      document.getElementById("stepSlider").max = curStep;
      document.getElementById("stepSlider").value = curStep;
      renderAll();
    }};
    box.appendChild(b);
  }});
}}

function renderTokenChips() {{
  const c = DATA[curCase];
  const activeSet = initActiveTokens(curCase);
  ["tokenChips", "tokenChipsTab2"].forEach(id => {{
    const box = document.getElementById(id);
    box.innerHTML = "";
    c.sources.forEach((src, idx) => {{
      const col = PALETTE_SOURCES[idx % PALETTE_SOURCES.length];
      const isTab1 = (id === "tokenChips");
      const isOn = activeSet.has(src.pos) && (!isTab1 || showTokOverlay);
      const chip = document.createElement("button");
      chip.className = "tok-chip" + (isOn ? " on" : "");
      chip.style.borderColor = isOn ? col : "#cbd5e1";
      chip.innerHTML = `<span class="dot" style="background:${{col}}"></span><span>[${{src.pos}}] ${{escHtml(fmtTok(src.token))}}</span>`;
      chip.title = `Position ${{src.pos}} · Total OV flow into final token: ${{src.total_flow}}`;
      chip.onclick = () => {{
        if (isTab1 && !showTokOverlay) {{
          showTokOverlay = true;
          document.getElementById("tokOverlayToggle").checked = true;
          activeSet.clear();
          activeSet.add(src.pos);
        }} else if (activeSet.has(src.pos)) {{
          activeSet.delete(src.pos);
          if (isTab1 && activeSet.size === 0) {{
            showTokOverlay = false;
            document.getElementById("tokOverlayToggle").checked = false;
          }}
        }} else {{
          activeSet.add(src.pos);
        }}
        renderTokenChips();
        if (curTab === "t1") renderDualSpheres();
        if (curTab === "t2") renderKVTab();
      }};
      box.appendChild(chip);
    }});
  }});
}}

function getSavedCamera(divId) {{
  const gd = document.getElementById(divId);
  if (!gd || !gd._fullLayout || !gd._fullLayout.scene || !gd._fullLayout.scene.camera) return null;
  return JSON.parse(JSON.stringify(gd._fullLayout.scene.camera));
}}

function renderDualSpheres() {{
  const c = DATA[curCase];
  const activeSet = initActiveTokens(curCase);
  const maxIdx = Math.min(curStep, c.labels.length - 1);
  const maxLayer = Math.min(32, Math.floor((maxIdx + 1) / 2));

  document.getElementById("pcaTitle").textContent = `Global PCA Subspace (EVR ${{c.evr}}%)`;
  document.getElementById("conTitle").textContent =
    `Centered Contrastive Subspace (Final θ = ${{c.angle_contrast}}° to ${{fmtTok(c.target)}})`;
  document.getElementById("conSub").textContent =
    `Anchor separation: target ${{c.angle_contrast}}° vs. distractors ${{c.other_min}}°–${{c.other_max}}°`;
  document.getElementById("legAblateItem").style.display = showAblate ? "inline-flex" : "none";

  document.getElementById("stepBadge").textContent = `${{c.labels[maxIdx]}} (${{maxIdx}}/${{c.labels.length - 1}})`;
  document.getElementById("liveStepInfo").innerHTML =
    `Logit Lens @ <b>${{escHtml(c.labels[maxIdx])}}</b>: P(<code>${{escHtml(c.target)}}</code>) = <b>${{c.p_target_seq[maxIdx]}}%</b> · Top-1: <code>${{escHtml(c.top1_seq[maxIdx])}}</code>`;

  const panels = [
    {{ divId: "plotSpherePCA", trajKey: "traj_pca", abKey: "traj_pca_ablate", ancKey: "anchors_pca", srcKey: "traj_pca", lastLKey: "traj_last_layers_pca", showBar: false }},
    {{ divId: "plotSphereCon", trajKey: "traj_contrast", abKey: "traj_contrast_ablate", ancKey: "anchors_contrast", srcKey: "traj_contrast", lastLKey: "traj_last_layers_contrast", showBar: true }}
  ];

  panels.forEach(p => {{
    const traces = [...makeTranslucentSphereTraces("scene", sphereOpacity)];

    // Main final-token trajectory up to maxIdx
    const pts = c[p.trajKey].slice(0, maxIdx + 1);
    const totalN = c.labels.length - 1;
    const svals = pts.map((_, i) => i / totalN);
    const hover = pts.map((_, i) =>
      `<b>${{c.labels[i]}}</b><br>P(${{fmtTok(c.target)}}) = ${{c.p_target_seq[i]}}%<br>Top-1: ${{fmtTok(c.top1_seq[i])}}`
    );

    traces.push({{
      type: "scatter3d",
      x: pts.map(v => v[0]), y: pts.map(v => v[1]), z: pts.map(v => v[2]),
      mode: "lines+markers",
      line: {{ color: svals, colorscale: DEPTH_COLORSCALE, cmin: 0, cmax: 1, width: 6.5 }},
      marker: {{
        size: 3.3, color: svals, colorscale: DEPTH_COLORSCALE, cmin: 0, cmax: 1,
        showscale: p.showBar,
        colorbar: p.showBar ? {{ title: "Depth", x: 0.99, tickvals: [0, 0.5, 1], ticktext: ["Emb", "L16", "Final"], len: 0.62, thickness: 12 }} : undefined
      }},
      text: hover, hovertemplate: "%{{text}}<extra></extra>",
      showlegend: false,
      scene: "scene"
    }});

    // Start (Emb) & current tip marker
    const pStart = c[p.trajKey][0];
    const pEnd = pts[pts.length - 1];
    traces.push({{
      type: "scatter3d",
      x: [pStart[0]], y: [pStart[1]], z: [pStart[2]],
      mode: "markers+text", text: ["Emb"], textposition: "top center",
      textfont: {{ size: 11, color: "#1e293b" }},
      marker: {{ size: 5.5, color: "#1e293b", symbol: "square" }},
      showlegend: false, hoverinfo: "skip", scene: "scene"
    }});
    traces.push({{
      type: "scatter3d",
      x: [pEnd[0]], y: [pEnd[1]], z: [pEnd[2]],
      mode: "markers+text", text: [maxIdx === totalN ? "Final" : c.labels[maxIdx]], textposition: "bottom center",
      textfont: {{ size: 11.5, color: "#dc2626" }},
      marker: {{ size: 7.5, color: "#dc2626", line: {{ color: "white", width: 2 }} }},
      showlegend: false, hoverinfo: "skip", scene: "scene"
    }});

    // Optional causal ablation trajectory
    if (showAblate) {{
      const apts = c[p.abKey].slice(0, maxIdx + 1);
      traces.push({{
        type: "scatter3d",
        x: apts.map(v => v[0]), y: apts.map(v => v[1]), z: apts.map(v => v[2]),
        mode: "lines",
        line: {{ color: "#475569", width: 4.2, dash: "dash" }},
        showlegend: false,
        hovertemplate: `<b>Ablated (${{c.ablate_heads}})</b><extra></extra>`,
        scene: "scene"
      }});
    }}

    // Optional context token trajectory overlays
    const srcByPos = {{}};
    if (showTokOverlay || showKvArcs) {{
      c.sources.forEach((src, idx) => {{
        const col = PALETTE_SOURCES[idx % PALETTE_SOURCES.length];
        srcByPos[src.pos] = {{ src, col }};
        if (showTokOverlay && activeSet.has(src.pos)) {{
          const spts = src[p.srcKey].slice(0, maxLayer + 1);
          traces.push({{
            type: "scatter3d",
            x: spts.map(v => v[0]), y: spts.map(v => v[1]), z: spts.map(v => v[2]),
            mode: "lines+markers",
            line: {{ color: col, width: 3.4 }},
            marker: {{ size: 2.2, color: col }},
            opacity: 0.78,
            showlegend: false,
            hovertemplate: `<b>Context Token [${{src.pos}}] ${{fmtTok(src.token)}}</b><br>Total OV flow: ${{src.total_flow}}<extra></extra>`,
            scene: "scene"
          }});
          const tip = spts[spts.length - 1];
          traces.push({{
            type: "scatter3d",
            x: [tip[0]], y: [tip[1]], z: [tip[2]],
            mode: "markers+text",
            text: [src.token.trim() || fmtTok(src.token)],
            textposition: "top center",
            textfont: {{ size: 10.5, color: col }},
            marker: {{ size: 4.5, color: col }},
            showlegend: false, hoverinfo: "skip", scene: "scene"
          }});
        }}
      }});
    }}

    // Optional lifted 3D cross-token KV-cache arcs
    if (showKvArcs) {{
      const lastL = c[p.lastLKey];
      c.bridges.forEach((br, bi) => {{
        const entry = srcByPos[br.src_pos];
        if (!entry) return;
        if (showTokOverlay && !activeSet.has(br.src_pos)) return;
        if (br.layer > maxLayer) return;
        const p0 = entry.src[p.srcKey][br.layer];
        const p1 = lastL[br.layer];
        const arc = liftedArc(p0, p1, 0.22, 22);
        traces.push({{
          type: "scatter3d",
          x: arc.x, y: arc.y, z: arc.z,
          mode: "lines",
          line: {{ color: entry.col, width: bi === 0 ? 5.2 : 3.6 }},
          opacity: 0.9,
          showlegend: false,
          hovertemplate: `<b>KV Arc: L${{String(br.layer).padStart(2, "0")}}H${{String(br.head).padStart(2, "0")}}</b><br>From [${{br.src_pos}}] ${{fmtTok(br.src_token)}}<br>attn=${{br.attn}}, ||w_OV||=${{br.ov_norm}}<extra></extra>`,
          scene: "scene"
        }});
        if (!showTokOverlay) {{
          traces.push({{
            type: "scatter3d",
            x: [p0[0]], y: [p0[1]], z: [p0[2]],
            mode: "markers",
            marker: {{ size: 4.5, color: entry.col, line: {{ color: "white", width: 1 }} }},
            showlegend: false, hoverinfo: "skip", scene: "scene"
          }});
        }}
      }});
    }}

    // Anchor tokens + radial rays
    c[p.ancKey].forEach((a, ai) => {{
      const col = PALETTE_ANCHORS[ai % PALETTE_ANCHORS.length];
      const ap = a.pos;
      traces.push({{
        type: "scatter3d",
        x: [0, ap[0]], y: [0, ap[1]], z: [0, ap[2]],
        mode: "lines",
        line: {{ color: col, width: a.is_target ? 2.5 : 1.7, dash: "dot" }},
        opacity: a.is_target ? 0.65 : 0.40,
        showlegend: false, hoverinfo: "skip", scene: "scene"
      }});
      traces.push({{
        type: "scatter3d",
        x: [ap[0]], y: [ap[1]], z: [ap[2]],
        mode: "markers+text",
        text: [a.label.trim() || a.label],
        textposition: "top center",
        textfont: {{ size: a.is_target ? 13.5 : 11, color: col }},
        marker: {{ size: a.is_target ? 9.5 : 6, color: col, symbol: "diamond", line: {{ color: "white", width: 1.5 }} }},
        showlegend: false,
        hovertemplate: a.angle !== undefined
          ? `<b>Anchor ${{fmtTok(a.label)}}</b><br>Final angle: ${{a.angle}}°<extra></extra>`
          : `<b>Anchor ${{fmtTok(a.label)}}</b><extra></extra>`,
        scene: "scene"
      }});
    }});

    const sc = defaultSingleScene();
    const saved = getSavedCamera(p.divId);
    if (saved) sc.camera = saved;

    const layout = {{
      scene: sc,
      height: 470,
      margin: {{ l: 0, r: p.showBar ? 62 : 0, t: 0, b: 0 }},
      paper_bgcolor: "white",
      uirevision: curCase,
      showlegend: false
    }};

    Plotly.react(p.divId, traces, layout, {{ responsive: true, displaylogo: false }});
  }});

  renderLensCursor();
}}

function renderLensCursor() {{
  const c = DATA[curCase];
  const fl = showAblate ? c.fig_lens_ablate : c.fig_lens_native;
  const maxIdx = Math.min(curStep, c.labels.length - 1);
  const lay = JSON.parse(JSON.stringify(fl.layout));
  if (maxIdx < c.labels.length - 1) {{
    lay.shapes = [{{
      type: "line",
      x0: maxIdx, x1: maxIdx, y0: 0, y1: 1, yref: "paper",
      line: {{ color: "#2563eb", width: 1.8, dash: "dot" }}
    }}];
  }} else {{
    lay.shapes = [];
  }}
  Plotly.react("plotLens", fl.data, lay, {{ responsive: true, displaylogo: false }});
}}

function renderKVTab() {{
  const c = DATA[curCase];
  const activeSet = initActiveTokens(curCase);
  const sphereTraces = [...makeTranslucentSphereTraces("scene", sphereOpacity)];
  const curveTraces = [];

  // Main final-token trajectory on left PCA sphere
  const ml = c.traj_last_layers_pca;
  const svals = ml.map((_, i) => i / (ml.length - 1));
  sphereTraces.push({{
    type: "scatter3d",
    x: ml.map(v => v[0]), y: ml.map(v => v[1]), z: ml.map(v => v[2]),
    mode: "lines",
    line: {{ color: svals, colorscale: DEPTH_COLORSCALE, cmin: 0, cmax: 1, width: 7 }},
    name: "Final Token",
    showlegend: false,
    scene: "scene"
  }});

  const layersX = Array.from({{ length: 32 }}, (_, i) => i);
  const srcByPos = {{}};
  c.sources.forEach((src, idx) => {{
    const col = PALETTE_SOURCES[idx % PALETTE_SOURCES.length];
    srcByPos[src.pos] = {{ src, col }};
    if (!activeSet.has(src.pos)) return;
    const lbl = `[${{src.pos}}] ${{fmtTok(src.token)}}`;
    sphereTraces.push({{
      type: "scatter3d",
      x: src.traj_pca.map(v => v[0]), y: src.traj_pca.map(v => v[1]), z: src.traj_pca.map(v => v[2]),
      mode: "lines",
      line: {{ color: col, width: 3.4 }},
      opacity: 0.78,
      name: lbl,
      showlegend: false,
      hovertemplate: `<b>Context Token ${{lbl}}</b><extra></extra>`,
      scene: "scene"
    }});
    curveTraces.push({{
      type: "scatter",
      x: layersX, y: src.curve,
      mode: "lines+markers",
      marker: {{ size: 4.5 }},
      line: {{ color: col, width: 2.5 }},
      name: lbl
    }});
  }});

  c.bridges.forEach((br, bi) => {{
    const entry = srcByPos[br.src_pos];
    if (!entry || !activeSet.has(br.src_pos)) return;
    const arc = liftedArc(entry.src.traj_pca[br.layer], ml[br.layer], 0.22, 22);
    sphereTraces.push({{
      type: "scatter3d",
      x: arc.x, y: arc.y, z: arc.z,
      mode: "lines",
      line: {{ color: entry.col, width: bi === 0 ? 5.2 : 3.6 }},
      showlegend: false,
      hovertemplate: `<b>L${{String(br.layer).padStart(2, "0")}}H${{String(br.head).padStart(2, "0")}}</b><br>From [${{br.src_pos}}] ${{fmtTok(br.src_token)}}<br>attn=${{br.attn}}, ||w_OV||=${{br.ov_norm}}<extra></extra>`,
      scene: "scene"
    }});
  }});

  const ta = c.anchors_pca[0];
  sphereTraces.push({{
    type: "scatter3d",
    x: [ta.pos[0]], y: [ta.pos[1]], z: [ta.pos[2]],
    mode: "markers+text",
    text: [ta.label.trim() || ta.label],
    textposition: "top center",
    textfont: {{ size: 13.5, color: "#e63946" }},
    marker: {{ size: 9.5, color: "#e63946", symbol: "diamond", line: {{ color: "white", width: 1.5 }} }},
    showlegend: false, scene: "scene"
  }});

  const sc = defaultSingleScene();
  const saved = getSavedCamera("plotKVSphere");
  if (saved) sc.camera = saved;

  Plotly.react("plotKVSphere", sphereTraces, {{
    scene: sc,
    height: 490,
    margin: {{ l: 0, r: 0, t: 0, b: 0 }},
    paper_bgcolor: "white",
    uirevision: curCase,
    showlegend: false
  }}, {{ responsive: true, displaylogo: false }});

  Plotly.react("plotKVCurve", curveTraces, {{
    height: 490,
    margin: {{ l: 52, r: 16, t: 18, b: 84 }},
    paper_bgcolor: "white",
    plot_bgcolor: "white",
    xaxis: {{ title: "Layer", gridcolor: "#e2e8f0" }},
    yaxis: {{ title: "OV Injection Norm ||w_OV||", gridcolor: "#e2e8f0" }},
    legend: {{ orientation: "h", yanchor: "top", y: -0.16, xanchor: "center", x: 0.5, font: {{ size: 11 }} }}
  }}, {{ responsive: true, displaylogo: false }});
}}

function renderAll() {{
  renderCasePills();
  renderTokenChips();
  const c = DATA[curCase];
  document.getElementById("promptBox").textContent = c.prompt;
  document.getElementById("descBox").textContent = c.description;
  document.getElementById("ablateLabel").textContent =
    `Overlay Causal Ablation (${{c.ablate_heads}}: ${{c.p_native}}% → ${{c.p_ablated}}%)`;

  document.getElementById("metricsBox").innerHTML = `
    <div class="metric"><div class="k">Target P(${{escHtml(c.target)}})</div><div class="v" style="color:#dc2626">${{c.p_native}}%</div></div>
    <div class="metric"><div class="k">Contrastive Angle</div><div class="v" style="color:#2563eb">${{c.angle_contrast}}°</div></div>
    <div class="metric"><div class="k">Top O-Head</div><div class="v">${{escHtml(c.focus_head)}}</div></div>
    <div class="metric"><div class="k">Key Source (Attn)</div><div class="v">${{escHtml(fmtTok(c.src_token))}} (${{c.src_attn}})</div></div>
  `;
  const preds = c.top_preds.map(p => `<code>${{escHtml(p.token)}}</code> (${{p.prob}}%)`).join(" · ");
  document.getElementById("topPredsBox").innerHTML =
    `<b>Top-5 Next Tokens:</b> ${{preds}}<br/><b>After Ablating <code>${{escHtml(c.ablate_heads)}}</code>:</b> P(<code>${{escHtml(c.target)}}</code>) drops <b>${{c.p_native}}% → ${{c.p_ablated}}%</b> (new Top-1: <code>${{escHtml(c.new_top1)}}</code>)`;

  document.getElementById("headsBody").innerHTML = c.top_heads.map(h =>
    `<tr><td><b>${{escHtml(h.head)}}</b></td><td>${{h.delta >= 0 ? "+" : ""}}${{h.delta}}</td><td><code>${{escHtml(h.src)}}</code></td><td>${{h.attn}}</td></tr>`
  ).join("");

  const cfg = {{ responsive: true, displaylogo: false }};
  if (curTab === "t1") {{
    renderDualSpheres();
  }} else if (curTab === "t2") {{
    renderKVTab();
  }} else {{
    Plotly.react("plotBack", c.fig_back.data, c.fig_back.layout, cfg);
  }}
  requestAnimationFrame(() => {{
    if (curTab === "t1") {{
      Plotly.Plots.resize("plotSpherePCA");
      Plotly.Plots.resize("plotSphereCon");
      Plotly.Plots.resize("plotLens");
    }} else if (curTab === "t2") {{
      Plotly.Plots.resize("plotKVSphere");
      Plotly.Plots.resize("plotKVCurve");
    }} else {{
      Plotly.Plots.resize("plotBack");
    }}
  }});
}}

function stopPlay() {{
  if (playTimer) {{
    clearInterval(playTimer);
    playTimer = null;
    document.getElementById("playBtn").textContent = "▶ Play Layer Journey";
  }}
}}

document.getElementById("tokOverlayToggle").addEventListener("change", e => {{
  showTokOverlay = e.target.checked;
  if (showTokOverlay && initActiveTokens(curCase).size === 0) {{
    DATA[curCase].sources.forEach(s => activeTokensByCase[curCase].add(s.pos));
  }}
  renderTokenChips();
  renderDualSpheres();
}});

document.getElementById("kvArcToggle").addEventListener("change", e => {{
  showKvArcs = e.target.checked;
  renderDualSpheres();
}});

document.getElementById("ablateToggle").addEventListener("change", e => {{
  showAblate = e.target.checked;
  renderAll();
}});

document.getElementById("opacitySlider").addEventListener("input", e => {{
  sphereOpacity = parseFloat(e.target.value);
  document.getElementById("opacityVal").textContent = sphereOpacity.toFixed(2);
  if (curTab === "t1") renderDualSpheres();
  if (curTab === "t2") renderKVTab();
}});

document.getElementById("stepSlider").addEventListener("input", e => {{
  stopPlay();
  curStep = parseInt(e.target.value, 10);
  renderDualSpheres();
}});

document.getElementById("resetBtn").addEventListener("click", () => {{
  stopPlay();
  curStep = DATA[curCase].labels.length - 1;
  document.getElementById("stepSlider").value = curStep;
  renderDualSpheres();
}});

document.getElementById("playBtn").addEventListener("click", () => {{
  if (playTimer) {{
    stopPlay();
    return;
  }}
  const maxS = DATA[curCase].labels.length - 1;
  if (curStep >= maxS) curStep = 0;
  document.getElementById("playBtn").textContent = "⏸ Pause";
  playTimer = setInterval(() => {{
    curStep += 1;
    document.getElementById("stepSlider").value = curStep;
    renderDualSpheres();
    if (curStep >= maxS) stopPlay();
  }}, 150);
}});

document.querySelectorAll(".tab").forEach(btn => {{
  btn.onclick = () => {{
    stopPlay();
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    curTab = btn.dataset.tab;
    document.getElementById(curTab).classList.add("active");
    renderAll();
  }};
}});

renderAll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
