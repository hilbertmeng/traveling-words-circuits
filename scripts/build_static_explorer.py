"""Build a zero-backend, Distill-grade interactive static HTML explorer (`docs/index.html`)
containing real SmolLM2-360M 3D Plotly hyperspheres, cross-token KV flow, exact RoPE-aware
backward O -> V -> Q -> K attribution, and live causal head-ablation comparisons across
all 4 preset tasks. Ready for free HuggingFace Static Spaces & GitHub Pages!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
    plot_dual_hypersphere,
    plot_kv_flow_sphere_and_curves,
    plot_logit_lens,
    trace_forward,
)


def fig_to_dict(fig) -> dict:
    return json.loads(fig.to_json())


def main():
    model_id = "HuggingFaceTB/SmolLM2-360M"
    model, tok = load_model_and_tokenizer(model_id, device="cpu")

    bundle = {}
    for name, cfg in PRESET_CASES.items():
        tr = trace_forward(model, tok, cfg["prompt"])
        traj = analyze_hypersphere_trajectory(model, tok, tr, target_str=cfg["target"], anchor_strs=cfg["anchors"])
        kv = compute_kv_flow(model, tr, traj)
        foils = [a for a in traj["anchor_ids"] if a != traj["target_id"]]
        attr = backward_ovqk_attribution(model, tok, tr, target_id=traj["target_id"], foil_ids=foils)

        top2 = [(attr["top_heads"][0]["layer"], attr["top_heads"][0]["head"]),
                (attr["top_heads"][1]["layer"], attr["top_heads"][1]["head"])]
        top2_lbl = ", ".join(f"L{l:02d}H{h:02d}" for l, h in top2)
        tr_ab = trace_forward(model, tok, cfg["prompt"], ablate_heads=top2)
        traj_ab = analyze_hypersphere_trajectory(model, tok, tr_ab, target_str=cfg["target"], anchor_strs=cfg["anchors"])

        bundle[name] = {
            "prompt": cfg["prompt"],
            "description": cfg["description"],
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
            "src_pos": attr["src_pos"],
            "src_token": attr["src_token"],
            "src_attn": round(float(attr["src_attn"]), 2),
            "top_preds": [{"token": p["token"], "prob": round(p["prob"] * 100.0, 1)} for p in tr["top_preds"][:5]],
            "top_heads": [
                {
                    "head": h["label"],
                    "delta": round(h["delta_logit"], 3),
                    "src": f"[{h['top_src_pos']}] {h['top_src_token']!r}",
                    "attn": round(h["top_src_attn"], 2),
                }
                for h in attr["top_heads"][:8]
            ],
            "fig_sphere_native": fig_to_dict(plot_dual_hypersphere(traj)),
            "fig_sphere_ablate": fig_to_dict(plot_dual_hypersphere(traj, ablated_traj=traj_ab)),
            "fig_lens_native": fig_to_dict(plot_logit_lens(traj)),
            "fig_lens_ablate": fig_to_dict(plot_logit_lens(traj, ablated_traj=traj_ab)),
            "fig_kv": fig_to_dict(plot_kv_flow_sphere_and_curves(traj, kv)),
            "fig_back": fig_to_dict(plot_backward_ovqk(attr)),
        }
        print(f"Built case: {name} | P={bundle[name]['p_native']}% -> {bundle[name]['p_ablated']}% (ablate {top2_lbl})")

    data_json = json.dumps(bundle, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Traveling Words &amp; QKVO Circuits Explorer (SmolLM2-360M)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{ --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#2563eb; --red:#dc2626; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:24px 20px 48px; }}
    header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:14px; margin-bottom:18px; }}
    h1 {{ margin:0; font-size:24px; letter-spacing:-0.02em; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:14px; }}
    .links {{ display:flex; gap:8px; flex-wrap:wrap; }}
    .btn {{ display:inline-flex; align-items:center; gap:6px; padding:8px 14px; border-radius:9px; font-size:13px; font-weight:600; text-decoration:none; border:1px solid var(--border); background:#fff; color:var(--text); cursor:pointer; }}
    .btn.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    .btn:hover {{ filter:brightness(0.96); }}
    .controls {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:16px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
    .pills {{ display:flex; flex-wrap:wrap; gap:8px; }}
    .pill {{ padding:7px 13px; border-radius:999px; border:1px solid var(--border); background:#f1f5f9; color:#334155; font-size:13px; font-weight:600; cursor:pointer; }}
    .pill.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    .toggle {{ display:flex; align-items:center; gap:8px; font-size:13px; font-weight:600; color:#334155; background:#fef2f2; border:1px solid #fecaca; padding:7px 12px; border-radius:10px; cursor:pointer; }}
    .summary {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px 18px; margin-bottom:16px; display:grid; grid-template-columns:1.2fr 1.8fr; gap:16px; }}
    @media (max-width:860px) {{ .summary {{ grid-template-columns:1fr; }} }}
    pre.prompt {{ margin:0; padding:12px; background:#f8fafc; border:1px solid var(--border); border-radius:10px; font-size:13px; white-space:pre-wrap; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .metrics {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:10px; }}
    .metric {{ background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
    .metric .k {{ font-size:11px; color:var(--muted); text-transform:uppercase; font-weight:700; }}
    .metric .v {{ font-size:18px; font-weight:800; margin-top:2px; }}
    .tabs {{ display:flex; gap:8px; margin-bottom:12px; flex-wrap:wrap; }}
    .tab {{ padding:9px 16px; border-radius:10px; border:1px solid var(--border); background:#fff; color:#334155; font-size:13.5px; font-weight:700; cursor:pointer; }}
    .tab.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
    .panel {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px; display:none; }}
    .panel.active {{ display:block; }}
    table {{ width:100%; border-collapse:collapse; margin-top:12px; font-size:13px; }}
    th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
    th {{ background:#f8fafc; color:#475569; font-weight:700; }}
    code {{ background:#f1f5f9; padding:1px 5px; border-radius:5px; font-size:12.5px; }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Traveling Words &amp; Backward <code>O → V → Q → K</code> Circuits Explorer</h1>
      <p class="sub">Interactive 3D hyperspheres, cross-token KV-cache flow, and exact RoPE-aware backward attribution on <b>HuggingFaceTB/SmolLM2-360M</b> (drag spheres to rotate).</p>
    </div>
    <div class="links">
      <a class="btn primary" target="_blank" href="https://colab.research.google.com/github/Caiyun-AI/traveling-words-circuits/blob/main/notebooks/smollm2_circuits_colab.ipynb">▶ Run Custom Prompts in Colab</a>
      <a class="btn" target="_blank" href="https://github.com/Caiyun-AI/traveling-words-circuits">GitHub Repo</a>
      <a class="btn" target="_blank" href="https://github.com/Caiyun-AI/LoomFormer">LoomFormer</a>
    </div>
  </header>

  <div class="controls">
    <div class="pills" id="casePills"></div>
    <label class="toggle">
      <input type="checkbox" id="ablateToggle" />
      <span id="ablateLabel">Overlay Causal Head Ablation</span>
    </label>
  </div>

  <div class="summary">
    <div>
      <div style="font-size:12px;font-weight:700;color:#475569;margin-bottom:6px;">PROMPT</div>
      <pre class="prompt" id="promptBox"></pre>
      <p style="font-size:12.5px;color:#475569;margin:8px 0 0;" id="descBox"></p>
    </div>
    <div>
      <div class="metrics" id="metricsBox"></div>
      <div style="font-size:13px;color:#334155;" id="topPredsBox"></div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="t1">1. 3D Hyperspheres &amp; Logit Lens</button>
    <button class="tab" data-tab="t2">2. Cross-Token KV-Cache Flow</button>
    <button class="tab" data-tab="t3">3. Backward O → V → Q → K Attribution</button>
  </div>

  <div class="panel active" id="t1">
    <div id="plotSphere"></div>
    <div id="plotLens"></div>
  </div>
  <div class="panel" id="t2">
    <div id="plotKV"></div>
  </div>
  <div class="panel" id="t3">
    <div id="plotBack"></div>
    <div style="margin-top:14px;font-weight:700;font-size:14px;">Top Attention Heads by Direct Logit Contribution</div>
    <table>
      <thead><tr><th>Head</th><th>Direct Δlogit</th><th>Top Attended Token</th><th>Attention Weight</th></tr></thead>
      <tbody id="headsBody"></tbody>
    </table>
  </div>
</div>

<script>
const DATA = {data_json};
const CASE_NAMES = Object.keys(DATA);
let curCase = CASE_NAMES[0];
let showAblate = false;
let curTab = "t1";

function renderPills() {{
  const box = document.getElementById("casePills");
  box.innerHTML = "";
  CASE_NAMES.forEach(name => {{
    const b = document.createElement("button");
    b.className = "pill" + (name === curCase ? " active" : "");
    b.textContent = name;
    b.onclick = () => {{ curCase = name; renderAll(); }};
    box.appendChild(b);
  }});
}}

function renderAll() {{
  renderPills();
  const c = DATA[curCase];
  document.getElementById("promptBox").textContent = c.prompt;
  document.getElementById("descBox").textContent = c.description;
  document.getElementById("ablateLabel").textContent = `Overlay Causal Ablation (${{c.ablate_heads}}: ${{c.p_native}}% → ${{c.p_ablated}}%)`;

  document.getElementById("metricsBox").innerHTML = `
    <div class="metric"><div class="k">Target P(${{c.target}})</div><div class="v" style="color:#dc2626">${{c.p_native}}%</div></div>
    <div class="metric"><div class="k">Contrastive Angle</div><div class="v" style="color:#2563eb">${{c.angle_contrast}}°</div></div>
    <div class="metric"><div class="k">Top O-Head</div><div class="v">${{c.focus_head}}</div></div>
    <div class="metric"><div class="k">Key Source (Attn)</div><div class="v">${{c.src_token}} (${{c.src_attn}})</div></div>
  `;
  const preds = c.top_preds.map(p => `<code>${{p.token}}</code> (${{p.prob}}%)`).join(" · ");
  document.getElementById("topPredsBox").innerHTML =
    `<b>Top-5 Next Tokens:</b> ${{preds}}<br/><b>After Ablating <code>${{c.ablate_heads}}</code>:</b> P(${{c.target}}) drops <b>${{c.p_native}}% → ${{c.p_ablated}}%</b> (new Top-1: <code>${{c.new_top1}}</code>)`;

  document.getElementById("headsBody").innerHTML = c.top_heads.map(h =>
    `<tr><td><b>${{h.head}}</b></td><td>${{h.delta >= 0 ? "+" : ""}}${{h.delta}}</td><td><code>${{h.src}}</code></td><td>${{h.attn}}</td></tr>`
  ).join("");

  const cfg = {{ responsive: true, displaylogo: false }};
  const fs = showAblate ? c.fig_sphere_ablate : c.fig_sphere_native;
  const fl = showAblate ? c.fig_lens_ablate : c.fig_lens_native;
  if (curTab === "t1") {{
    Plotly.react("plotSphere", fs.data, fs.layout, cfg);
    Plotly.react("plotLens", fl.data, fl.layout, cfg);
  }} else if (curTab === "t2") {{
    Plotly.react("plotKV", c.fig_kv.data, c.fig_kv.layout, cfg);
  }} else {{
    Plotly.react("plotBack", c.fig_back.data, c.fig_back.layout, cfg);
  }}
}}

document.getElementById("ablateToggle").addEventListener("change", e => {{
  showAblate = e.target.checked;
  renderAll();
}});

document.querySelectorAll(".tab").forEach(btn => {{
  btn.onclick = () => {{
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
    out_dir = ROOT / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "index.html"
    out_p.write_text(html, encoding="utf-8")
    print(f"WROTE static interactive explorer: {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
