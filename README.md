# Traveling Words & Backward `O → V → Q → K` Circuits Visualizer

[![Interactive Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2563eb)](https://<YOUR_GITHUB_USER>.github.io/traveling-words-circuits/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR_GITHUB_USER>/traveling-words-circuits/blob/main/notebooks/smollm2_circuits_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A lightweight, pure-PyTorch mechanistic interpretability toolkit for **Pre-RMSNorm Transformers** (default: [`HuggingFaceTB/SmolLM2-360M`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), runnable in seconds on CPU or free Colab T4).

Built as the open-source companion to our deep-dive article ***"From Mechanistic Interpretability to LoomFormer"*** (Caiyun-AI).

---

## What You Can Explore

1. **Unit-Hypersphere Geometry (*Traveling Words*)**
   - Visualize how residual writes push hidden states off the unit hypersphere $S^{D-1}$ and Pre-RMSNorm pulls them radially back toward the target token.
   - Compare **Global 3D Spherical PCA** vs. a **Centered Contrastive Subspace** ($\operatorname{span}\{u_c - \bar{u}\}$) that removes the shared semantic background.
2. **Multi-Token Trajectories & Cross-Token KV-Cache Flow**
   - Overlay earlier tokens' residual trajectories on the same sphere and trace lifted cross-token OV writes (e.g., `L26H10` pulling key KV from `"Germany"` with attention `0.90`).
3. **Exact RoPE-Aware Backward Attribution (`O → V → Q → K`)**
   - Trace backwards from the final logit to decompose **O** (who writes the answer), **V** (what value was copied), **Q** (why the Query sought that token, via exact inverse RoPE), and **K** (why the source token's Key matched).
4. **Live Causal Head Ablation**
   - Zero-ablate any subset of attention heads (e.g., `L26H10, L24H12`) and watch the 3D sphere trajectory and Logit Lens shift immediately.
5. **Publication-Ready Bilingual GIF / MP4 Renderers (`en` & `zh`)**
   - Reproduce all supersampled translucent-glass animations from the article via clean CLI scripts.

---

## Visual Previews

| 4-Layer Pre-RMSNorm Spherical Step | Global PCA vs. Centered Contrastive Subspace |
| :---: | :---: |
| ![Mechanism](assets/preview_mechanism_en.png) | ![Subspaces](assets/preview_subspaces_en.png) |

| Cross-Token KV-Cache Flow | Backward `O → V → Q → K` Attribution |
| :---: | :---: |
| ![KV Flow](assets/preview_kvflow_en.png) | ![Backward](assets/preview_backward_en.png) |

---

## Quickstart

### 1. Try Online (Zero Setup)
- **Interactive Static Web App (GitHub Pages)**: Zero-backend translucent 3D hyperspheres (`docs/index.html`) covering 8 verified `SmolLM2-360M` circuits, with optional context-token trajectory overlays, lifted cross-token KV-cache arcs, layer playback, and live causal head-ablation comparisons.
- **Google Colab (Run Any Custom Prompt)**: Open `notebooks/smollm2_circuits_colab.ipynb` in Colab (runs in ~1s per prompt on free CPU or T4 GPU).

### 2. Deploy to Your Personal GitHub Pages
1. Push this repository to `https://github.com/<YOUR_GITHUB_USER>/traveling-words-circuits`.
2. In GitHub repo **Settings → Pages**, set **Source** to `Deploy from a branch`, **Branch** to `main`, and **Folder** to `/docs`.
3. `docs/index.html` automatically detects `<YOUR_GITHUB_USER>.github.io` at runtime and wires up the **Run Custom Prompts in Google Colab** and **GitHub Repo** buttons automatically!

### 3. Run Locally
```bash
git clone https://github.com/<YOUR_GITHUB_USER>/traveling-words-circuits.git
cd traveling-words-circuits
pip install -r requirements.txt

# Launch the interactive Gradio + Plotly app (works on CPU or GPU)
python app.py

# Or rebuild the static GitHub Pages explorer (docs/index.html)
python scripts/build_static_explorer.py
```

### 4. Render Bilingual GIF / MP4 Animations
Requires `ffmpeg` in `PATH` (and Noto Sans CJK fonts if rendering `--lang zh` / `both`):
```bash
python scripts/render_mechanism_gif.py --lang en --out-dir ./outputs
python scripts/render_subspaces_gif.py --lang en --out-dir ./outputs
python scripts/render_kvflow_gif.py    --lang en --out-dir ./outputs
python scripts/render_backward_gif.py  --lang en --out-dir ./outputs
```

---

## Repository Structure

```text
traveling-words-circuits/
├── docs/
│   └── index.html                       # Zero-backend GitHub Pages translucent-sphere explorer (8 cases)
├── app.py                               # Optional local Gradio + Plotly web app
├── src/circuits_viz/
│   ├── tracer.py                        # Pure-PyTorch tracer, hypersphere projection, KV flow, RoPE O/V/Q/K attribution, head ablation
│   └── plots.py                         # Interactive translucent 3D Plotly hypersphere & 4-panel attribution plots
├── scripts/
│   ├── build_static_explorer.py         # Rebuilds docs/index.html from SmolLM2-360M traces
│   ├── render_mechanism_gif.py          # 4-layer Pre-RMSNorm write -> pull-back GIF/MP4 renderer
│   ├── render_subspaces_gif.py          # SmolLM2 PCA vs. centered contrastive subspace GIF/MP4 renderer
│   ├── render_kvflow_gif.py             # SmolLM2 multi-token KV-cache flow GIF/MP4 renderer
│   └── render_backward_gif.py           # Backward O -> V -> Q -> K composition GIF/MP4 renderer
├── notebooks/
│   └── smollm2_circuits_colab.ipynb     # End-to-end Google Colab notebook
└── assets/                              # Preview images
```

---

## Related Work (Caiyun-AI)

- **LoomFormer**: [github.com/Caiyun-AI/LoomFormer](https://github.com/Caiyun-AI/LoomFormer) · [LoomPythia-2.8B](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B)
- **MUDDFormer** (ICML 2025): [github.com/Caiyun-AI/MUDDFormer](https://github.com/Caiyun-AI/MUDDFormer)
- **DCFormer** (ICML 2024 Oral): [github.com/Caiyun-AI/DCFormer](https://github.com/Caiyun-AI/DCFormer)
- **GAR** (AAAI 2025): [github.com/Caiyun-AI/GAR](https://github.com/Caiyun-AI/GAR)

## License

MIT License — see [LICENSE](LICENSE).
