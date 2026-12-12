"""Traveling Words & Backward O->V->Q->K Circuits Toolkit for Pre-RMSNorm LLMs."""
from .tracer import (
    PRESET_CASES,
    load_model_and_tokenizer,
    trace_forward,
    analyze_hypersphere_trajectory,
    compute_kv_flow,
    rank_attention_heads,
    backward_ovqk_attribution,
)
from .plots import (
    plot_dual_hypersphere,
    plot_kv_flow_sphere_and_curves,
    plot_backward_ovqk,
    plot_logit_lens,
)

__all__ = [
    "PRESET_CASES",
    "load_model_and_tokenizer",
    "trace_forward",
    "analyze_hypersphere_trajectory",
    "compute_kv_flow",
    "rank_attention_heads",
    "backward_ovqk_attribution",
    "plot_dual_hypersphere",
    "plot_kv_flow_sphere_and_curves",
    "plot_backward_ovqk",
    "plot_logit_lens",
]
