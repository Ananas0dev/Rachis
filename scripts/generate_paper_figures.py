"""Generate publication-quality RACHIS figures directly from verified results/exp_*.json files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#f1f5f9",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
    }
)


def make_fig1_phase3_pareto() -> Path:
    d8 = json.loads((RES / "exp_008_phase3_locality_moe.json").read_text(encoding="utf-8"))
    d9 = json.loads((RES / "exp_009_phase3_hysteresis.json").read_text(encoding="utf-8"))

    v8 = d8["results"]
    c16_0 = d9["models"]["paged_c16"]["tau_sweep"][0]
    c32_0 = d9["models"]["paged_c32"]["tau_sweep"][0]
    c32_15 = d9["models"]["paged_c32"]["tau_sweep"][1]
    c32_30 = d9["models"]["paged_c32"]["tau_sweep"][2]

    labels = [
        "Token MoE\n(Stock)",
        "Locality MoE\n(Soft Penalty)",
        "Semantic Paged\n(c=16, τ=0)",
        "Coarse Paged\n(c=32, τ=0)",
        "Hysteresis\n(c=32, τ=0.15)",
        "Full Lock\n(c=32, τ=0.30)",
    ]
    nvme_tok_s = [
        v8["token_moe"]["projected_102gb_32L"]["eff_tok_s_nvme"],
        v8["locality_moe"]["projected_102gb_32L"]["eff_tok_s_nvme"],
        c16_0["projected_102gb_3tier"]["nvme_only_tok_s"],
        c32_0["projected_102gb_3tier"]["nvme_only_tok_s"],
        c32_15["projected_102gb_3tier"]["nvme_only_tok_s"],
        c32_30["projected_102gb_3tier"]["nvme_only_tok_s"],
    ]
    tier3_tok_s = [
        v8["token_moe"]["projected_102gb_32L"]["eff_tok_s_pcie"],
        v8["locality_moe"]["projected_102gb_32L"]["eff_tok_s_pcie"],
        c16_0["projected_102gb_3tier"]["l2_plus_async_prefetch_tok_s"],
        c32_0["projected_102gb_3tier"]["l2_plus_async_prefetch_tok_s"],
        c32_15["projected_102gb_3tier"]["l2_plus_async_prefetch_tok_s"],
        c32_30["projected_102gb_3tier"]["l2_plus_async_prefetch_tok_s"],
    ]
    ppls = [
        v8["token_moe"]["val_ppl_all"],
        v8["locality_moe"]["val_ppl_all"],
        c16_0["val_ppl_all"],
        c32_0["val_ppl_all"],
        c32_15["val_ppl_all"],
        c32_30["val_ppl_all"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, nvme_tok_s, width=w, color="#38bdf8", label="Cold NVMe SSD (tok/s)")
    b2 = ax1.bar(x + w / 2, tier3_tok_s, width=w, color="#34d399", label="3-Tier RAM + Async Prefetch (tok/s)")
    ax1.set_title("Phase 3 (EXP-008/009): 102.4 GB Projected Consumer Throughput")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Effective Throughput (tok/s)")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    colors = ["#f87171", "#fb923c", "#38bdf8", "#34d399", "#a78bfa", "#c084fc"]
    ax2.scatter(tier3_tok_s, ppls, s=160, c=colors, edgecolors="#ffffff", linewidths=1.2, zorder=5)
    ax2.plot(tier3_tok_s, ppls, color="#94a3b8", linestyle="--", alpha=0.6, zorder=3)
    for lx, ly, name in zip(tier3_tok_s, ppls, labels):
        short = name.replace("\n", " ")
        offset_y = 0.05 if ly < 2.2 else -0.09
        ax2.annotate(short, (lx, ly), textcoords="offset points", xytext=(0, 9 if offset_y > 0 else -14),
                     ha="center", fontsize=8, color="#e2e8f0")
    ax2.set_title("Accuracy vs. Speed Pareto Frontier (Lower PPL is Better)")
    ax2.set_xlabel("3-Tier RAM + Async Prefetch Speed (tok/s)")
    ax2.set_ylabel("Validation Perplexity (Val PPL)")
    ax2.set_ylim(1.65, 2.60)
    ax2.grid(True, linestyle="--")

    plt.tight_layout()
    out = FIG_DIR / "fig1_phase3_pareto.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_real_14b_spine_healing() -> Path:
    d13 = json.loads((RES / "exp_013_colab_hard_paging.json").read_text(encoding="utf-8"))
    d14 = json.loads((RES / "exp_014_colab_page_healing_lora.json").read_text(encoding="utf-8"))

    r13 = d13["results"]
    r14 = d14["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)

    # Left: Validation PPL Recovery (log scale so 2283 -> 212 -> 38.95 vs 16.85 is crystal clear)
    cats = [
        "Stock 6/6\n(Unconstrained)",
        "K=2/6\nZero-Shot",
        "K=2/6\nRouter-Only",
        "K=2/6\nSpine-Healed",
        "K=1/6\nZero-Shot",
        "K=1/6\nRouter-Only",
        "K=1/6\nSpine-Healed",
    ]
    ppl_vals = [
        r13["unconstrained_6of6"]["val_ppl"],
        r13["hard_2page_zeroshot"]["val_ppl"],
        r13["hard_2page_adapted"]["val_ppl"],
        r14["hard_2page_spine_healed"]["val_ppl"],
        r13["hard_1page_zeroshot"]["val_ppl"],
        r13["hard_1page_adapted"]["val_ppl"],
        r14["hard_1page_spine_healed"]["val_ppl"],
    ]
    bar_colors = ["#94a3b8", "#f87171", "#fb923c", "#34d399", "#ef4444", "#f59e0b", "#22d3ee"]
    bars = ax1.bar(np.arange(len(cats)), ppl_vals, color=bar_colors, width=0.62)
    ax1.set_yscale("log")
    ax1.set_title("14.3B Qwen1.5-MoE: Self-Distilled Spine-Healing PPL Recovery\n(60 Routed SSD Experts 100% Frozen!)")
    ax1.set_xticks(np.arange(len(cats)))
    ax1.set_xticklabels(cats, fontsize=8.2)
    ax1.set_ylabel("Validation Perplexity (Log Scale, Lower is Better)")
    ax1.set_ylim(10, 5000)
    ax1.grid(axis="y", linestyle="--")
    for b, v in zip(bars, ppl_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: L1 Cache Misses per Sequence (24 layers)
    m_cats = ["Stock 6/6\n(Unconstrained)", "EXP-012\nSoft Penalty", "EXP-014 K=2/6\nSpine-Healed", "EXP-014 K=1/6\nSpine-Healed"]
    d12 = json.loads((RES / "exp_012_colab_moe.json").read_text(encoding="utf-8"))
    m_vals = [
        r13["unconstrained_6of6"]["mean_l1_misses_per_seq_all_layers"],
        d12["after"]["mean_l1_misses_per_seq_all_layers"],
        r14["hard_2page_spine_healed"]["mean_l1_misses_per_seq_all_layers"],
        r14["hard_1page_spine_healed"]["mean_l1_misses_per_seq_all_layers"],
    ]
    m_colors = ["#f87171", "#fb923c", "#34d399", "#22d3ee"]
    mbars = ax2.bar(np.arange(len(m_cats)), m_vals, color=m_colors, width=0.55)
    ax2.set_title("14.3B Qwen1.5-MoE: L1 Expert Cache Misses per 128 Tokens\n(25% VRAM Budget across 24 MoE Layers)")
    ax2.set_xticks(np.arange(len(m_cats)))
    ax2.set_xticklabels(m_cats, fontsize=8.8)
    ax2.set_ylabel("Mean L1 Cache Misses / Sequence")
    ax2.set_ylim(0, 8200)
    ax2.grid(axis="y", linestyle="--")
    base_m = m_vals[0]
    for b, v in zip(mbars, m_vals):
        ratio = base_m / v
        lbl = f"{v:.0f}\n({ratio:.1f}x less)" if ratio > 1.05 else f"{v:.0f}\n(1.0x)"
        ax2.text(b.get_x() + b.get_width() / 2, v + 150, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out = FIG_DIR / "fig2_real_14b_spine_healing.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_deepseek_gguf_streaming() -> Path:
    d10 = json.loads((RES / "exp_010_real_deepseek_paging.json").read_text(encoding="utf-8"))
    anat = d10["anatomy"]
    lv = d10["streaming_benchmark"]["live_measured"]
    cn = d10["streaming_benchmark"]["cold_nvme_calibrated_exp001"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=200)

    # Left: Weight Anatomy Donut / Pie
    sizes = [anat["spine_gb"], anat["routed_experts_gb"]]
    lbls = [
        f"Pinned Rachis Spine\n{anat['spine_gb']:.2f} GB ({100 - anat['routed_pct']:.1f}%)",
        f"64 Routed Experts (8 Pages)\n{anat['routed_experts_gb']:.2f} GB ({anat['routed_pct']:.1f}%)",
    ]
    ax1.pie(
        sizes,
        labels=lbls,
        colors=["#38bdf8", "#818cf8"],
        startangle=140,
        wedgeprops=dict(width=0.45, edgecolor="#0f172a", linewidth=2),
        textprops=dict(color="#f8fafc", fontsize=9.5, fontweight="bold"),
    )
    ax1.set_title("EXP-010: Real 10.31 GB GLM-4.7-Flash (deepseek2)\nFits Spine + 2 Pages = 3.60 GB <= 4 GB VRAM")

    # Right: Real Streaming Throughput
    s_labels = [
        "Scattered\nToken-MoE\n(Cold NVMe)",
        "Scattered\nToken-MoE\n(Live Read)",
        "Semantic Page\nChunk-32\n(Cold NVMe)",
        "Semantic Page\nChunk-32\n(Live L3)",
        "Semantic Page\nChunk-32\n(L2 Pinned RAM)",
    ]
    s_vals = [
        cn["eff_tok_s_scattered_cold_nvme"],
        lv["eff_tok_s_scattered_live"],
        cn["eff_tok_s_page_cold_nvme_chunk32"],
        lv["eff_tok_s_page_l3_live_chunk32"],
        lv["eff_tok_s_page_l2_ram_chunk32"],
    ]
    s_colors = ["#ef4444", "#f87171", "#38bdf8", "#22d3ee", "#34d399"]
    bars = ax2.bar(np.arange(len(s_labels)), s_vals, color=s_colors, width=0.58)
    ax2.set_title("RTX 4070 Super Live Streaming Speed (Peak VRAM = 3.07 GB)")
    ax2.set_xticks(np.arange(len(s_labels)))
    ax2.set_xticklabels(s_labels, fontsize=8.3)
    ax2.set_ylabel("Effective Throughput (tok/s)")
    ax2.set_ylim(0, 39)
    ax2.grid(axis="y", linestyle="--")
    for b, v in zip(bars, s_vals):
        sp = v / s_vals[0]
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}\n({sp:.1f}x)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    plt.tight_layout()
    out = FIG_DIR / "fig3_real_deepseek_gguf_streaming.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_runtime_and_hyperlora() -> Path:
    d1 = json.loads((RES / "exp_001_stage1_system.json").read_text(encoding="utf-8"))
    d6 = json.loads((RES / "exp_006_jit_compiler.json").read_text(encoding="utf-8"))
    d7 = json.loads((RES / "exp_007_hypernet.json").read_text(encoding="utf-8"))

    p1 = d1["exp_1_1_paging"]
    jit_s = d6["test_6_2_jit_compiler"]["compile_report"]["total_compile_ms"] / 1000.0
    h_micro_s = d7["test_7_3_out_of_span_and_init_ablation"]["six_step_ablation"]["subspace_scaled"]["total_ms"] / 1000.0
    h_zero_s = d7["test_7_1_latency"]["warm_zero_step_mean_ms"]["total_ms"] / 1000.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=200)

    # Left: 3-Tier Memory Hierarchy Latency (ms, log scale)
    t_lbls = ["L1 VRAM\nCache Hit", "L2 RAM\n(PCIe DMA)", "L3 NVMe SSD\n(Cold Load)", "Per-Token\n32-tok Thrash"]
    t_vals = [p1["l1_hit_ms"], p1["l2_to_l1_pcie_ms"], p1["l3_to_l1_cold_ms"], p1["per_token_32tok_thrash_io_ms"]]
    t_cols = ["#34d399", "#38bdf8", "#818cf8", "#ef4444"]
    b1 = ax1.bar(np.arange(len(t_lbls)), t_vals, color=t_cols, width=0.55)
    ax1.set_yscale("log")
    ax1.set_title("EXP-001: 3-Tier Semantic Page Latency (48.07 MB Page)")
    ax1.set_xticks(np.arange(len(t_lbls)))
    ax1.set_xticklabels(t_lbls, fontsize=8.8)
    ax1.set_ylabel("Transfer Latency (ms, Log Scale)")
    ax1.set_ylim(0.003, 4000)
    ax1.grid(axis="y", linestyle="--")
    for b, v in zip(b1, t_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.35, f"{v:.3g} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: On-the-Fly Skill Synthesis Latency (seconds)
    c_lbls = ["EXP-006\nTeacher JIT\n(Full Distill)", "EXP-007\nSubspace HyperInit\n(6-Step Novel Fact)", "EXP-007\nHyperLoRA QR-SVD\n(Zero-Step)"]
    c_vals = [jit_s, h_micro_s, h_zero_s]
    c_cols = ["#fb923c", "#38bdf8", "#34d399"]
    b2 = ax2.bar(np.arange(len(c_lbls)), c_vals, color=c_cols, width=0.52)
    ax2.set_title("EXP-006/007: On-the-Fly New Skill Compilation Speed")
    ax2.set_xticks(np.arange(len(c_lbls)))
    ax2.set_xticklabels(c_lbls, fontsize=8.8)
    ax2.set_ylabel("Total Compilation Time (seconds)")
    ax2.set_ylim(0, 23.5)
    ax2.grid(axis="y", linestyle="--")
    for b, v in zip(b2, c_vals):
        sp = jit_s / v
        lbl = f"{v:.2f} s\n({sp:.1f}x faster)" if sp > 1.1 else f"{v:.2f} s\n(1.0x)"
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out = FIG_DIR / "fig4_hyperlora_and_memory_tiers.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        make_fig1_phase3_pareto(),
        make_fig2_real_14b_spine_healing(),
        make_fig3_deepseek_gguf_streaming(),
        make_fig4_runtime_and_hyperlora(),
    ]
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
