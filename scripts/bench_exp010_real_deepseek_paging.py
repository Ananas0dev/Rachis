"""EXP-010: Phase 4 — Real DeepSeek2-Architecture (GLM-4.7-Flash) Paging Benchmark.

Analyzes the real 10.31 GB `GLM 4.7 Flash Heretic` (deepseek2, 47 layers, 64 experts/layer,
top-4 active) GGUF checkpoint stored locally in G:\\LMmodels (read-only):
  1. Verifies exact Spine (1.36 GB) vs. Routed Experts (8.94 GB) split & <= 4 GB VRAM budget.
  2. Extracts all 46 real F32 layer routers and clusters 64 experts -> 8 Semantic Pages.
  3. Measures Clustered vs. Random expert page capture & pages touched per token.
  4. Benchmarks real file-to-GPU streaming (scattered token-MoE vs. contiguous Semantic Pages)
     on NVIDIA RTX 4070 Super.

Outputs: g:/AItmp/results/exp_010_real_deepseek_paging.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from gguf import GGUFReader

from rachis.config import RachisConfig
from rachis.phase4_gguf_pager import (
    DEFAULT_GLM47_GGUF,
    benchmark_real_gguf_streaming,
    cluster_experts_into_pages,
    evaluate_router_page_locality,
    extract_layer_routers,
    inspect_deepseek_gguf,
    random_balanced_pages,
)


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== EXP-010: Real DeepSeek2-Arch (GLM-4.7-Flash) Anatomy & Paging ===")
    anatomy = inspect_deepseek_gguf(DEFAULT_GLM47_GGUF, num_pages=8)
    print(
        f"Model={anatomy['model_name']} ({anatomy['architecture']}, {anatomy['size_label']}) | "
        f"Total={anatomy['file_size_bytes']/1e9:.2f} GB | "
        f"Spine={anatomy['spine_gb']} GB | Experts={anatomy['routed_experts_gb']} GB ({anatomy['routed_pct']}%)"
    )
    print(
        f"Semantic Pages: P=8 x 8 experts ({anatomy['one_semantic_page_gb']} GB/page) | "
        f"Spine+1Page={anatomy['spine_plus_1_page_gb']} GB (<=4GB={anatomy['fits_4gb_budget_with_1_page']}) | "
        f"Spine+2Pages={anatomy['spine_plus_2_pages_gb']} GB (<=4GB={anatomy['fits_4gb_budget_with_2_pages']})"
    )

    reader = GGUFReader(DEFAULT_GLM47_GGUF)
    print("\n--- Extracting 46 Layer Routers & Clustering 64 Experts -> 8 Semantic Pages ---")
    routers = extract_layer_routers(reader)
    page_maps = [cluster_experts_into_pages(w, num_pages=8, seed=42 + L) for L, w, _ in routers]
    random_maps = [random_balanced_pages(num_experts=64, num_pages=8, seed=100 + L) for L, _, _ in routers]

    locality = evaluate_router_page_locality(
        routers=routers,
        page_maps=page_maps,
        random_maps=random_maps,
        num_pages=8,
        top_k=anatomy["top_k"],
        n_queries=512,
    )
    cl = locality["clustered_pages"]
    rd = locality["random_pages"]
    print(
        f"Clustered: intra_cos={cl['intra_page_cosine_sim']} (inter={cl['inter_page_cosine_sim']}) | "
        f"Top1-Page={cl['top1_page_hit_rate_pct']}% | Top2-Pages={cl['top2_pages_hit_rate_pct']}% | "
        f"Pages/tok={cl['mean_pages_touched_per_token']}"
    )
    print(
        f"Random:    intra_cos={rd['intra_page_cosine_sim']} (inter={rd['inter_page_cosine_sim']}) | "
        f"Top1-Page={rd['top1_page_hit_rate_pct']}% | Top2-Pages={rd['top2_pages_hit_rate_pct']}% | "
        f"Pages/tok={rd['mean_pages_touched_per_token']}"
    )

    print("\n--- Benchmarking Live GGUF -> RTX 4070 Super Streaming (chunk=32) ---")
    streaming = benchmark_real_gguf_streaming(
        gguf_path=DEFAULT_GLM47_GGUF,
        reader=reader,
        num_pages=8,
        chunk_size=32,
        device=device,
    )
    lv = streaming["live_measured"]
    cn = streaming["cold_nvme_calibrated_exp001"]
    print(
        f"Peak VRAM={streaming['peak_gpu_vram_mb']} MB (<=4096={streaming['fits_4gb_vram_cap']}) | "
        f"Scattered/tok={streaming['scattered_bytes_per_token_mb']} MB | "
        f"PageBurst/32tok={streaming['semantic_page_bytes_mb']} MB"
    )
    print(
        f"Live Measured: scattered={lv['scattered_total_ms_per_tok']}ms/tok ({lv['eff_tok_s_scattered_live']} tok/s) | "
        f"Page L3={lv['page_total_ms_per_chunk']}ms/32tok ({lv['eff_tok_s_page_l3_live_chunk32']} tok/s) | "
        f"Page L2 RAM H2D={lv['page_h2d_ms']}ms/32tok ({lv['eff_tok_s_page_l2_ram_chunk32']} tok/s)"
    )
    print(
        f"Cold NVMe (EXP-001 G: 1135.6 MB/s): scattered={cn['eff_tok_s_scattered_cold_nvme']} tok/s | "
        f"Page L3 NVMe={cn['eff_tok_s_page_cold_nvme_chunk32']} tok/s ({cn['speedup_page_cold_nvme_vs_scattered']}x) | "
        f"Page L2 RAM vs Cold={cn['speedup_page_l2_ram_vs_scattered_cold']}x"
    )

    out = {
        "experiment": "EXP-010",
        "title": "Real DeepSeek2-Architecture (GLM-4.7-Flash) Weight Anatomy, Clustering & GGUF Paging",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "gguf_path": DEFAULT_GLM47_GGUF,
        "anatomy": anatomy,
        "router_clustering_locality": locality,
        "streaming_benchmark": streaming,
    }
    out_path = ROOT / "results" / "exp_010_real_deepseek_paging.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-010 results to {out_path}")


if __name__ == "__main__":
    main()
