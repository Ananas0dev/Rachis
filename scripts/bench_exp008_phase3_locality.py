"""EXP-008: Phase 3 — Locality-Trained Semantic Paging vs. Standard Token-Level MoE.

Compares 4 apples-to-apples models on the exact same 8-domain + topic-pivot corpus:
  1. dense_small        (~2.2M total & active params)
  2. token_moe          (16 experts/layer, top-2 active, lambda_loc=0.0)
  3. locality_moe       (16 experts/layer, top-2 active, segment locality lambda_loc=0.50)
  4. semantic_paged_moe (4 contiguous Semantic Pages x 4 experts/page, chunk=16)

Measures validation PPL (single-domain & topic-pivot), expert switch rate,
LRU L1 cache misses (at 25% VRAM capacity), and hardware-grounded 102 GB
consumer-PC throughput projections using EXP-001 NVMe/PCIe measurements.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from rachis.config import RachisConfig
from rachis.phase3_data import build_phase3_dataset
from rachis.phase3_moe import Phase3Transformer, simulate_cache_and_locality


def count_params(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    return {"total_params": int(total)}


def train_variant(
    variant: str,
    dataset,
    device: str,
    steps: int = 350,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> tuple[Phase3Transformer, float]:
    torch.manual_seed(1234)
    model = Phase3Transformer(vocab_size=dataset.tokenizer.vocab_size, variant=variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    n_train = dataset.train_x.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(777)

    model.train()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(steps):
        perm = torch.randint(0, n_train, (batch_size,), generator=gen)
        xb = dataset.train_x[perm].to(device)
        yb = dataset.train_y[perm].to(device)

        logits, aux_loss, _ = model(xb)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
        loss = ce + aux_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    return model, train_s


@torch.no_grad()
def evaluate_variant(variant: str, model: Phase3Transformer, dataset, device: str) -> dict:
    model.eval()
    vx = dataset.val_x.to(device)
    vy = dataset.val_y.to(device)

    logits_all = []
    traces_all = []
    ce_losses = []
    for i in range(0, vx.shape[0], 50):
        xb = vx[i : i + 50]
        yb = vy[i : i + 50]
        logits, _, trace = model(xb)
        per_tok = F.cross_entropy(
            logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none"
        ).view(xb.shape[0], xb.shape[1])
        ce_losses.append(per_tok.mean(dim=1).cpu())
        logits_all.append(logits.cpu())
        if trace is not None:
            traces_all.append(trace.cpu())

    seq_losses = torch.cat(ce_losses, dim=0)
    single_mask = torch.tensor([k == "single" for k in dataset.val_kinds])
    pivot_mask = torch.tensor([k == "pivot" for k in dataset.val_kinds])

    all_ce = float(seq_losses.mean().item())
    single_ce = float(seq_losses[single_mask].mean().item())
    pivot_ce = float(seq_losses[pivot_mask].mean().item())

    result = {
        "variant": variant,
        "total_params": count_params(model)["total_params"],
        "val_ce_all": round(all_ce, 4),
        "val_ppl_all": round(math.exp(all_ce), 2),
        "val_ppl_single": round(math.exp(single_ce), 2),
        "val_ppl_pivot": round(math.exp(pivot_ce), 2),
    }

    if traces_all:
        full_trace = torch.cat(traces_all, dim=0)  # (N, L, T, K)
        is_paged = variant == "semantic_paged_moe"
        stats_all = simulate_cache_and_locality(full_trace, is_paged=is_paged)
        stats_single = simulate_cache_and_locality(full_trace[single_mask], is_paged=is_paged)
        stats_pivot = simulate_cache_and_locality(full_trace[pivot_mask], is_paged=is_paged)

        # Grounded 102.4 GB sparse model projection (32 layers x 16 experts x 200 MB/expert)
        # Using measured EXP-001 I/O rates: L3 NVMe = 42.33 ms / 48.07 MB (0.8806 ms/MB)
        layer_scale = 32.0 / 4.0
        ms_per_mb_nvme = 42.33 / 48.07
        ms_per_mb_pcie = 21.44 / 48.07
        expert_mb = 200.0
        if is_paged:
            # 1 page fault fetches 4 contiguous experts = 800 MB
            io_bytes_mb = stats_all.mean_page_faults_per_seq * layer_scale * (4.0 * expert_mb)
        else:
            io_bytes_mb = stats_all.mean_l1_misses_per_seq * layer_scale * expert_mb

        nvme_stall_ms = io_bytes_mb * ms_per_mb_nvme
        pcie_stall_ms = io_bytes_mb * ms_per_mb_pcie
        base_compute_ms = (128.0 / 35.0) * 1000.0  # ~35 tok/s consumer GPU compute baseline
        eff_tok_s_nvme = 128.0 / ((base_compute_ms + nvme_stall_ms) / 1000.0)
        eff_tok_s_pcie = 128.0 / ((base_compute_ms + pcie_stall_ms) / 1000.0)

        result.update(
            {
                "switch_rate_pct_all": stats_all.switch_rate_pct,
                "page_switch_rate_pct_all": stats_all.page_switch_rate_pct,
                "page_switch_rate_pct_single": stats_single.page_switch_rate_pct,
                "page_switch_rate_pct_pivot": stats_pivot.page_switch_rate_pct,
                "switch_rate_pct_single": stats_single.switch_rate_pct,
                "switch_rate_pct_pivot": stats_pivot.switch_rate_pct,
                "mean_unique_experts_per_layer": stats_all.mean_unique_experts_per_layer,
                "mean_l1_misses_per_seq_4L": stats_all.mean_l1_misses_per_seq,
                "mean_page_faults_per_seq_4L": stats_all.mean_page_faults_per_seq,
                "global_unique_experts_used": stats_all.global_unique_experts_used,
                "projected_102gb_32L": {
                    "io_traffic_mb_per_128tok": round(io_bytes_mb, 1),
                    "nvme_io_stall_ms": round(nvme_stall_ms, 1),
                    "pcie_io_stall_ms": round(pcie_stall_ms, 1),
                    "eff_tok_s_nvme": round(eff_tok_s_nvme, 2),
                    "eff_tok_s_pcie": round(eff_tok_s_pcie, 2),
                },
            }
        )
    return result


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== Building Phase 3 Multi-Domain + Topic-Pivot Corpus ===")
    dataset = build_phase3_dataset(train_samples=1600, val_samples=200, seq_len=128)
    print(
        f"Vocab={dataset.tokenizer.vocab_size}, Train={dataset.train_x.shape}, "
        f"Val={dataset.val_x.shape} (100 single + 100 topic-pivot) | Device={device}"
    )

    variants = ("dense_small", "token_moe", "locality_moe", "semantic_paged_moe")
    results = {}

    for variant in variants:
        print(f"\n=== Training {variant} (500 steps) ===")
        model, train_s = train_variant(variant, dataset, device=device, steps=500)
        eval_res = evaluate_variant(variant, model, dataset, device=device)
        eval_res["train_time_s"] = round(train_s, 2)
        results[variant] = eval_res

        extra = ""
        if "switch_rate_pct_all" in eval_res:
            proj = eval_res["projected_102gb_32L"]
            extra = (
                f" | io_switch={eval_res['page_switch_rate_pct_all']}% "
                f"(single={eval_res['page_switch_rate_pct_single']}%, pivot={eval_res['page_switch_rate_pct_pivot']}%) "
                f"| uniq_exp={eval_res['mean_unique_experts_per_layer']}/16 "
                f"| global_used={eval_res['global_unique_experts_used']}/16 "
                f"| L1_misses={eval_res['mean_l1_misses_per_seq_4L']} "
                f"| faults={eval_res['mean_page_faults_per_seq_4L']} "
                f"| 102GB_NVMe={proj['eff_tok_s_nvme']} tok/s"
            )
        print(
            f"  [{variant}] time={train_s:.1f}s | PPL={eval_res['val_ppl_all']} "
            f"(single={eval_res['val_ppl_single']}, pivot={eval_res['val_ppl_pivot']}){extra}"
        )
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    out_path = cfg.results_dir / "exp_008_phase3_locality_moe.json"
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "EXP-008",
                "vocab_size": dataset.tokenizer.vocab_size,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved EXP-008 report -> {out_path}")


if __name__ == "__main__":
    main()
