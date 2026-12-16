"""EXP-009: Phase 3 — Hysteresis Page-Locking + Coarse Chunking + 3-Tier RAM & Async Prefetch.

Tests whether adding inference-time hysteresis page-locking (holding the active
Semantic Page unless a competing page exceeds its probability by > tau) and coarser
chunk granularity (chunk_size=16 vs. chunk_size=32) reduces NVMe/PCIe page thrashing
without sacrificing validation perplexity on single-domain or topic-pivot sequences.

Outputs: g:/AItmp/results/exp_009_phase3_hysteresis.json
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
from rachis.phase3_moe import (
    Phase3Transformer,
    project_102gb_3tier,
    simulate_cache_and_locality,
)

TAUS = (0.0, 0.15, 0.30, 0.45, 0.65, 0.90)
TOKEN_MOE_NVME_TOK_S = 0.11  # EXP-008 measured baseline


def train_paged_model(
    chunk_size: int,
    dataset,
    device: str,
    steps: int = 500,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> tuple[Phase3Transformer, float]:
    torch.manual_seed(1234)
    model = Phase3Transformer(
        vocab_size=dataset.tokenizer.vocab_size,
        variant="semantic_paged_moe",
        chunk_size=chunk_size,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    n_train = dataset.train_x.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(777)

    model.train()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(steps):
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
def evaluate_with_hysteresis(
    model: Phase3Transformer,
    chunk_size: int,
    tau: float,
    dataset,
    device: str,
) -> dict:
    model.eval()
    vx = dataset.val_x.to(device)
    vy = dataset.val_y.to(device)

    traces_all = []
    ce_losses = []
    for i in range(0, vx.shape[0], 50):
        xb = vx[i : i + 50]
        yb = vy[i : i + 50]
        logits, _, trace = model(xb, hysteresis_margin=tau)
        per_tok = F.cross_entropy(
            logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none"
        ).view(xb.shape[0], xb.shape[1])
        ce_losses.append(per_tok.mean(dim=1).cpu())
        if trace is not None:
            traces_all.append(trace.cpu())

    seq_losses = torch.cat(ce_losses, dim=0)
    single_mask = torch.tensor([k == "single" for k in dataset.val_kinds])
    pivot_mask = torch.tensor([k == "pivot" for k in dataset.val_kinds])

    all_ce = float(seq_losses.mean().item())
    single_ce = float(seq_losses[single_mask].mean().item())
    pivot_ce = float(seq_losses[pivot_mask].mean().item())

    full_trace = torch.cat(traces_all, dim=0)
    stats_all = simulate_cache_and_locality(full_trace, is_paged=True, chunk_size=chunk_size)
    stats_single = simulate_cache_and_locality(
        full_trace[single_mask], is_paged=True, chunk_size=chunk_size
    )
    stats_pivot = simulate_cache_and_locality(
        full_trace[pivot_mask], is_paged=True, chunk_size=chunk_size
    )

    proj = project_102gb_3tier(
        mean_page_faults_4l=stats_all.mean_page_faults_per_seq,
        chunk_size=chunk_size,
        is_paged=True,
    )

    return {
        "chunk_size": chunk_size,
        "hysteresis_margin": tau,
        "val_ce_all": round(all_ce, 4),
        "val_ppl_all": round(math.exp(all_ce), 2),
        "val_ppl_single": round(math.exp(single_ce), 2),
        "val_ppl_pivot": round(math.exp(pivot_ce), 2),
        "switch_rate_pct_all": stats_all.switch_rate_pct,
        "page_switch_rate_pct_all": stats_all.page_switch_rate_pct,
        "page_switch_rate_pct_single": stats_single.page_switch_rate_pct,
        "page_switch_rate_pct_pivot": stats_pivot.page_switch_rate_pct,
        "mean_unique_experts_per_layer": stats_all.mean_unique_experts_per_layer,
        "mean_l1_misses_per_seq_4L": stats_all.mean_l1_misses_per_seq,
        "mean_page_faults_per_seq_4L": stats_all.mean_page_faults_per_seq,
        "global_unique_experts_used": stats_all.global_unique_experts_used,
        "projected_102gb_3tier": proj,
        "speedup_vs_token_moe_nvme": round(proj["nvme_only_tok_s"] / TOKEN_MOE_NVME_TOK_S, 1),
        "speedup_vs_token_moe_l2_async": round(
            proj["l2_plus_async_prefetch_tok_s"] / TOKEN_MOE_NVME_TOK_S, 1
        ),
    }


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== EXP-009: Hysteresis Page-Locking + Coarse Chunking + 3-Tier RAM ===")
    dataset = build_phase3_dataset(train_samples=1600, val_samples=200, seq_len=128)
    print(
        f"Vocab={dataset.tokenizer.vocab_size}, Train={dataset.train_x.shape}, "
        f"Val={dataset.val_x.shape} (100 single + 100 pivot) | Device={device}"
    )

    models_summary: dict[str, dict] = {}
    for label, chunk_size in (("paged_c16", 16), ("paged_c32", 32)):
        print(f"\n--- Training {label} (chunk_size={chunk_size}, 500 steps) ---")
        model, train_s = train_paged_model(chunk_size=chunk_size, dataset=dataset, device=device)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trained {label} in {train_s:.2f}s | params={total_params:,}")

        sweep = []
        for tau in TAUS:
            res = evaluate_with_hysteresis(
                model=model,
                chunk_size=chunk_size,
                tau=tau,
                dataset=dataset,
                device=device,
            )
            sweep.append(res)
            p = res["projected_102gb_3tier"]
            print(
                f"  tau={tau:.2f} | PPL(all={res['val_ppl_all']}, single={res['val_ppl_single']}, pivot={res['val_ppl_pivot']}) "
                f"| switch={res['page_switch_rate_pct_all']}% | faults={res['mean_page_faults_per_seq_4L']} "
                f"| global={res['global_unique_experts_used']}/16 "
                f"| NVMe={p['nvme_only_tok_s']} | L2_50%={p['l2_ram_50pct_tok_s']} "
                f"| L2+Async={p['l2_plus_async_prefetch_tok_s']} tok/s"
            )

        models_summary[label] = {
            "chunk_size": chunk_size,
            "total_params": int(total_params),
            "train_time_s": round(train_s, 2),
            "tau_sweep": sweep,
        }

    out = {
        "experiment": "EXP-009",
        "title": "Hysteresis Page-Locking + Coarse Chunking + 3-Tier RAM & Async Prefetch",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "token_moe_baseline_nvme_tok_s": TOKEN_MOE_NVME_TOK_S,
        "taus_tested": list(TAUS),
        "models": models_summary,
    }
    out_path = ROOT / "results" / "exp_009_phase3_hysteresis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-009 results to {out_path}")


if __name__ == "__main__":
    main()
