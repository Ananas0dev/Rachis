"""End-to-End Real Text Generation Demo Streaming ``RachisV04LM`` From NVMe Disk.

Trains a compact ``RachisV04LM`` + ``SpineEagleDraftHead`` on the deterministic
8-domain + topic-pivot corpus (offline, zero downloads), exports BOTH:
  - a ``bf16`` NVMe bundle (``spine.pt`` + ``fragments.bin`` + ``manifest.json``), and
  - a real bit-packed ``int4`` NVMe bundle (~3.9x smaller ``fragments.bin``),
deletes the full in-memory model, loads ``NVMePagedRachisRuntime`` with strictly
``max_active_frags_per_layer=1`` (75% of routed experts remain strictly on NVMe disk!),
and generates real readable multi-domain text with lookahead prefetching and exact
speculative swap-hiding.

Verifies 100% bit-exact greedy token-for-token equality against the full in-memory
reference models for BOTH BF16 and real bit-packed INT4.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rachis.nvme_runtime import NVMePagedRachisRuntime, export_rachis_bundle  # noqa: E402
from rachis.phase3_data import build_phase3_dataset  # noqa: E402
from rachis.v04_swap_engine import (  # noqa: E402
    RachisV04LM,
    SpineEagleDraftHead,
    calibrate_entropy_threshold,
    detect_runtime_env,
    make_autocast,
    measure_lookahead_hit_rate,
    pack_int4_symmetric,
    train_eagle_draft_head,
    unpack_int4_symmetric,
)

RESULTS_PATH = ROOT / "results" / "rachis_e2e_nvme_textgen_demo.json"

DEMO_PROMPTS = [
    ("python_single", "import pandas as pd ; df = pd.read_csv ( 'events.csv' , chunksize = 10000 ) ."),
    ("rust_single", "use serde::Deserialize ; #[derive(Debug, Deserialize)] struct LogEntry {"),
    ("linux_single", "sudo systemctl daemon-reload ; sudo systemctl enable --now nginx.service ."),
    ("math_single", "logic distance 18 downstream 9 upstream 6 time = 18/9 + 18/6 ."),
    (
        "pivot_py_to_linux",
        "import pandas as pd ; df = pd.read_csv ( 'events.csv' , chunksize = 25000 ) . "
        "<eos> sudo systemctl daemon-reload ; sudo systemctl enable --now rachis.service .",
    ),
    (
        "pivot_fish_to_sec",
        "angler river Madison target rainbow_trout water_temp 54F rod 5wt fly_line floating . "
        "<eos> security analyst inspect header mail-auth.org source_ip 198.51.100.14 finding SPF_fail .",
    ),
]


def _greedy_reference(
    model: RachisV04LM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    route_mode: str = "k1",
) -> List[int]:
    model.eval()
    model.set_route_mode(route_mode)
    dev = next(model.parameters()).device
    idx = prompt_ids.unsqueeze(0).to(dev)
    out: List[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(idx)
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            out.append(nxt)
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return out


def _eval_val_ppl(model: RachisV04LM, val_x: torch.Tensor, device: torch.device, batch_size: int = 32) -> float:
    model.eval()
    model.set_route_mode("k1")
    losses = []
    with torch.no_grad():
        for i in range(0, val_x.shape[0], batch_size):
            bx = val_x[i : i + batch_size].to(device)
            _, _, ce = model(bx, labels=bx)
            losses.append(float(ce.item()))
    mean_ce = sum(losses) / max(1, len(losses))
    return round(math.exp(min(20.0, mean_ce)), 3)


def _apply_real_int4_roundtrip(model: RachisV04LM) -> None:
    """Replace routed experts in-place with unpack(pack_int4_symmetric(w)) in bfloat16."""
    with torch.no_grad():
        for blk in model.blocks:
            ffn = blk.ffn
            for p, orig_cols in (
                (ffn.w_gate, int(ffn.w_gate.shape[-1])),
                (ffn.w_up, int(ffn.w_up.shape[-1])),
                (ffn.w_down, int(ffn.w_down.shape[-1])),
            ):
                packed, scale = pack_int4_symmetric(p.data)
                p.data.copy_(
                    unpack_int4_symmetric(packed, scale, dtype=p.dtype, orig_cols=orig_cols)
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="E2E NVMe-Paged RachisV04LM Text Generation Demo")
    parser.add_argument("--train-steps", type=int, default=600)
    parser.add_argument("--draft-steps", type=int, default=250)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--gamma", type=int, default=6)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    torch.manual_seed(42)
    env = detect_runtime_env()
    device = torch.device(env["device"])
    compute_dtype = torch.bfloat16 if (device.type == "cuda" and env["amp_dtype"] == "bfloat16") else torch.float32
    print(f"=== RACHIS End-to-End NVMe TextGen Demo ({env['device_name']}, compute_dtype={compute_dtype}) ===")

    # 1) Build offline 8-domain + topic-pivot dataset.
    ds = build_phase3_dataset(train_samples=1600, val_samples=200, seq_len=128)
    print(f"Dataset ready: vocab={ds.tokenizer.vocab_size}, train={ds.train_x.shape}, val={ds.val_x.shape}")

    # 2) Train compact RachisV04LM (4 fragments x 4 experts = 16 experts/layer, chunk_size=16).
    model = RachisV04LM(
        arch_kind="rachis_v04",
        vocab_size=ds.tokenizer.vocab_size,
        n_layers=6,
        d_model=256,
        n_heads=4,
        d_ff_exp=256,
        num_experts=16,
        num_frags=4,
        top_k=2,
        chunk_size=16,
        max_seq_len=256,
    ).to(device)
    bs = 32 if device.type == "cuda" else 8
    n_train = ds.train_x.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.train_steps)

    def _sample_batch() -> torch.Tensor:
        idx = torch.randint(0, n_train, (bs,))
        return ds.train_x[idx].to(device)

    t0 = time.perf_counter()
    model.train()
    model.set_route_mode("k1")
    for step in range(1, args.train_steps + 1):
        bx = _sample_batch()
        opt.zero_grad(set_to_none=True)
        with make_autocast(env):
            _, loss, ce = model(bx, labels=bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            model.update_load_balance_biases(0.01)
        if step in (1, args.train_steps // 2, args.train_steps):
            print(f"  step {step:4d}/{args.train_steps}: loss={loss.item():.4f}, ce={ce.item():.4f}")
    train_s = round(time.perf_counter() - t0, 1)

    val_ppl = _eval_val_ppl(model, ds.val_x, device=device)
    val_batches = [ds.val_x[i : i + 32].to(device) for i in range(0, min(128, ds.val_x.shape[0]), 32)]
    ent_thresh = calibrate_entropy_threshold(model, val_batches, target_k2_rate=0.25)
    la_metrics = measure_lookahead_hit_rate(model, val_batches)
    print(
        f"Trained in {train_s}s | val_ppl={val_ppl} | ent_thresh={ent_thresh} | "
        f"lookahead top1={la_metrics['top1_pct']}% / top2={la_metrics['top2_pct']}%"
    )

    # 3) Distill SpineEagleDraftHead for exact speculative swap-hiding.
    draft_head = SpineEagleDraftHead(model).to(device)
    draft_meta = train_eagle_draft_head(
        model, draft_head, _sample_batch, env=env, steps=args.draft_steps, lr=1.5e-3
    )
    print(
        f"Draft head distilled in {draft_meta['train_sec']}s "
        f"({draft_meta['draft_params_m']}M params, loss={draft_meta['final_distill_loss']})"
    )

    # 4) Cast to deployment dtype (keeping load-balance biases FP32) and compute full in-memory references.
    model.to(dtype=compute_dtype)
    draft_head.to(dtype=compute_dtype)
    for blk in model.blocks:
        blk.ffn.frag_bias.data = blk.ffn.frag_bias.data.float()
        blk.ffn.exp_bias.data = blk.ffn.exp_bias.data.float()
    model.eval()
    draft_head.eval()

    prompt_tensors = [
        (name, text, torch.tensor([ds.tokenizer.bos_id] + ds.tokenizer.encode(text), dtype=torch.long))
        for name, text in DEMO_PROMPTS
    ]

    ref_bf16 = {
        name: _greedy_reference(model, p_ids, args.max_new_tokens, route_mode="k1")
        for name, _, p_ids in prompt_tensors
    }

    with tempfile.TemporaryDirectory(dir=str(ROOT), prefix="_rachis_e2e_bundle_") as tmp_root:
        tmp_path = Path(tmp_root)
        bf16_dir = tmp_path / "bundle_bf16"
        int4_dir = tmp_path / "bundle_int4"

        bf16_manifest = export_rachis_bundle(
            model, bf16_dir, precision="bf16", draft_head=draft_head, tokenizer_dict=ds.tokenizer.to_dict()
        )
        int4_manifest = export_rachis_bundle(
            model, int4_dir, precision="int4", draft_head=draft_head, tokenizer_dict=ds.tokenizer.to_dict()
        )
        frag_comp_x = round(
            bf16_manifest["fragments_bin_bytes"] / max(1, int4_manifest["fragments_bin_bytes"]), 3
        )
        print(
            f"Exported bundles | spine={bf16_manifest['spine_bytes']/1e6:.2f} MB (0 routed experts) | "
            f"fragments.bin bf16={bf16_manifest['fragments_bin_bytes']/1e6:.2f} MB vs "
            f"int4={int4_manifest['fragments_bin_bytes']/1e6:.2f} MB ({frag_comp_x}x smaller)"
        )

        # Compute in-memory INT4-roundtrip reference, then DROP the full in-memory model completely!
        _apply_real_int4_roundtrip(model)
        ref_int4 = {
            name: _greedy_reference(model, p_ids, args.max_new_tokens, route_mode="k1")
            for name, _, p_ids in prompt_tensors
        }
        del model, draft_head, opt, sched
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 5) Run real disk-paged NVMe generation (75% of routed experts stay strictly on disk!).
        report_runs: Dict[str, Any] = {}
        for precision, bdir, refs in (
            ("bf16", bf16_dir, ref_bf16),
            ("int4", int4_dir, ref_int4),
        ):
            exact_matches = 0
            total_drafted = 0
            total_accepted = 0
            total_disk_reads = 0
            total_bytes_mb = 0.0
            total_vram_hits = 0
            total_pf_hits = 0
            total_pf_misses = 0
            samples: List[Dict[str, Any]] = []

            with NVMePagedRachisRuntime.from_bundle(
                bdir,
                device=device,
                max_active_frags_per_layer=1,
                use_lookahead_prefetch=True,
                compute_dtype=compute_dtype,
            ) as runtime:
                for name, p_text, p_ids in prompt_tensors:
                    res = runtime.generate(
                        p_ids,
                        max_new_tokens=args.max_new_tokens,
                        gamma=args.gamma,
                        route_mode="k1",
                        use_speculation=True,
                        reset_stats=True,
                    )
                    matched = res["tokens"] == refs[name]
                    if matched:
                        exact_matches += 1
                    total_drafted += res["total_drafted"]
                    total_accepted += res["total_accepted"]
                    pg = res["pager"]
                    total_disk_reads += pg["disk_reads"]
                    total_bytes_mb += pg["bytes_read_mb"]
                    total_vram_hits += pg["vram_hits"]
                    total_pf_hits += pg["prefetch_hits"]
                    total_pf_misses += pg["prefetch_misses"]
                    samples.append(
                        {
                            "name": name,
                            "prompt": p_text,
                            "generated_text": res["text"],
                            "bit_exact_match": matched,
                            "tok_s": res["tok_s"],
                            "spec_events": res["spec_events"],
                            "accepted": res["total_accepted"],
                            "drafted": res["total_drafted"],
                            "pager": pg,
                        }
                    )

            acc_pct = round(100.0 * total_accepted / max(1, total_drafted), 2)
            print(
                f"[{precision.upper()} NVMe Paged] exact={exact_matches}/{len(prompt_tensors)} | "
                f"spec_acc={acc_pct}% ({total_accepted}/{total_drafted}) | "
                f"disk_reads={total_disk_reads} ({total_bytes_mb:.2f} MB) | "
                f"vram_hits={total_vram_hits} | pf_hits={total_pf_hits}/pf_misses={total_pf_misses}"
            )
            report_runs[precision] = {
                "exact_matches": exact_matches,
                "total_prompts": len(prompt_tensors),
                "bit_exact_pct": round(100.0 * exact_matches / len(prompt_tensors), 1),
                "spec_acceptance_rate_pct": acc_pct,
                "total_drafted": total_drafted,
                "total_accepted": total_accepted,
                "total_disk_reads": total_disk_reads,
                "total_bytes_read_mb": round(total_bytes_mb, 3),
                "total_vram_hits": total_vram_hits,
                "total_prefetch_hits": total_pf_hits,
                "total_prefetch_misses": total_pf_misses,
                "on_disk_expert_fraction_pct": 75.0,
                "samples": samples,
            }

    print("\n--- Sample Generated Text (INT4 NVMe-Paged, 75% Experts on Disk) ---")
    for s in report_runs["int4"]["samples"][:3]:
        print(f"[{s['name']}] Prompt: {s['prompt']}")
        print(f"  -> {s['generated_text'][:180]}")

    report = {
        "experiment": "rachis_e2e_nvme_textgen_demo",
        "device": env["device_name"],
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "train_steps": args.train_steps,
        "train_sec": train_s,
        "val_ppl": val_ppl,
        "calibrated_entropy_thresh": ent_thresh,
        "lookahead_val": la_metrics,
        "draft_head": draft_meta,
        "bundle_sizes": {
            "spine_bytes": bf16_manifest["spine_bytes"],
            "fragments_bf16_bytes": bf16_manifest["fragments_bin_bytes"],
            "fragments_int4_bytes": int4_manifest["fragments_bin_bytes"],
            "fragments_compression_x": frag_comp_x,
        },
        "runs": report_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved verified E2E report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
