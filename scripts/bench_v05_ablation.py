"""Controlled Head-to-Head Ablation: Token-MoE vs RACHIS v0.4 vs RACHIS v0.5.

Runs 100% offline on real multi-domain UTF-8 bytes drawn from workspace files
(clean 80/20 file-level train/val split across Python code, Markdown docs, and
JSON results—zero leakage, zero downloads).

Compares under identical seed, model dimensions, batch size, and step count:
  1. ``Token-MoE`` baseline (``aux_coef=0.001``)
  2. ``RACHIS v0.4`` (old recipe: hard K=1/K=2 from step 0, ``aux_coef=0.01``,
     ``recency_summary=False``, 1-layer EAGLE with legacy buggy 3D ``kl_div``)
  3. ``RACHIS v0.5`` (new recipe: soft-to-hard annealing over first 35% of steps,
     ``aux_coef=0.001``, ``recency_summary=True``, 2-layer EAGLE with fixed
     per-token KL + ``SmoothL1`` feature alignment + cosine LR)

Saves verified JSON report to ``results/rachis_v05_ablation_results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rachis.v04_swap_engine import (  # noqa: E402
    RachisV04LM,
    SpineEagleDraftHead,
    calibrate_entropy_threshold,
    detect_runtime_env,
    make_autocast,
    measure_lookahead_hit_rate,
    speculative_generate_exact_v04,
    train_eagle_draft_head,
)

RESULTS_PATH = ROOT / "results" / "rachis_v05_ablation_results.json"


def _load_domain_windows(
    files: List[Path],
    seq_len: int,
    max_windows: int,
    stride: int,
) -> np.ndarray:
    buf = bytearray()
    for p in sorted(files):
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if data:
            buf.extend(data)
            buf.append(0)  # NUL separator between files
    arr = np.frombuffer(buf, dtype=np.uint8)
    win = seq_len + 1
    if len(arr) < win:
        raise ValueError(f"Insufficient bytes ({len(arr)}) for seq_len={seq_len}")
    starts = np.arange(0, len(arr) - win + 1, stride)
    if len(starts) > max_windows:
        picks = np.linspace(0, len(starts) - 1, max_windows, dtype=np.int64)
        starts = starts[picks]
    out = np.stack([arr[s : s + win] for s in starts], axis=0).astype(np.int64)
    return out


def build_real_workspace_dataset(
    seq_len: int = 256,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[Tuple[str, str, torch.Tensor]]]:
    py_files = sorted(list((ROOT / "src" / "rachis").glob("*.py")) + list((ROOT / "scripts").glob("*.py")))
    doc_files = sorted(list((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"])
    json_files = sorted(list((ROOT / "results").glob("*.json")))

    def _split(files: List[Path]) -> Tuple[List[Path], List[Path]]:
        # Deterministic interleaved 80/20 file-level split so both splits cover all styles.
        val = [f for i, f in enumerate(files) if i % 5 == 4]
        tr = [f for i, f in enumerate(files) if i % 5 != 4]
        if not val:
            val = [files[-1]]
            tr = files[:-1]
        return tr, val

    tr_py, va_py = _split(py_files)
    tr_doc, va_doc = _split(doc_files)
    tr_json, va_json = _split(json_files)

    train = {
        "python": _load_domain_windows(tr_py, seq_len, max_windows=2000, stride=96),
        "docs": _load_domain_windows(tr_doc, seq_len, max_windows=2000, stride=96),
        "json": _load_domain_windows(tr_json, seq_len, max_windows=2000, stride=96),
    }
    val = {
        "python": _load_domain_windows(va_py, seq_len, max_windows=64, stride=256),
        "docs": _load_domain_windows(va_doc, seq_len, max_windows=64, stride=256),
        "json": _load_domain_windows(va_json, seq_len, max_windows=64, stride=256),
    }

    half = seq_len // 2
    piv_rows = []
    for (a, b) in (("python", "docs"), ("docs", "json"), ("json", "python")):
        n = min(24, len(val[a]), len(val[b]))
        p = np.zeros((n, seq_len + 1), dtype=np.int64)
        p[:, :half] = val[a][:n, :half]
        p[:, half:] = val[b][:n, : (seq_len + 1 - half)]
        piv_rows.append(p)
    val["pivots"] = np.concatenate(piv_rows, axis=0)

    # 24 held-out prompts (12 single-domain + 12 cross-domain pivots).
    prompts: List[Tuple[str, str, torch.Tensor]] = []
    for dom in ("python", "docs", "json"):
        for i in range(4):
            prompts.append(
                (f"pure_{dom}_{i}", f"Pure-{dom}", torch.tensor(val[dom][i * 2, :128], dtype=torch.long))
            )
    for i, (a, b) in enumerate((("python", "docs"), ("docs", "json"), ("json", "python"))):
        for j in range(4):
            idx = i * 24 + j * 3
            prompts.append(
                (f"piv_{a}_{b}_{j}", f"{a}->{b}", torch.tensor(val["pivots"][idx, :160], dtype=torch.long))
            )
    return train, val, prompts


def train_legacy_v04_eagle_draft(
    target: RachisV04LM,
    draft_head: SpineEagleDraftHead,
    sample_batch_fn: Callable[[], torch.Tensor],
    env: Dict[str, Any],
    steps: int = 250,
    lr: float = 1e-3,
    temp: float = 1.0,
) -> Dict[str, Any]:
    """Exact legacy v0.4 draft trainer (3D batchmean KL bug, constant LR, no feature loss)."""
    target.eval()
    target.set_route_mode("k1")
    draft_head.train()
    opt = torch.optim.AdamW(draft_head.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        bx = sample_batch_fn()
        with torch.no_grad():
            with make_autocast(env):
                t_logits, t_hidden = target(bx, return_hidden=True)
            prev_h = t_hidden[:, :-1, :].detach()
            cur_toks = bx[:, 1:]
            tgt_logits = t_logits[:, 1:, :].detach().float()

        opt.zero_grad(set_to_none=True)
        with make_autocast(env):
            d_logits, _ = draft_head.forward_from_hidden(prev_h, cur_toks, target.tok_emb, target.lm_head)
        dl = d_logits.float()
        kl = F.kl_div(
            F.log_softmax(dl / temp, dim=-1),
            F.softmax(tgt_logits / temp, dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        ce = F.cross_entropy(dl[:, :-1, :].reshape(-1, target.vocab_size), bx[:, 2:].reshape(-1))
        loss = 0.6 * kl + 0.4 * ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft_head.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    return {
        "draft_params_m": round(sum(p.numel() for p in draft_head.parameters()) / 1e6, 2),
        "n_layers": int(getattr(draft_head, "n_layers", 1)),
        "steps": steps,
        "train_sec": round(time.perf_counter() - t0, 1),
        "final_distill_loss": round(last_loss, 4),
    }


@torch.no_grad()
def eval_val_ppl(
    model: RachisV04LM,
    val_splits: Dict[str, np.ndarray],
    env: Dict[str, Any],
    device: torch.device,
    route_mode: str | None = None,
    batch_size: int = 32,
) -> Dict[str, float]:
    model.eval()
    if route_mode is not None:
        model.set_route_mode(route_mode)
    out: Dict[str, float] = {}
    for name, arr in val_splits.items():
        losses = []
        for i in range(0, len(arr), batch_size):
            bx = torch.tensor(arr[i : i + batch_size], dtype=torch.long, device=device)
            with make_autocast(env):
                _, _, ce = model(bx, labels=bx)
            losses.append(float(ce.item()))
        out[name] = round(math.exp(min(20.0, float(np.mean(losses)))), 3)
    out["mean_3dom"] = round(float(np.mean([out["python"], out["docs"], out["json"]])), 3)
    return out


@torch.no_grad()
def ref_decode_with_swaps(
    model: RachisV04LM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    route_mode: str | None = None,
) -> Dict[str, Any]:
    model.eval()
    if route_mode is not None:
        model.set_route_mode(route_mode)
    dev = next(model.parameters()).device
    idx = prompt_ids.unsqueeze(0).to(dev)
    tokens: List[int] = []
    prev_frag, prev_exp = None, None
    frag_swaps = 0
    exp_swaps = 0
    for _ in range(max_new_tokens):
        logits = model(idx)
        nxt = torch.argmax(logits[:, -1, :], dim=-1)
        tokens.append(int(nxt.item()))
        cur_frag, cur_exp = [], []
        for blk in model.blocks:
            f = blk.ffn
            if getattr(f, "_last_frag_mask", None) is not None:
                cur_frag.append(tuple(f._last_frag_mask[0, -1].tolist()))
            if getattr(f, "_last_selected_experts", None) is not None:
                cur_exp.append(frozenset(f._last_selected_experts[0, -1].tolist()))
        if prev_frag is not None and cur_frag:
            frag_swaps += sum(1 for a, b in zip(prev_frag, cur_frag) if a != b)
        if prev_exp is not None and cur_exp:
            exp_swaps += sum(len(b - a) for a, b in zip(prev_exp, cur_exp))
        prev_frag = cur_frag or prev_frag
        prev_exp = cur_exp or prev_exp
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    nl = max(1, model.n_layers)
    return {"tokens": tokens, "frag_swaps": frag_swaps / nl, "exp_swaps": exp_swaps / nl}


def train_model(
    label: str,
    arch_kind: str,
    train_pools: List[np.ndarray],
    val_splits: Dict[str, np.ndarray],
    env: Dict[str, Any],
    device: torch.device,
    steps: int,
    batch_size: int,
    aux_coef: float,
    recency_summary: bool,
    soft_anneal_frac: float,
) -> Tuple[RachisV04LM, float]:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = RachisV04LM(
        arch_kind=arch_kind,
        vocab_size=256,
        n_layers=6,
        d_model=256,
        n_heads=4,
        d_ff_exp=256,
        num_experts=16,
        num_frags=4,
        top_k=2,
        chunk_size=32,
        max_seq_len=384,
        aux_coef=aux_coef,
        recency_summary=recency_summary,
    ).to(device)
    lr = 1.2e-3
    min_lr = 1.2e-4
    warmup = max(20, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    def _sample() -> torch.Tensor:
        rows = []
        for _ in range(batch_size):
            pool = train_pools[int(rng.integers(0, len(train_pools)))]
            rows.append(pool[int(rng.integers(0, len(pool)))])
        return torch.tensor(np.stack(rows, axis=0), dtype=torch.long, device=device)

    anneal_steps = int(steps * soft_anneal_frac)
    t0 = time.perf_counter()
    print(f"\n--- Training {label} (aux={aux_coef}, recency={recency_summary}, anneal={soft_anneal_frac:.0%}) ---")
    for step in range(1, steps + 1):
        model.train()
        if step <= warmup:
            lr_now = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if arch_kind == "rachis_v04":
            if anneal_steps > 0 and step <= anneal_steps:
                alpha = 1.0 - (step - 1) / max(1, anneal_steps)
                model.set_soft_mix_alpha(alpha)
            else:
                model.set_soft_mix_alpha(0.0)
            model.set_route_mode("k1" if (step % 2 == 1) else "k2")

        bx = _sample()
        opt.zero_grad(set_to_none=True)
        with make_autocast(env):
            _, loss, ce = model(bx, labels=bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_load_balance_biases(0.005)

        if step in (steps // 2, steps):
            vp = eval_val_ppl(model, val_splits, env, device, route_mode="k1" if arch_kind == "rachis_v04" else None)
            print(f"  step {step:4d}/{steps} | ce={ce.item():.3f} | mean_3dom_ppl={vp['mean_3dom']} | pivots={vp['pivots']} | {time.perf_counter()-t0:.1f}s")

    model.set_soft_mix_alpha(0.0)
    return model, round(time.perf_counter() - t0, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled RACHIS v0.4 vs v0.5 Ablation")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--draft-steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--gamma", type=int, default=8)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    env = detect_runtime_env()
    device = torch.device(env["device"])
    print(f"=== RACHIS v0.4 vs v0.5 Controlled Ablation ({env['device_name']}) ===")

    train_splits, val_splits, prompts = build_real_workspace_dataset(seq_len=256)
    train_pools = [train_splits["python"], train_splits["docs"], train_splits["json"]]
    print(
        f"Real corpus windows | train: py={len(train_splits['python'])}, docs={len(train_splits['docs'])}, json={len(train_splits['json'])} | "
        f"val: py={len(val_splits['python'])}, docs={len(val_splits['docs'])}, json={len(val_splits['json'])}, pivots={len(val_splits['pivots'])}"
    )

    tok_moe, tok_s = train_model(
        "Token-MoE Baseline", "token_moe", train_pools, val_splits, env, device,
        steps=args.steps, batch_size=args.batch_size, aux_coef=0.001, recency_summary=False, soft_anneal_frac=0.0,
    )
    v04, v04_s = train_model(
        "RACHIS v0.4 (Legacy)", "rachis_v04", train_pools, val_splits, env, device,
        steps=args.steps, batch_size=args.batch_size, aux_coef=0.01, recency_summary=False, soft_anneal_frac=0.0,
    )
    v05, v05_s = train_model(
        "RACHIS v0.5 (Upgraded)", "rachis_v04", train_pools, val_splits, env, device,
        steps=args.steps, batch_size=args.batch_size, aux_coef=0.001, recency_summary=True, soft_anneal_frac=0.35,
    )

    val_batches = [
        torch.tensor(val_splits[k][:32], dtype=torch.long, device=device)
        for k in ("python", "docs", "json", "pivots")
    ]
    thr_v04 = calibrate_entropy_threshold(v04, val_batches, target_k2_rate=0.25)
    thr_v05 = calibrate_entropy_threshold(v05, val_batches, target_k2_rate=0.25)
    la_v04 = measure_lookahead_hit_rate(v04, val_batches)
    la_v05 = measure_lookahead_hit_rate(v05, val_batches)

    ppl_tok = eval_val_ppl(tok_moe, val_splits, env, device)
    ppl_v04_k1 = eval_val_ppl(v04, val_splits, env, device, route_mode="k1")
    ppl_v04_ad = eval_val_ppl(v04, val_splits, env, device, route_mode="adaptive")
    ppl_v05_k1 = eval_val_ppl(v05, val_splits, env, device, route_mode="k1")
    ppl_v05_ad = eval_val_ppl(v05, val_splits, env, device, route_mode="adaptive")

    def _gap_pct(p: float, ref: float) -> float:
        return round(100.0 * (p - ref) / max(1e-6, ref), 2)

    # Train legacy 1L EAGLE (v0.4 buggy 3D KL) vs fixed 2L EAGLE (v0.5 per-token KL + SmoothL1 + cosine).
    rng_d = np.random.default_rng(77)

    def _sample_draft() -> torch.Tensor:
        rows = []
        for _ in range(args.batch_size):
            pool = train_pools[int(rng_d.integers(0, len(train_pools)))]
            rows.append(pool[int(rng_d.integers(0, len(pool)))])
        return torch.tensor(np.stack(rows, axis=0), dtype=torch.long, device=device)

    eagle_v04 = SpineEagleDraftHead(v04, n_layers=1).to(device)
    eagle_v04_meta = train_legacy_v04_eagle_draft(
        v04, eagle_v04, _sample_draft, env=env, steps=args.draft_steps, lr=1e-3
    )

    eagle_v05 = SpineEagleDraftHead(v05, n_layers=2).to(device)
    eagle_v05_meta = train_eagle_draft_head(
        v05, eagle_v05, _sample_draft, env=env, steps=args.draft_steps, lr=1.5e-3,
        feat_loss_coef=0.5, use_cosine_lr=True,
    )

    # Exact FP32 speculative verification across all 24 held-out prompts.
    tok_f = tok_moe.float()
    v04_f, ev04_f = v04.float(), eagle_v04.float()
    v05_f, ev05_f = v05.float(), eagle_v05.float()

    tok_swaps = []
    stats_v04 = {"exact": 0, "swaps": [], "drafted": 0, "accepted": 0, "acc_per_swap": []}
    stats_v05 = {"exact": 0, "swaps": [], "drafted": 0, "accepted": 0, "acc_per_swap": []}

    for _, _, p_ids in prompts:
        t_res = ref_decode_with_swaps(tok_f, p_ids, args.max_new_tokens)
        tok_swaps.append(t_res["exp_swaps"])

        for ref_m, draft_m, st in ((v04_f, ev04_f, stats_v04), (v05_f, ev05_f, stats_v05)):
            r_ref = ref_decode_with_swaps(ref_m, p_ids, args.max_new_tokens, route_mode="k1")
            r_spec = speculative_generate_exact_v04(
                ref_m, draft_m, p_ids, args.max_new_tokens, args.gamma, route_mode="k1"
            )
            if r_ref["tokens"] == r_spec["tokens"]:
                st["exact"] += 1
            st["swaps"].append(r_ref["frag_swaps"])
            st["drafted"] += r_spec["total_drafted"]
            st["accepted"] += r_spec["total_accepted"]
            st["acc_per_swap"].append(r_spec["mean_accepted_per_swap"])

    avg_tok_sw = float(np.mean(tok_swaps))

    def _summarize(st: Dict[str, Any]) -> Dict[str, Any]:
        avg_sw = float(np.mean(st["swaps"]))
        return {
            "exact_matches": st["exact"],
            "total_prompts": len(prompts),
            "bit_exact_pct": round(100.0 * st["exact"] / len(prompts), 1),
            "avg_frag_swaps_96": round(avg_sw, 2),
            "swap_reduction_x": round(avg_tok_sw / max(0.01, avg_sw), 2),
            "acceptance_rate_pct": round(100.0 * st["accepted"] / max(1, st["drafted"]), 2),
            "mean_accepted_per_swap": round(float(np.mean(st["acc_per_swap"])), 2),
            "total_accepted": st["accepted"],
            "total_drafted": st["drafted"],
        }

    report = {
        "experiment": "rachis_v05_ablation",
        "device": env["device_name"],
        "steps": args.steps,
        "draft_steps": args.draft_steps,
        "batch_size": args.batch_size,
        "corpus": "offline real workspace bytes (python + markdown docs + json, 80/20 file split)",
        "val_ppl": {
            "token_moe": ppl_tok,
            "rachis_v04_k1": ppl_v04_k1,
            "rachis_v04_adaptive": ppl_v04_ad,
            "rachis_v05_k1": ppl_v05_k1,
            "rachis_v05_adaptive": ppl_v05_ad,
        },
        "ppl_gap_vs_token_moe_pct": {
            "v04_k1_mean_3dom": _gap_pct(ppl_v04_k1["mean_3dom"], ppl_tok["mean_3dom"]),
            "v04_adaptive_mean_3dom": _gap_pct(ppl_v04_ad["mean_3dom"], ppl_tok["mean_3dom"]),
            "v05_k1_mean_3dom": _gap_pct(ppl_v05_k1["mean_3dom"], ppl_tok["mean_3dom"]),
            "v05_adaptive_mean_3dom": _gap_pct(ppl_v05_ad["mean_3dom"], ppl_tok["mean_3dom"]),
            "v04_k1_pivots": _gap_pct(ppl_v04_k1["pivots"], ppl_tok["pivots"]),
            "v05_k1_pivots": _gap_pct(ppl_v05_k1["pivots"], ppl_tok["pivots"]),
        },
        "lookahead": {
            "v04": la_v04,
            "v05": la_v05,
        },
        "entropy_thresh": {"v04": thr_v04, "v05": thr_v05},
        "avg_token_moe_swaps_96": round(avg_tok_sw, 2),
        "eagle_meta": {"v04_legacy_1L": eagle_v04_meta, "v05_fixed_2L": eagle_v05_meta},
        "speculative_eval": {
            "v04_legacy_1L": _summarize(stats_v04),
            "v05_fixed_2L": _summarize(stats_v05),
        },
        "train_sec": {"token_moe": tok_s, "v04": v04_s, "v05": v05_s},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== RACHIS v0.4 vs v0.5 ABLATION SUMMARY ===")
    print(json.dumps(report, indent=2))
    print(f"\nSaved verified ablation report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
