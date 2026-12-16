"""Phase 3 Models: Dense Baseline, Standard Token MoE, Locality-Regularized MoE & Semantic-Paged MoE."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseFFN(nn.Module):
    """Standard dense FFN baseline matched to MoE active FLOPs (2 * 256 * 256 -> 512)."""

    def __init__(self, d_model: int = 256, d_ff: int = 512) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        h = F.gelu(self.w1(x))
        out = self.w2(h)
        zero = torch.zeros((), device=x.device, dtype=x.dtype)
        return out, zero, None


class TokenMoEFFN(nn.Module):
    """Top-2 MoE FFN supporting both standard token routing and segment-level locality regularization."""

    def __init__(
        self,
        d_model: int = 256,
        num_experts: int = 16,
        d_ff_expert: int = 256,
        top_k: int = 2,
        lambda_bal: float = 0.05,
        lambda_loc: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.d_ff_expert = d_ff_expert
        self.top_k = top_k
        self.lambda_bal = lambda_bal
        self.lambda_loc = lambda_loc

        self.router = nn.Linear(d_model, num_experts)
        self.w1 = nn.Parameter(torch.randn(num_experts, d_model, d_ff_expert) * (d_model ** -0.5))
        self.w2 = nn.Parameter(torch.randn(num_experts, d_ff_expert, d_model) * (d_ff_expert ** -0.5))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        logits = self.router(x)  # (B, T, E)
        probs = F.softmax(logits, dim=-1)

        topk_probs, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (B, T, K)
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Load-balancing loss (Switch / Mixtral style across all assigned expert slots)
        flat_idx = topk_idx.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=self.num_experts).float()
        f_i = counts / max(1, flat_idx.numel())
        p_i = probs.reshape(-1, self.num_experts).mean(dim=0)
        bal_loss = self.num_experts * torch.sum(f_i * p_i)

        # Segment-level locality regularizer: penalize adjacent token router drift ||g_t - g_{t+1}||_2^2
        if self.lambda_loc > 0.0 and seq_len > 1:
            diff = probs[:, 1:, :] - probs[:, :-1, :]
            loc_loss = torch.mean(torch.sum(diff * diff, dim=-1))
        else:
            loc_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        aux_loss = self.lambda_bal * bal_loss + self.lambda_loc * loc_loss

        x_flat = x.reshape(-1, d_model)
        idx_flat = topk_idx.reshape(-1, self.top_k)
        w_flat = topk_weights.reshape(-1, self.top_k)
        out_flat = torch.zeros_like(x_flat)

        for e_idx in range(self.num_experts):
            mask = idx_flat == e_idx
            if not mask.any():
                continue
            tok_pos, k_pos = torch.where(mask)
            inp = x_flat[tok_pos]
            h = F.gelu(inp @ self.w1[e_idx])
            e_out = h @ self.w2[e_idx]
            out_flat.index_add_(0, tok_pos, e_out * w_flat[tok_pos, k_pos].unsqueeze(-1))

        return out_flat.view(bsz, seq_len, d_model), aux_loss, topk_idx


class SemanticPagedMoEFFN(nn.Module):
    """Coarse-grained Semantic-Paged MoE: 4 contiguous Pages x 4 experts/page, Top-2 inside active page."""

    def __init__(
        self,
        d_model: int = 256,
        num_pages: int = 4,
        experts_per_page: int = 4,
        d_ff_expert: int = 256,
        top_k: int = 2,
        chunk_size: int = 16,
        lambda_bal: float = 0.08,
        lambda_loc: float = 0.40,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_pages = num_pages
        self.experts_per_page = experts_per_page
        self.num_experts = num_pages * experts_per_page
        self.d_ff_expert = d_ff_expert
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.lambda_bal = lambda_bal
        self.lambda_loc = lambda_loc

        self.page_router = nn.Linear(d_model, num_pages)
        self.expert_router = nn.Linear(d_model, self.num_experts)
        self.w1 = nn.Parameter(
            torch.randn(self.num_experts, d_model, d_ff_expert) * (d_model ** -0.5)
        )
        self.w2 = nn.Parameter(
            torch.randn(self.num_experts, d_ff_expert, d_model) * (d_ff_expert ** -0.5)
        )

    def forward(
        self,
        x: torch.Tensor,
        hysteresis_margin: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        num_chunks = seq_len // self.chunk_size
        if num_chunks * self.chunk_size != seq_len:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by chunk_size ({self.chunk_size}).")

        # 1. Chunk-level Semantic Page routing (straight-through top-1 page selection)
        x_chunks = x.view(bsz, num_chunks, self.chunk_size, d_model)
        chunk_repr = x_chunks.mean(dim=2)  # (B, C, D)
        page_logits = self.page_router(chunk_repr)  # (B, C, P)
        page_probs = F.softmax(page_logits, dim=-1)
        if (not self.training) and hysteresis_margin > 0.0 and num_chunks > 1:
            seq_pages = [torch.argmax(page_probs[:, 0, :], dim=-1)]
            for c_idx in range(1, num_chunks):
                prev_page = seq_pages[-1]
                probs_c = page_probs[:, c_idx, :]
                prev_prob = probs_c.gather(1, prev_page.unsqueeze(-1)).squeeze(-1)
                best_prob, best_page = torch.max(probs_c, dim=-1)
                keep_prev = (best_prob - prev_prob) <= hysteresis_margin
                seq_pages.append(torch.where(keep_prev, prev_page, best_page))
            chosen_page = torch.stack(seq_pages, dim=1)  # (B, C)
        else:
            chosen_page = torch.argmax(page_probs, dim=-1)  # (B, C)
        hard_page = F.one_hot(chosen_page, num_classes=self.num_pages).to(x.dtype)
        ste_page = hard_page - page_probs.detach() + page_probs  # (B, C, P)

        # Page load-balancing + chunk-to-chunk locality regularizer
        page_counts = torch.bincount(chosen_page.reshape(-1), minlength=self.num_pages).float()
        f_page = page_counts / max(1, chosen_page.numel())
        p_page = page_probs.reshape(-1, self.num_pages).mean(dim=0)
        bal_loss = self.num_pages * torch.sum(f_page * p_page)

        if self.lambda_loc > 0.0 and num_chunks > 1:
            p_diff = page_probs[:, 1:, :] - page_probs[:, :-1, :]
            loc_loss = torch.mean(torch.sum(p_diff * p_diff, dim=-1))
        else:
            loc_loss = torch.zeros((), device=x.device, dtype=x.dtype)

        # 2. Token-level Top-2 expert routing strictly inside the chosen 4-expert Semantic Page
        exp_logits = self.expert_router(x).view(bsz, num_chunks, self.chunk_size, self.num_pages, self.experts_per_page)
        local_probs = F.softmax(exp_logits, dim=-1)  # (B, C, S, P, E_p)
        # Gather the probabilities for each chunk's chosen page
        page_idx_expand = chosen_page.view(bsz, num_chunks, 1, 1, 1).expand(-1, -1, self.chunk_size, 1, self.experts_per_page)
        active_local_probs = torch.gather(local_probs, dim=3, index=page_idx_expand).squeeze(3)  # (B, C, S, E_p)
        local_topk_probs, local_topk_idx = torch.topk(active_local_probs, k=self.top_k, dim=-1)
        local_weights = local_topk_probs / (local_topk_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Multiply by STE page gate so page_router receives smooth gradient feedback
        ste_gate = torch.gather(ste_page, dim=2, index=chosen_page.unsqueeze(-1)).view(bsz, num_chunks, 1, 1)
        gated_weights = local_weights * ste_gate

        global_topk_idx = (
            chosen_page.view(bsz, num_chunks, 1, 1) * self.experts_per_page + local_topk_idx
        ).view(bsz, seq_len, self.top_k)

        x_flat = x.reshape(-1, d_model)
        idx_flat = global_topk_idx.reshape(-1, self.top_k)
        w_flat = gated_weights.reshape(-1, self.top_k)
        out_flat = torch.zeros_like(x_flat)

        for e_idx in range(self.num_experts):
            mask = idx_flat == e_idx
            if not mask.any():
                continue
            tok_pos, k_pos = torch.where(mask)
            inp = x_flat[tok_pos]
            h = F.gelu(inp @ self.w1[e_idx])
            e_out = h @ self.w2[e_idx]
            out_flat.index_add_(0, tok_pos, e_out * w_flat[tok_pos, k_pos].unsqueeze(-1))

        aux_loss = self.lambda_bal * bal_loss + self.lambda_loc * loc_loss
        return out_flat.view(bsz, seq_len, d_model), aux_loss, global_topk_idx


class CausalBlock(nn.Module):
    """Pre-norm Causal Transformer block wrapping Attention + pluggable FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn: nn.Module) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = ffn

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        hysteresis_margin: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True, need_weights=False)
        x = x + attn_out
        if isinstance(self.ffn, SemanticPagedMoEFFN):
            ffn_out, aux_loss, route_idx = self.ffn(self.ln2(x), hysteresis_margin=hysteresis_margin)
        else:
            ffn_out, aux_loss, route_idx = self.ffn(self.ln2(x))
        x = x + ffn_out
        return x, aux_loss, route_idx


class Phase3Transformer(nn.Module):
    """4-layer Causal Language Model for apples-to-apples Phase 3 MoE vs. Semantic Paging comparison."""

    def __init__(
        self,
        vocab_size: int,
        variant: str,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        max_seq_len: int = 128,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.n_layers = n_layers
        self.chunk_size = chunk_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        blocks = []
        for _ in range(n_layers):
            if variant == "dense_small":
                ffn: nn.Module = DenseFFN(d_model=d_model, d_ff=512)
            elif variant == "token_moe":
                ffn = TokenMoEFFN(d_model=d_model, num_experts=16, d_ff_expert=256, top_k=2, lambda_bal=0.05, lambda_loc=0.0)
            elif variant == "locality_moe":
                ffn = TokenMoEFFN(d_model=d_model, num_experts=16, d_ff_expert=256, top_k=2, lambda_bal=0.08, lambda_loc=2.50)
            elif variant == "semantic_paged_moe":
                ffn = SemanticPagedMoEFFN(
                    d_model=d_model,
                    num_pages=4,
                    experts_per_page=4,
                    d_ff_expert=256,
                    top_k=2,
                    chunk_size=chunk_size,
                    lambda_bal=0.08,
                    lambda_loc=1.20,
                )
            else:
                raise ValueError(f"Unknown variant: {variant}")
            blocks.append(CausalBlock(d_model=d_model, n_heads=n_heads, ffn=ffn))

        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        hysteresis_margin: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=idx.device), diagonal=1
        )

        total_aux = torch.zeros((), device=idx.device, dtype=x.dtype)
        traces = []
        for blk in self.blocks:
            x, aux, trace = blk(x, causal_mask, hysteresis_margin=hysteresis_margin)
            total_aux = total_aux + aux
            if trace is not None:
                traces.append(trace)

        logits = self.lm_head(self.ln_f(x))
        stacked_trace = torch.stack(traces, dim=1) if traces else None  # (B, L, T, K)
        return logits, total_aux / self.n_layers, stacked_trace


@dataclass
class CacheSimStats:
    switch_rate_pct: float
    page_switch_rate_pct: float
    mean_unique_experts_per_layer: float
    mean_l1_misses_per_seq: float
    mean_page_faults_per_seq: float
    global_unique_experts_used: int


def simulate_cache_and_locality(
    routing_traces: torch.Tensor,
    is_paged: bool = False,
    experts_per_page: int = 4,
    l1_expert_capacity: int = 4,
    chunk_size: int = 16,
) -> CacheSimStats:
    """Simulate exact LRU L1 cache misses under a 25% VRAM budget (4/16 experts per layer)."""
    n_seq, n_layers, seq_len, _ = routing_traces.shape
    cpu_tr = routing_traces.cpu().tolist()

    total_switches = 0
    total_transitions = 0
    page_switches = 0
    page_transitions = 0
    unique_per_layer_sum = 0
    l1_misses_total = 0
    page_faults_total = 0
    global_experts: set[int] = set()

    for b in range(n_seq):
        for l in range(n_layers):
            seq_experts = cpu_tr[b][l]
            seen_in_seq: set[int] = set()
            lru_experts: OrderedDict[int, None] = OrderedDict()
            active_page: int | None = None
            prev_chunk_page: int | None = None

            for t in range(seq_len):
                exps = seq_experts[t]
                for e in exps:
                    seen_in_seq.add(e)
                    global_experts.add(e)
                if t > 0:
                    total_transitions += 1
                    if set(exps) != set(seq_experts[t - 1]):
                        total_switches += 1

                if is_paged:
                    if t % chunk_size == 0:
                        page_id = exps[0] // experts_per_page
                        if prev_chunk_page is not None:
                            page_transitions += 1
                            if page_id != prev_chunk_page:
                                page_switches += 1
                        prev_chunk_page = page_id
                        if page_id != active_page:
                            page_faults_total += 1
                            l1_misses_total += experts_per_page
                            active_page = page_id
                else:
                    for e in exps:
                        if e in lru_experts:
                            lru_experts.move_to_end(e)
                        else:
                            l1_misses_total += 1
                            if len(lru_experts) >= l1_expert_capacity:
                                lru_experts.popitem(last=False)
                            lru_experts[e] = None

            unique_per_layer_sum += len(seen_in_seq)

    return CacheSimStats(
        switch_rate_pct=round(100.0 * total_switches / max(1, total_transitions), 2),
        page_switch_rate_pct=round(
            (100.0 * page_switches / max(1, page_transitions))
            if is_paged
            else (100.0 * total_switches / max(1, total_transitions)),
            2,
        ),
        mean_unique_experts_per_layer=round(unique_per_layer_sum / (n_seq * n_layers), 2),
        mean_l1_misses_per_seq=round(l1_misses_total / n_seq, 2),
        mean_page_faults_per_seq=round(
            (page_faults_total / n_seq) if is_paged else (l1_misses_total / n_seq), 2
        ),
        global_unique_experts_used=len(global_experts),
    )


def project_102gb_3tier(
    mean_page_faults_4l: float,
    chunk_size: int = 16,
    is_paged: bool = True,
    l2_hit_rate: float = 0.50,
    prefetch_overlap_efficiency: float = 0.75,
    base_compute_tok_s: float = 35.0,
) -> dict[str, float]:
    """Project 102.4 GB (32L x 16 experts x 200 MB) throughput across L1/L2/L3 + async prefetch.

    Uses EXP-001 measured RTX 4070 Super transfer rates:
      - L3 NVMe -> L1 VRAM: 42.33 ms / 48.07 MB (0.8806 ms/MB)
      - L2 RAM  -> L1 VRAM: 21.44 ms / 48.07 MB (0.4460 ms/MB)

    Async prefetching overlaps up to `prefetch_overlap_efficiency` of steady-state
    post-cold-start fault transfers with GPU compute, capped by the total 128-token
    compute window (`base_compute_ms`).
    """
    seq_len = 128.0
    layer_scale = 32.0 / 4.0
    ms_per_mb_nvme = 42.33 / 48.07
    ms_per_mb_pcie = 21.44 / 48.07
    unit_mb = 800.0 if is_paged else 200.0
    base_compute_ms = (seq_len / base_compute_tok_s) * 1000.0

    io_bytes_mb = mean_page_faults_4l * layer_scale * unit_mb
    nvme_stall_ms = io_bytes_mb * ms_per_mb_nvme
    pcie_stall_ms = io_bytes_mb * ms_per_mb_pcie
    l2_50_stall_ms = (1.0 - l2_hit_rate) * nvme_stall_ms + l2_hit_rate * pcie_stall_ms

    # Cold-start chunk-0 faults (4 layers) cannot be hidden by preceding chunk compute;
    # subsequent mid-sequence switches can overlap async DMA with GPU compute.
    cold_faults = min(4.0, mean_page_faults_4l)
    mid_fault_frac = max(0.0, mean_page_faults_4l - cold_faults) / max(1e-8, mean_page_faults_4l)
    mid_stall_ms = l2_50_stall_ms * mid_fault_frac
    hidden_ms = min(mid_stall_ms * prefetch_overlap_efficiency, base_compute_ms)
    async_stall_ms = max(0.0, l2_50_stall_ms - hidden_ms)

    def _tok_s(stall_ms: float) -> float:
        return round(seq_len / ((base_compute_ms + stall_ms) / 1000.0), 2)

    return {
        "chunk_size": int(chunk_size),
        "io_traffic_mb_per_128tok": round(io_bytes_mb, 1),
        "nvme_io_stall_ms": round(nvme_stall_ms, 1),
        "pcie_io_stall_ms": round(pcie_stall_ms, 1),
        "l2_ram_50pct_stall_ms": round(l2_50_stall_ms, 1),
        "async_hidden_ms": round(hidden_ms, 1),
        "async_net_stall_ms": round(async_stall_ms, 1),
        "nvme_only_tok_s": _tok_s(nvme_stall_ms),
        "l2_ram_50pct_tok_s": _tok_s(l2_50_stall_ms),
        "l2_ram_100pct_tok_s": _tok_s(pcie_stall_ms),
        "l2_plus_async_prefetch_tok_s": _tok_s(async_stall_ms),
    }
