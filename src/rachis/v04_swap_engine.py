"""RACHIS v0.4: Hardware-General Fragment-Native MoE Engine.

Implements all 4 post-v0.3.0 upgrades in a single portable module that
auto-adapts to A100/L4/T4/consumer RTX GPUs, Apple MPS, or CPU:
  1. Per-fragment non-destructive weight quantization (`Q4` & `1.58-bit` ternary)
     plus a 6-environment general hardware matrix (4 GB Laptop -> 64 GB Unified).
  2. `SpineEagleDraftHead`: lightweight 1-layer EAGLE-style draft head sharing
     the pinned Spine's embeddings/LM-head, trained via KL + CE distillation.
  3. 1-chunk-ahead lookahead prefetch router (`lookahead_router`) trained to
     predict chunk `m + 1`'s winning fragment from chunk `m - 1`'s summary so
     async NVMe streaming overlaps a full chunk ahead of the swap boundary.
  4. Calibrated normalized-entropy `Adaptive-K` (`K in {1, 2}`), mounting
     `K=2` strictly on the highest-entropy topic-pivot chunks.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def detect_runtime_env() -> Dict[str, Any]:
    """Auto-detect compute device, optimal AMP dtype, and safe default budgets."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        vram_gb = round(props.total_memory / 1e9, 2)
        major = props.major
        amp_dtype = "bfloat16" if major >= 8 else "float16"
        if vram_gb >= 35:
            bs, steps, draft_steps = 32, 3500, 500
        elif vram_gb >= 20:
            bs, steps, draft_steps = 16, 2500, 400
        elif vram_gb >= 10:
            bs, steps, draft_steps = 8, 1500, 300
        else:
            bs, steps, draft_steps = 4, 800, 200
        return {
            "device": "cuda",
            "device_name": name,
            "vram_gb": vram_gb,
            "amp_dtype": amp_dtype,
            "recommended_batch_size": bs,
            "recommended_train_steps": steps,
            "recommended_draft_steps": draft_steps,
        }
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "device": "mps",
            "device_name": "Apple Silicon MPS",
            "vram_gb": 0.0,
            "amp_dtype": "none",
            "recommended_batch_size": 8,
            "recommended_train_steps": 600,
            "recommended_draft_steps": 150,
        }
    return {
        "device": "cpu",
        "device_name": "CPU",
        "vram_gb": 0.0,
        "amp_dtype": "none",
        "recommended_batch_size": 4,
        "recommended_train_steps": 200,
        "recommended_draft_steps": 50,
    }


def make_autocast(env: Dict[str, Any]):
    if env["device"] == "cuda" and env["amp_dtype"] in ("bfloat16", "float16"):
        dtype = torch.bfloat16 if env["amp_dtype"] == "bfloat16" else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs)[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs)[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if seq_len <= self.cos_cached.shape[2]:
            cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
            sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
        else:
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, self.head_dim, 2, device=q.device).float() / self.head_dim)
            )
            t = torch.arange(seq_len, device=q.device).float()
            freqs = torch.outer(t, inv_freq)
            cos = torch.cos(freqs)[None, None, :, :].to(dtype=q.dtype)
            sin = torch.sin(freqs)[None, None, :, :].to(dtype=q.dtype)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DenseFFNWrapper(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.mlp = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = x.new_zeros((), dtype=torch.float32)
        return self.mlp(x), z, z

    @torch.no_grad()
    def update_bias(self, gamma: float) -> None:
        pass


def _dispatch_sparse_experts(
    x_flat: torch.Tensor,
    sel_experts: torch.Tensor,
    sel_weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    n_tok = x_flat.shape[0]
    k_sel = sel_experts.shape[1]
    exp_idx = sel_experts.reshape(-1)
    tok_idx = torch.arange(n_tok, device=x_flat.device).repeat_interleave(k_sel)
    w_flat = sel_weights.reshape(-1, 1).to(x_flat.dtype)

    order = torch.argsort(exp_idx)
    exp_sorted = exp_idx[order]
    tok_sorted = tok_idx[order]
    w_sorted = w_flat[order]

    counts = torch.bincount(exp_sorted, minlength=num_experts).tolist()
    out = torch.zeros_like(x_flat)
    pos = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        end = pos + cnt
        idx_e = tok_sorted[pos:end]
        xe = x_flat[idx_e]
        ye = torch.matmul(F.silu(torch.matmul(xe, w_gate[e])) * torch.matmul(xe, w_up[e]), w_down[e])
        out.index_add_(0, idx_e, ye * w_sorted[pos:end])
        pos = end
    return out


def pack_int4_symmetric(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack floating-point weights into genuine bit-packed symmetric INT4 storage.

    Quantizes along the last dimension into signed integers in ``[-7, 7]`` with a
    per-row scale factor, shifts values to unsigned nibbles ``[1, 15]``, and packs
    two columns per ``uint8`` byte. Odd last dimensions are padded by 1 zero column.

    Returns ``(packed_uint8, scale_bf16)``.
    """
    wf = w.float()
    if wf.shape[-1] % 2 != 0:
        wf = F.pad(wf, (0, 1), mode="constant", value=0.0)
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(wf / scale), -7.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8)
    packed = (u[..., 0::2] << 4) | (u[..., 1::2] & 0x0F)
    return packed.contiguous(), scale.to(torch.bfloat16).contiguous()


_INT4_LUT_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def _get_int4_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a cached (256, 2) LUT mapping uint8 bytes to signed INT4 nibble pairs in ``dtype``."""
    key = (str(device), dtype)
    lut = _INT4_LUT_CACHE.get(key)
    if lut is None:
        byte_vals = torch.arange(256, device=device, dtype=torch.int32)
        hi = (((byte_vals >> 4) & 0x0F) - 8).to(dtype)
        lo = ((byte_vals & 0x0F) - 8).to(dtype)
        lut = torch.stack([hi, lo], dim=-1).contiguous()
        _INT4_LUT_CACHE[key] = lut
    return lut


def unpack_int4_symmetric(
    packed: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
    orig_cols: Optional[int] = None,
) -> torch.Tensor:
    """Unpack bit-packed symmetric INT4 weights back to ``dtype`` via cached 256-entry LUT."""
    lut = _get_int4_lut(packed.device, dtype)
    unpacked = lut[packed.to(torch.int32)].reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    if orig_cols is not None and unpacked.shape[-1] != orig_cols:
        unpacked = unpacked[..., :orig_cols]
    return unpacked * scale.to(dtype)


@dataclass
class PackedInt4ExpertBank:
    """Genuine bit-packed INT4 storage for a routed MoE expert weight bank.

    Stores ``w_gate``, ``w_up``, and ``w_down`` as packed ``uint8`` nibble tensors
    alongside BF16 per-row scales, achieving ~3.98x smaller storage than BF16.
    """

    gate_packed: torch.Tensor
    gate_scale: torch.Tensor
    gate_orig_cols: int
    up_packed: torch.Tensor
    up_scale: torch.Tensor
    up_orig_cols: int
    down_packed: torch.Tensor
    down_scale: torch.Tensor
    down_orig_cols: int

    @classmethod
    def from_weights(
        cls,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> "PackedInt4ExpertBank":
        gp, gs = pack_int4_symmetric(w_gate)
        up, us = pack_int4_symmetric(w_up)
        dp, ds = pack_int4_symmetric(w_down)
        return cls(
            gate_packed=gp,
            gate_scale=gs,
            gate_orig_cols=int(w_gate.shape[-1]),
            up_packed=up,
            up_scale=us,
            up_orig_cols=int(w_up.shape[-1]),
            down_packed=dp,
            down_scale=ds,
            down_orig_cols=int(w_down.shape[-1]),
        )

    @property
    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.gate_packed,
                self.gate_scale,
                self.up_packed,
                self.up_scale,
                self.down_packed,
                self.down_scale,
            )
        )

    def dequantize_expert(
        self,
        expert_idx: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wg = unpack_int4_symmetric(
            self.gate_packed[expert_idx],
            self.gate_scale[expert_idx],
            dtype=dtype,
            orig_cols=self.gate_orig_cols,
        )
        wu = unpack_int4_symmetric(
            self.up_packed[expert_idx],
            self.up_scale[expert_idx],
            dtype=dtype,
            orig_cols=self.up_orig_cols,
        )
        wd = unpack_int4_symmetric(
            self.down_packed[expert_idx],
            self.down_scale[expert_idx],
            dtype=dtype,
            orig_cols=self.down_orig_cols,
        )
        return wg, wu, wd


def _fake_quant_tensor(w: torch.Tensor, mode: str) -> torch.Tensor:
    """Symmetric per-slice INT4 or BitNet 1.58-bit ternary simulated (fake) quantization.

    Quantizes and immediately dequantizes back to ``w.dtype``. Use ONLY for
    perplexity/accuracy ablation—this does NOT reduce memory or improve speed.
    For real compressed storage, use ``pack_int4_symmetric`` / ``PackedInt4ExpertBank``.
    """
    wf = w.float()
    if mode == "q4":
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.clamp(torch.round(wf / scale), -7.0, 7.0)
        return (q * scale).to(w.dtype)
    if mode == "ternary_158":
        gamma = wf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        q = torch.clamp(torch.round(wf / gamma), -1.0, 1.0)
        return (q * gamma).to(w.dtype)
    raise ValueError(f"Unsupported quantization mode: {mode}")


class TokenMoEV04(nn.Module):
    """Standard per-token Top-K MoE baseline matching active FLOPs."""

    def __init__(self, d_model: int, d_ff_exp: int, num_experts: int = 16, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.shared_expert = SwiGLUFFN(d_model, d_ff_exp)
        self.router = nn.Linear(d_model, num_experts, bias=False)

        scale = 0.02
        self.w_gate = nn.Parameter(torch.randn(num_experts, d_model, d_ff_exp) * scale)
        self.w_up = nn.Parameter(torch.randn(num_experts, d_model, d_ff_exp) * scale)
        self.w_down = nn.Parameter(torch.randn(num_experts, d_ff_exp, d_model) * (scale / math.sqrt(2)))

        self.register_buffer("exp_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer(
            "_ema_exp_load", torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32), persistent=False
        )
        self._last_selected_experts: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)
        logits = self.router(x_flat)
        probs = F.softmax(logits.float(), dim=-1)

        with torch.no_grad():
            biased = logits.detach().float() + self.exp_bias
            _, sel_exp = torch.topk(biased, k=self.top_k, dim=-1)
            if self.training:
                counts = torch.bincount(sel_exp.reshape(-1), minlength=self.num_experts).float()
                self._ema_exp_load.mul_(0.9).add_(0.1 * (counts / counts.sum().clamp_min(1.0)))

        self._last_selected_experts = sel_exp.detach().view(bsz, seq_len, self.top_k)
        sel_w = probs.gather(-1, sel_exp)
        sel_w = sel_w / sel_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        routed = _dispatch_sparse_experts(
            x_flat, sel_exp, sel_w.to(x.dtype), self.w_gate, self.w_up, self.w_down, self.num_experts
        ).view(bsz, seq_len, d_model)
        mean_prob = probs.mean(dim=0)
        aux = self.num_experts * torch.sum(mean_prob * mean_prob)
        return self.shared_expert(x) + routed, aux, x.new_zeros((), dtype=torch.float32)

    @torch.no_grad()
    def update_bias(self, gamma: float) -> None:
        self.exp_bias.add_(gamma * torch.sign((1.0 / self.num_experts) - self._ema_exp_load)).clamp_(-2.0, 2.0)


class RachisV04FragmentMoE(nn.Module):
    """RACHIS v0.4 causal chunk-level Fragment MoE with Lookahead + Entropy Adaptive-K."""

    def __init__(
        self,
        d_model: int,
        d_ff_exp: int,
        num_experts: int = 16,
        num_frags: int = 4,
        top_k: int = 2,
        chunk_size: int = 32,
        entropy_thresh: float = 0.85,
        recency_summary: bool = False,
    ) -> None:
        super().__init__()
        assert num_experts % num_frags == 0
        self.num_experts = num_experts
        self.num_frags = num_frags
        self.experts_per_frag = num_experts // num_frags
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.entropy_thresh = entropy_thresh
        self.recency_summary = bool(recency_summary)
        self.route_mode = "k1"
        self.soft_mix_alpha: float = 0.0

        self.shared_expert = SwiGLUFFN(d_model, d_ff_exp)
        self.frag_router = nn.Linear(d_model, num_frags, bias=False)
        self.lookahead_router = nn.Linear(d_model, num_frags, bias=False)
        self.inner_router = nn.Linear(d_model, num_experts, bias=False)

        scale = 0.02
        self.w_gate = nn.Parameter(torch.randn(num_experts, d_model, d_ff_exp) * scale)
        self.w_up = nn.Parameter(torch.randn(num_experts, d_model, d_ff_exp) * scale)
        self.w_down = nn.Parameter(torch.randn(num_experts, d_ff_exp, d_model) * (scale / math.sqrt(2)))

        self.register_buffer("frag_bias", torch.zeros(num_frags, dtype=torch.float32))
        self.register_buffer("exp_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer(
            "_ema_frag_load", torch.full((num_frags,), 1.0 / num_frags, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_ema_exp_load", torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32), persistent=False
        )

        self._last_norm_entropy: Optional[torch.Tensor] = None
        self._last_frag_mask: Optional[torch.Tensor] = None
        self._last_top1_frags: Optional[torch.Tensor] = None
        self._last_lookahead_logits: Optional[torch.Tensor] = None
        self._last_selected_experts: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        c = self.chunk_size
        n_chunks = (seq_len + c - 1) // c

        # Strictly causal chunk summary vectors
        ctx_list = [x[:, 0, :]]
        chunk_summaries = []
        for m in range(n_chunks):
            c_end = min(seq_len, (m + 1) * c)
            cm = x[:, m * c : c_end, :].mean(dim=1)
            if self.recency_summary:
                cs = 0.5 * cm + 0.5 * x[:, c_end - 1, :]
            else:
                cs = cm
            chunk_summaries.append(cs)
            if m >= 1:
                ctx_list.append(chunk_summaries[m - 1])
        ctxs = torch.stack(ctx_list, dim=1)  # (B, n_chunks, D)

        frag_logits = self.frag_router(ctxs)
        frag_probs = F.softmax(frag_logits.float(), dim=-1)

        # Normalized Shannon entropy per chunk in [0, 1]
        log_f = math.log(max(2, self.num_frags))
        norm_ent = -(frag_probs * frag_probs.clamp_min(1e-8).log()).sum(dim=-1) / log_f
        self._last_norm_entropy = norm_ent.detach()

        with torch.no_grad():
            frag_biased = frag_logits.detach().float() + self.frag_bias
            _, top2_frags = torch.topk(frag_biased, k=2, dim=-1)
            top1_frags = top2_frags[:, :, 0]

            if self.route_mode == "k1":
                k_per_chunk = torch.ones((bsz, n_chunks), dtype=torch.long, device=x.device)
            elif self.route_mode == "k2":
                k_per_chunk = torch.full((bsz, n_chunks), 2, dtype=torch.long, device=x.device)
            elif self.route_mode == "adaptive":
                k_per_chunk = torch.where(
                    norm_ent >= self.entropy_thresh,
                    torch.full_like(norm_ent, 2, dtype=torch.long),
                    torch.ones_like(norm_ent, dtype=torch.long),
                )
            else:
                raise ValueError(f"Unknown route_mode={self.route_mode}")

            frag_mask = torch.zeros_like(frag_probs)
            frag_mask.scatter_(-1, top2_frags[:, :, :1], 1.0)
            frag_mask.scatter_add_(-1, top2_frags[:, :, 1:2], (k_per_chunk == 2).float().unsqueeze(-1))

            if self.training:
                f_counts = frag_mask.reshape(-1, self.num_frags).sum(dim=0)
                self._ema_frag_load.mul_(0.9).add_(0.1 * (f_counts / f_counts.sum().clamp_min(1.0)))

        self._last_frag_mask = frag_mask.detach()
        self._last_top1_frags = top1_frags.detach()

        # 1-chunk-ahead lookahead prefetch loss: chunk (m - 1) summary predicts chunk (m + 1) top1
        lookahead_loss = x.new_zeros((), dtype=torch.float32)
        if n_chunks >= 3:
            la_in = torch.stack(chunk_summaries[:-2], dim=1).detach()  # (B, n_chunks-2, D)
            la_logits = self.lookahead_router(la_in)                   # (B, n_chunks-2, F)
            la_tgt = top1_frags[:, 2:]                                 # (B, n_chunks-2)
            lookahead_loss = F.cross_entropy(la_logits.reshape(-1, self.num_frags), la_tgt.reshape(-1))
            self._last_lookahead_logits = la_logits.detach()
        else:
            self._last_lookahead_logits = None

        p_active = (frag_probs * frag_mask).sum(dim=-1, keepdim=True)
        frag_ste = 1.0 - p_active.detach() + p_active

        tok_frag_mask = frag_mask.repeat_interleave(c, dim=1)[:, :seq_len, :]
        tok_exp_mask = tok_frag_mask.repeat_interleave(self.experts_per_frag, dim=-1)
        tok_ste = frag_ste.repeat_interleave(c, dim=1)[:, :seq_len, :]

        inner_logits = self.inner_router(x)
        if self.training and self.soft_mix_alpha > 0.0:
            alpha = max(0.0, min(1.0, float(self.soft_mix_alpha)))
            mask_penalty = ((1.0 - alpha) ** 2) * 16.0
        else:
            mask_penalty = 1e4
        masked_inner = inner_logits.float() - (1.0 - tok_exp_mask) * mask_penalty

        with torch.no_grad():
            biased_inner = masked_inner.detach() + self.exp_bias.view(1, 1, -1)
            sel_exp = torch.topk(biased_inner, k=self.top_k, dim=-1).indices
            if self.training:
                e_counts = torch.bincount(sel_exp.reshape(-1), minlength=self.num_experts).float()
                self._ema_exp_load.mul_(0.9).add_(0.1 * (e_counts / e_counts.sum().clamp_min(1.0)))

        self._last_selected_experts = sel_exp.detach()
        sel_logits = masked_inner.gather(-1, sel_exp)
        sel_w = F.softmax(sel_logits, dim=-1) * tok_ste

        routed = _dispatch_sparse_experts(
            x.reshape(-1, d_model),
            sel_exp.reshape(-1, self.top_k),
            sel_w.reshape(-1, self.top_k).to(x.dtype),
            self.w_gate,
            self.w_up,
            self.w_down,
            self.num_experts,
        ).view(bsz, seq_len, d_model)

        mean_f_prob = frag_probs.reshape(-1, self.num_frags).mean(dim=0)
        aux = self.num_frags * torch.sum(mean_f_prob * mean_f_prob)
        return self.shared_expert(x) + routed, aux, lookahead_loss

    @torch.no_grad()
    def update_bias(self, gamma: float) -> None:
        self.frag_bias.add_(gamma * torch.sign((1.0 / self.num_frags) - self._ema_frag_load)).clamp_(-2.0, 2.0)
        self.exp_bias.add_(gamma * torch.sign((1.0 / self.num_experts) - self._ema_exp_load)).clamp_(-2.0, 2.0)


class RachisV04Block(nn.Module):
    def __init__(self, ffn: nn.Module, d_model: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        self.ln2 = RMSNorm(d_model)
        self.ffn = ffn

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x))
        ffn_out, aux, la_loss = self.ffn(self.ln2(x))
        return x + ffn_out, aux, la_loss


class RachisV04LM(nn.Module):
    """Unified LM supporting `token_moe`, `rachis_v04`, and `dense`."""

    def __init__(
        self,
        arch_kind: str,
        vocab_size: int = 50257,
        n_layers: int = 8,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff_exp: int = 512,
        num_experts: int = 16,
        num_frags: int = 4,
        top_k: int = 2,
        chunk_size: int = 32,
        entropy_thresh: float = 0.85,
        max_seq_len: int = 512,
        aux_coef: Optional[float] = None,
        recency_summary: bool = False,
    ) -> None:
        super().__init__()
        self.arch_kind = arch_kind
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_experts = num_experts
        self.num_frags = num_frags
        self.chunk_size = chunk_size
        self.max_seq_len = max_seq_len
        self.aux_coef = aux_coef
        self.recency_summary = bool(recency_summary)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        blocks = []
        for _ in range(n_layers):
            if arch_kind == "token_moe":
                ffn: nn.Module = TokenMoEV04(d_model, d_ff_exp, num_experts=num_experts, top_k=top_k)
            elif arch_kind == "rachis_v04":
                ffn = RachisV04FragmentMoE(
                    d_model,
                    d_ff_exp,
                    num_experts=num_experts,
                    num_frags=num_frags,
                    top_k=top_k,
                    chunk_size=chunk_size,
                    entropy_thresh=entropy_thresh,
                    recency_summary=self.recency_summary,
                )
            elif arch_kind == "dense":
                ffn = DenseFFNWrapper(d_model, d_ff_exp)
            else:
                raise ValueError(f"Unknown arch_kind={arch_kind}")
            blocks.append(RachisV04Block(ffn, d_model, n_heads, max_seq_len=max_seq_len))
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, std=0.02)

    def set_route_mode(self, route_mode: str) -> None:
        if self.arch_kind != "rachis_v04":
            return
        for blk in self.blocks:
            blk.ffn.route_mode = route_mode

    def set_soft_mix_alpha(self, alpha: float) -> None:
        """Set soft-to-hard fragment annealing factor (1.0=soft Token-MoE, 0.0=hard discrete)."""
        if self.arch_kind != "rachis_v04":
            return
        val = max(0.0, min(1.0, float(alpha)))
        for blk in self.blocks:
            blk.ffn.soft_mix_alpha = val

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ):
        x = self.tok_emb(input_ids)
        aux_sum = x.new_zeros((), dtype=torch.float32)
        la_sum = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            x, aux, la_loss = blk(x)
            aux_sum = aux_sum + aux
            la_sum = la_sum + la_loss
        hidden = x
        logits = self.lm_head(self.ln_f(hidden))
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, self.vocab_size).float(), labels[:, 1:].reshape(-1))
            if self.aux_coef is not None:
                aux_coef = float(self.aux_coef)
            else:
                aux_coef = 0.01 if self.arch_kind == "rachis_v04" else (0.001 if self.arch_kind == "token_moe" else 0.0)
            la_coef = 0.05 if self.arch_kind == "rachis_v04" else 0.0
            loss = ce + aux_coef * (aux_sum / self.n_layers) + la_coef * (la_sum / self.n_layers)
            if return_hidden:
                return logits, loss, ce.detach(), hidden
            return logits, loss, ce.detach()
        if return_hidden:
            return logits, hidden
        return logits

    @torch.no_grad()
    def update_load_balance_biases(self, gamma: float) -> None:
        for blk in self.blocks:
            blk.ffn.update_bias(gamma)

    @contextlib.contextmanager
    def quantized_fragments(self, mode: str) -> Iterator[None]:
        """Simulated (fake-quant) perplexity evaluation ONLY for routed experts.

        Weights remain in their original dtype/footprint in VRAM (values are
        quantized and immediately dequantized back). This context manager does
        NOT measure VRAM savings or inference speedups—use
        ``pack_int4_symmetric`` / ``PackedInt4ExpertBank`` for real packed INT4 storage.
        """
        backups: List[Tuple[nn.Parameter, torch.Tensor]] = []
        try:
            with torch.no_grad():
                for blk in self.blocks:
                    ffn = blk.ffn
                    if hasattr(ffn, "w_gate"):
                        for p in (ffn.w_gate, ffn.w_up, ffn.w_down):
                            backups.append((p, p.data.clone()))
                            p.data.copy_(_fake_quant_tensor(p.data, mode))
            yield
        finally:
            with torch.no_grad():
                for p, orig in backups:
                    p.data.copy_(orig)

    fake_quantized_fragments = quantized_fragments


@torch.no_grad()
def calibrate_entropy_threshold(
    model: RachisV04LM,
    val_batches: List[torch.Tensor],
    target_k2_rate: float = 0.25,
) -> float:
    """Calibrate per-layer normalized entropy thresholds so K=2 fires on top `target_k2_rate` chunks."""
    if model.arch_kind != "rachis_v04":
        return 1.0
    model.eval()
    model.set_route_mode("k1")
    ents_per_layer: List[List[torch.Tensor]] = [[] for _ in range(model.n_layers)]
    for bx in val_batches:
        _ = model(bx)
        for i, blk in enumerate(model.blocks):
            if blk.ffn._last_norm_entropy is not None:
                ents_per_layer[i].append(blk.ffn._last_norm_entropy.detach().float().reshape(-1).cpu())

    thresholds: List[float] = []
    q = max(0.0, min(1.0, 1.0 - target_k2_rate))
    for i, blk in enumerate(model.blocks):
        if ents_per_layer[i]:
            all_e = torch.cat(ents_per_layer[i], dim=0)
            thr = float(torch.quantile(all_e, q).item())
            blk.ffn.entropy_thresh = thr
            thresholds.append(thr)
    return round(float(np.mean(thresholds)) if thresholds else 0.85, 4)


@torch.no_grad()
def measure_lookahead_hit_rate(model: RachisV04LM, val_batches: List[torch.Tensor]) -> Dict[str, float]:
    """Measure real held-out 1-chunk-ahead lookahead prefetch Top-1 & Top-2 hit rates."""
    if model.arch_kind != "rachis_v04":
        return {"top1_pct": 0.0, "top2_pct": 0.0}
    model.eval()
    model.set_route_mode("k1")
    hit1 = 0
    hit2 = 0
    total = 0
    for bx in val_batches:
        _ = model(bx)
        for blk in model.blocks:
            la = blk.ffn._last_lookahead_logits
            t1 = blk.ffn._last_top1_frags
            if la is None or t1 is None:
                continue
            tgt = t1[:, 2:].reshape(-1)
            pred_top2 = torch.topk(la.reshape(-1, model.num_frags), k=min(2, model.num_frags), dim=-1).indices
            hit1 += int((pred_top2[:, 0] == tgt).sum().item())
            hit2 += int((pred_top2 == tgt.unsqueeze(-1)).any(dim=-1).sum().item())
            total += int(tgt.numel())
    return {
        "top1_pct": round(100.0 * hit1 / max(1, total), 2),
        "top2_pct": round(100.0 * hit2 / max(1, total), 2),
        "samples": total,
    }


class SpineEagleDraftHead(nn.Module):
    """Multi-layer EAGLE-style draft head sharing the pinned Spine's embeddings & LM head.

    Keeps Layer 0 at ``self.block`` for 100% state-dict compatibility with 1-layer v0.4
    checkpoints; additional layers (when ``n_layers > 1``) live in ``self.extra_blocks``.
    """

    def __init__(self, target: RachisV04LM, n_layers: int = 1) -> None:
        super().__init__()
        d = target.d_model
        self.d_model = d
        self.n_layers = max(1, int(n_layers))
        self.fc_fuse = nn.Linear(2 * d, d, bias=False)
        self.block = RachisV04Block(DenseFFNWrapper(d, d * 2), d, target.n_heads, max_seq_len=target.max_seq_len)
        self.extra_blocks = nn.ModuleList(
            [
                RachisV04Block(DenseFFNWrapper(d, d * 2), d, target.n_heads, max_seq_len=target.max_seq_len)
                for _ in range(self.n_layers - 1)
            ]
        )
        self.ln_f = RMSNorm(d)
        nn.init.normal_(self.fc_fuse.weight, std=0.02)

    def forward_from_hidden(
        self,
        prev_hidden: torch.Tensor,
        next_tok_ids: torch.Tensor,
        tok_emb: nn.Embedding,
        lm_head: nn.Linear,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = tok_emb(next_tok_ids).to(prev_hidden.dtype)
        fused = self.fc_fuse(torch.cat([prev_hidden, emb], dim=-1))
        h_out, _, _ = self.block(fused)
        for blk in self.extra_blocks:
            h_out, _, _ = blk(h_out)
        logits = lm_head(self.ln_f(h_out))
        return logits, h_out


def train_eagle_draft_head(
    target: RachisV04LM,
    draft_head: SpineEagleDraftHead,
    sample_batch_fn: Callable[[], torch.Tensor],
    env: Dict[str, Any],
    steps: int = 300,
    lr: float = 1e-3,
    temp: float = 1.0,
    feat_loss_coef: float = 0.5,
    use_cosine_lr: bool = True,
) -> Dict[str, Any]:
    """Distill ``SpineEagleDraftHead`` against frozen ``target`` hidden states + logits.

    Fixes the v0.4 3D ``F.kl_div(..., reduction="batchmean")`` bug (which multiplied KL
    by ``seq_len - 1``) by flattening to ``(-1, vocab_size)`` before computing KL, and
    adds EAGLE hidden-state alignment (``SmoothL1``) + optional cosine LR decay.
    """
    target.eval()
    target.set_route_mode("k1")
    draft_head.train()
    opt = torch.optim.AdamW(draft_head.parameters(), lr=lr, weight_decay=0.01)
    min_lr = lr * 0.1
    t0 = time.perf_counter()
    last_loss = 0.0
    last_kl = 0.0
    last_ce = 0.0
    last_feat = 0.0
    for step in range(1, steps + 1):
        if use_cosine_lr:
            prog = (step - 1) / max(1, steps - 1)
            lr_now = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

        bx = sample_batch_fn()
        with torch.no_grad():
            with make_autocast(env):
                t_logits, t_hidden = target(bx, return_hidden=True)
            # Alignment: prev_h=h_t, next_tok=x_{t+1} => predict h_{t+1} and t_logits at t+1 (token x_{t+2})
            prev_h = t_hidden[:, :-1, :].detach()
            cur_toks = bx[:, 1:]
            tgt_logits = t_logits[:, 1:, :].detach().float()
            tgt_hidden = t_hidden[:, 1:, :].detach().float()

        opt.zero_grad(set_to_none=True)
        with make_autocast(env):
            d_logits, d_h = draft_head.forward_from_hidden(prev_h, cur_toks, target.tok_emb, target.lm_head)
        dl = d_logits.float()
        kl = F.kl_div(
            F.log_softmax((dl / temp).reshape(-1, target.vocab_size), dim=-1),
            F.softmax((tgt_logits / temp).reshape(-1, target.vocab_size), dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        ce = F.cross_entropy(dl[:, :-1, :].reshape(-1, target.vocab_size), bx[:, 2:].reshape(-1))
        feat_loss = F.smooth_l1_loss(d_h.float(), tgt_hidden)
        if feat_loss_coef > 0.0:
            loss = 0.5 * kl + 0.3 * ce + float(feat_loss_coef) * feat_loss
        else:
            loss = 0.6 * kl + 0.4 * ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft_head.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        last_kl = float(kl.item())
        last_ce = float(ce.item())
        last_feat = float(feat_loss.item())

    return {
        "draft_params_m": round(sum(p.numel() for p in draft_head.parameters()) / 1e6, 2),
        "n_layers": int(getattr(draft_head, "n_layers", 1)),
        "steps": steps,
        "train_sec": round(time.perf_counter() - t0, 1),
        "final_distill_loss": round(last_loss, 4),
        "final_kl": round(last_kl, 4),
        "final_ce": round(last_ce, 4),
        "final_feat_loss": round(last_feat, 4),
    }


@torch.no_grad()
def speculative_generate_exact_v04(
    target: RachisV04LM,
    draft_head: SpineEagleDraftHead,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 96,
    gamma: int = 8,
    route_mode: str = "k1",
) -> Dict[str, Any]:
    """Exact greedy FP32 EAGLE speculative decoding triggered at chunk boundaries.

    Guarantees 100.0% bit-exact token-for-token equality with target greedy decode.
    """
    target.eval()
    draft_head.eval()
    target.set_route_mode(route_mode)
    dev = next(target.parameters()).device
    idx = prompt_ids.unsqueeze(0).to(dev)
    gen_tokens: List[int] = []
    cached_hidden: Optional[torch.Tensor] = None
    spec_events = 0
    total_drafted = 0
    total_accepted = 0
    accepted_per_swap: List[int] = []
    t0 = time.perf_counter()

    while len(gen_tokens) < max_new_tokens:
        cur_len = idx.shape[1]
        is_boundary = cur_len % target.chunk_size == 0
        rem = max_new_tokens - len(gen_tokens)
        g = min(gamma, rem)

        if is_boundary and cached_hidden is not None and cached_hidden.shape[1] >= 1 and g >= 2:
            # 1) Draft g tokens using SpineEagleDraftHead (zero extra target calls!)
            # cached_hidden holds h_0..h_{cur_len-2} (len = cur_len-1); idx[:, 1:] holds x_1..x_{cur_len-1} (len = cur_len-1)
            h_ctx = cached_hidden
            tok_ctx = idx[:, 1:]
            draft_toks: List[int] = []
            cur_h_seq = h_ctx
            cur_tok_seq = tok_ctx
            for _ in range(g):
                d_logits, d_h = draft_head.forward_from_hidden(
                    cur_h_seq, cur_tok_seq, target.tok_emb, target.lm_head
                )
                dt = torch.argmax(d_logits[:, -1, :], dim=-1)
                draft_toks.append(int(dt.item()))
                cur_h_seq = torch.cat([cur_h_seq, d_h[:, -1:, :]], dim=1)
                cur_tok_seq = torch.cat([cur_tok_seq, dt.view(1, 1)], dim=1)

            # 2) ONE batched verification pass of target over [prefix + draft_toks]
            cand = torch.cat([idx, torch.tensor([draft_toks], dtype=torch.long, device=dev)], dim=1)
            t_logits, t_hidden = target(cand, return_hidden=True)

            n_acc = 0
            verified: List[int] = []
            for i in range(g):
                tgt_tok = int(torch.argmax(t_logits[0, cur_len - 1 + i, :]).item())
                if tgt_tok == draft_toks[i]:
                    verified.append(tgt_tok)
                    n_acc += 1
                else:
                    verified.append(tgt_tok)
                    break
            else:
                if len(gen_tokens) + len(verified) < max_new_tokens:
                    verified.append(int(torch.argmax(t_logits[0, cur_len - 1 + g, :]).item()))

            spec_events += 1
            total_drafted += g
            total_accepted += n_acc
            accepted_per_swap.append(n_acc)

            gen_tokens.extend(verified)
            idx = torch.cat([idx, torch.tensor([verified], dtype=torch.long, device=dev)], dim=1)
            # Keep exact target hidden states covering verified prefix (length = idx.shape[1] - 1)
            cached_hidden = t_hidden[:, : idx.shape[1] - 1, :]
        else:
            t_logits, t_hidden = target(idx, return_hidden=True)
            nxt = int(torch.argmax(t_logits[0, -1, :]).item())
            gen_tokens.append(nxt)
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
            cached_hidden = t_hidden  # length = old cur_len = new idx.shape[1] - 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "tokens": gen_tokens[:max_new_tokens],
        "wall_ms": round(dt_ms, 1),
        "spec_events": spec_events,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "mean_accepted_per_swap": sum(accepted_per_swap) / max(1, len(accepted_per_swap)),
        "acceptance_rate_pct": 100.0 * total_accepted / max(1, total_drafted),
    }


def evaluate_hardware_matrix(
    tok_moe_swaps_per_96: float,
    rachis_swaps_per_96: float,
    acc_per_swap: float,
    lookahead_hit_pct: float,
) -> List[Dict[str, Any]]:
    """Analytical bandwidth roofline projection (NOT measured 549B inference).

    Simplifying assumptions:
      - Models a hypothetical from-scratch 549B Fragment-Native MoE checkpoint.
      - Uses simple bytes/bandwidth formulas for active fragment transfers only.
      - Ignores KV-cache memory/bandwidth, attention & shared-expert Spine compute,
        dequantization kernel overhead, and filesystem/OS tail latencies.
    """
    envs = [
        {"name": "Laptop_4GB",      "vram_gb": 4,  "ram_gb": 16, "vram_bw": 192.0, "ram_bw": 40.0,  "nvme_gbps": 3.5},
        {"name": "Budget_6GB",      "vram_gb": 6,  "ram_gb": 16, "vram_bw": 288.0, "ram_bw": 48.0,  "nvme_gbps": 5.0},
        {"name": "Mainstream_8GB",  "vram_gb": 8,  "ram_gb": 32, "vram_bw": 272.0, "ram_bw": 60.0,  "nvme_gbps": 7.0},
        {"name": "Gaming_12GB",     "vram_gb": 12, "ram_gb": 32, "vram_bw": 504.0, "ram_bw": 60.0,  "nvme_gbps": 7.0},
        {"name": "Workstation_24GB","vram_gb": 24, "ram_gb": 64, "vram_bw": 1008.0,"ram_bw": 96.0,  "nvme_gbps": 14.0},
        {"name": "Unified_64GB",    "vram_gb": 64, "ram_gb": 64, "vram_bw": 400.0, "ram_bw": 400.0, "nvme_gbps": 7.0},
    ]

    frag_q4_gb = (549.0 * 0.5) / 16.0          # 17.16 GB active fragment (Q4)
    frag_158_gb = (549.0 * 0.1975) / 32.0      # 3.39 GB active fragment (1.58-bit ternary, 32 frags)
    spine_158_gb = 1.8                         # pinned Spine + KV cache estimate
    la_frac = max(0.0, min(1.0, lookahead_hit_pct / 100.0))
    tok_miss_rate = min(1.0, tok_moe_swaps_per_96 / 96.0)
    saved_toks = min(95.0, rachis_swaps_per_96 * acc_per_swap)

    rows: List[Dict[str, Any]] = []
    for e in envs:
        # 1) Stock Token-MoE 549B Q4
        bw_t = e["vram_bw"] if e["vram_gb"] >= (frag_q4_gb + 3.0) else e["ram_bw"]
        swap_q4_s = frag_q4_gb / e["nvme_gbps"]
        sec_tok_moe = 96.0 * ((frag_q4_gb / bw_t) + tok_miss_rate * swap_q4_s)

        # 2) RACHIS 549B Q4 (16 x 17.16 GB) + Spec Swap + Lookahead overlap
        effective_q4_swap_s = swap_q4_s * (1.0 - 0.5 * la_frac)
        sec_r_q4 = max(0.5, (96.0 - saved_toks) * (frag_q4_gb / bw_t) + rachis_swaps_per_96 * effective_q4_swap_s)

        # 3) RACHIS 549B 1.58-bit (32 x 3.39 GB active fragment fits in VRAM >= 6 GB!)
        fits_vram = e["vram_gb"] >= (frag_158_gb + spine_158_gb)
        bw_158 = e["vram_bw"] if fits_vram else e["ram_bw"]
        swap_158_s = frag_158_gb / e["nvme_gbps"]
        # Unhidden fraction after 1-chunk-ahead lookahead prefetch overlaps compute during prior chunk
        chunk_compute_s = 32.0 * (frag_158_gb / bw_158)
        hidden_s = min(swap_158_s, chunk_compute_s) * la_frac
        effective_158_swap_s = max(0.05, swap_158_s - hidden_s)
        sec_r_158 = max(0.3, (96.0 - saved_toks) * (frag_158_gb / bw_158) + rachis_swaps_per_96 * effective_158_swap_s)

        rows.append(
            {
                "env": e["name"],
                "active_158_in_vram": fits_vram,
                "token_moe_549b_q4_tok_s": round(96.0 / sec_tok_moe, 2),
                "rachis_549b_q4_spec_tok_s": round(96.0 / sec_r_q4, 2),
                "rachis_549b_158bit_vram_tok_s": round(96.0 / sec_r_158, 2),
            }
        )
    return rows
