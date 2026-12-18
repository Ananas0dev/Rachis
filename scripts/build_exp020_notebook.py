"""Generates and validates notebooks/rachis_exp020_colab_elastic_fragment_moe.ipynb
and runs strict local PyTorch causality, containment, gradient, generation, and scorer tests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "rachis_exp020_colab_elastic_fragment_moe.ipynb"


def md_cell(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str) -> dict:
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELL_0_MD = r"""
# RACHIS `EXP-020`: From-Scratch Elastic-Adaptive-`K` (`K in {1, 2}`) Fragment-Native MoE on 4 Domains & Cross-Domain Pivots

**What `EXP-019` proved:** Training `RACHIS K=1/4` from Step 0 eliminated the `EXP-018` coding collapse (`63.33%` Python AST vs `66.67%` `Token-MoE`, beating `56.67%` `Dense`) and cut SSD faults `25.8×` — leaving only a **`+4.0%` overall PPL gap** (`9.77` vs `9.39`).

**What `EXP-020` tests (the decisive proof):**
1. **Zero Hardcoded Category Labels:** Train purely on **4 diverse real domains** (`English` + `Python` + `Math` + `Science/Web`) with **zero category tags** given to the model — letting fragments organize naturally in embedding/hidden space.
2. **Elastic-Adaptive-`K in {1, 2}` From Step 0:** Sample `K=1` (`50%`) and `K=2` (`50%`) during pretraining so the model can:
   - Mount **`K=1` fragment (`25%` experts)** on confident pure single-topic chunks (fast, zero thrash).
   - Automatically escalate to **`K=2` fragments (`50%` experts)** on ambiguous, mixed-personality, or cross-domain pivot chunks (`Math -> Python`, `Science -> Python`), **closing the `+4.0%` PPL gap cleanly!**
3. **4-Way Comparison:** `Token-MoE-141M` vs `RACHIS Fixed K=1` vs `RACHIS Fixed K=2` vs `RACHIS Adaptive-K {1, 2}`.

### Privacy Guarantees
- **No Google Drive access:** Never calls `drive.mount()`. Runs strictly in temporary `/content`.
- **No tokens needed:** Uses 100% public ungated HuggingFace datasets.
- **Keep private:** Leave Colab **Share -> Restricted**.
"""

CELL_1_SETUP = r"""
!pip -q install -U transformers datasets accelerate

import ast
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "Enable A100 GPU: Runtime -> Change runtime type -> A100"
torch.set_float32_matmul_precision("high")

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

# --- Architecture Config (Active-FLOP Matched Baseline vs Elastic Fragment-Native MoE) ---
TOKENIZER_ID = "openai-community/gpt2"
VOCAB_SIZE = 50257
N_LAYERS = 8
D_MODEL = 512
N_HEADS = 8
D_FF_EXP = 512
NUM_EXPERTS = 16
NUM_FRAGS = 4
TOP_K_INNER = 2
SEQ_LEN = 256
CHUNK_SIZE = 32

# --- Training Budget (4,000 steps x 32 x 256 = 32.77M real tokens/model; ~28-34 min total on A100) ---
TRAIN_STEPS = 4000
BATCH_SIZE = 32
LR = 6e-4
MIN_LR = 6e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
BIAS_UPDATE_GAMMA = 0.002
ADAPTIVE_MASS_THRESH = 0.48   # Mount K=1 if top-1 fragment confidence >= 0.48, else mount K=2
EVAL_INTERVAL = 500
SEEDS = [42]                  # Change to [42, 123, 777] for multi-seed camera-ready paper error bars

print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Steps={TRAIN_STEPS} | Tokens/model={TRAIN_STEPS*BATCH_SIZE*SEQ_LEN/1e6:.2f}M")
print(f"Adaptive threshold={ADAPTIVE_MASS_THRESH} | Seeds={SEEDS}")
"""

CELL_2_DATASETS = r'''
from datasets import load_dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
EOS_ID = int(tokenizer.eos_token_id)

print("Loading 4 real domains (NO domain tags fed to models — emergent organization)...")

# 1. English Stories
ts_tr = load_dataset("roneneldan/TinyStories", split="train[:35000]")
ts_va = load_dataset("roneneldan/TinyStories", split="validation[:300]")
eng_train_docs = [str(r["text"]).strip() for r in ts_tr if str(r.get("text", "")).strip()]
eng_val_docs = [str(r["text"]).strip() for r in ts_va if str(r.get("text", "")).strip()]

# 2. Python Code
py_all = list(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:15500]"))
py_train_docs = []
for r in py_all[:15000]:
    inst = str(r.get("instruction", "")).strip()
    inp = str(r.get("input", "")).strip()
    out = str(r.get("output", "")).strip()
    if inst and out:
        t = f"{inst} ({inp})" if inp else inst
        py_train_docs.append(f"# Task: {t}\n{out}\n")

py_val_docs = []
py_val_items = []
for r in py_all[15000:]:
    inst = str(r.get("instruction", "")).strip()
    inp = str(r.get("input", "")).strip()
    out = str(r.get("output", "")).strip()
    if inst and out:
        t = f"{inst} ({inp})" if inp else inst
        py_val_docs.append(f"# Task: {t}\n{out}\n")
        py_val_items.append({"prompt": f"# Task: {t}\n", "ref": out})

# 3. Step-by-Step Math
_CALC_RE = re.compile(r"<<[^<>]*>>")
def _clean_math(txt: str) -> str:
    return _CALC_RE.sub("", str(txt)).strip()

mm_raw = load_dataset("meta-math/MetaMathQA", split="train[:25000]")
math_train_docs = []
for r in mm_raw:
    q = str(r.get("query") or r.get("instruction") or "").strip()
    a = _clean_math(r.get("response") or "")
    if q and a:
        math_train_docs.append(f"Problem: {q}\nSolution:\n{a}\n")

for r in load_dataset("openai/gsm8k", "main", split="train"):
    q = str(r.get("question", "")).strip()
    a = _clean_math(r.get("answer", ""))
    if q and a:
        math_train_docs.append(f"Problem: {q}\nSolution:\n{a}\n")

math_val_docs = [
    f"Problem: {str(r.get('question', '')).strip()}\nSolution:\n{_clean_math(r.get('answer', ''))}\n"
    for r in load_dataset("openai/gsm8k", "main", split="test[:250]")
    if str(r.get("question", "")).strip()
]

# 4. Science / Educational Web (FineWeb-Edu streaming with clean fallback to ARC + AG News)
sci_train_docs: list[str] = []
sci_val_docs: list[str] = []
try:
    fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for row in fw_stream:
        txt = str(row.get("text", "")).strip()
        if len(txt) > 200:
            if len(sci_train_docs) < 11500:
                sci_train_docs.append(txt[:2000])
            elif len(sci_val_docs) < 500:
                sci_val_docs.append(txt[:2000])
            else:
                break
    print(f"Loaded FineWeb-Edu streaming: train={len(sci_train_docs)}, val={len(sci_val_docs)}")
except Exception as exc:
    print(f"[fallback] FineWeb-Edu unavailable ({exc}); using ARC-Challenge + AG News for Domain 4.")
    for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"):
        opts = " ".join(f"({l}) {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        sci_train_docs.append(f"Science Question: {r['question']} Options: {opts} Answer: {r['answerKey']}")
    for r in load_dataset("fancyzhx/ag_news", split="train[:11000]"):
        sci_train_docs.append(str(r["text"]).strip())
    for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:200]"):
        opts = " ".join(f"({l}) {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        sci_val_docs.append(f"Science Question: {r['question']} Options: {opts} Answer: {r['answerKey']}")
    for r in load_dataset("fancyzhx/ag_news", split="test[:300]"):
        sci_val_docs.append(str(r["text"]).strip())


def pack_coherent_windows(docs: list[str], seq_len: int, max_windows: int, seed: int) -> np.ndarray:
    """Pack coherent same-domain documents into (N, seq_len + 1) windows."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    win_len = seq_len + 1
    windows: list[list[int]] = []
    buf: list[int] = []
    for idx in order:
        ids = tokenizer.encode(docs[int(idx)], add_special_tokens=False)
        ids.append(EOS_ID)
        buf.extend(ids)
        while len(buf) >= win_len:
            windows.append(buf[:win_len])
            buf = buf[win_len:]
            if len(windows) >= max_windows:
                return np.asarray(windows, dtype=np.int32)
    return np.asarray(windows, dtype=np.int32)


t_pack0 = time.perf_counter()
eng_train = pack_coherent_windows(eng_train_docs, SEQ_LEN, max_windows=16000, seed=101)
py_train = pack_coherent_windows(py_train_docs, SEQ_LEN, max_windows=16000, seed=102)
math_train = pack_coherent_windows(math_train_docs, SEQ_LEN, max_windows=16000, seed=103)
sci_train = pack_coherent_windows(sci_train_docs, SEQ_LEN, max_windows=16000, seed=104)

eng_val = pack_coherent_windows(eng_val_docs, SEQ_LEN, max_windows=180, seed=201)
py_val = pack_coherent_windows(py_val_docs, SEQ_LEN, max_windows=180, seed=202)
math_val = pack_coherent_windows(math_val_docs, SEQ_LEN, max_windows=180, seed=203)
sci_val = pack_coherent_windows(sci_val_docs, SEQ_LEN, max_windows=180, seed=204)

def make_pivot_split(left_arr: np.ndarray, right_arr: np.ndarray, limit: int = 180) -> np.ndarray:
    n = min(len(left_arr), len(right_arr), limit)
    out = np.zeros((n, SEQ_LEN + 1), dtype=np.int32)
    half = SEQ_LEN // 2
    out[:, :half] = left_arr[:n, :half]
    out[:, half:] = right_arr[:n, : (SEQ_LEN + 1 - half)]
    return out

pivot_math_py = make_pivot_split(math_val, py_val, limit=180)
pivot_sci_py = make_pivot_split(sci_val, py_val, limit=180)

print(
    f"Packed in {time.perf_counter()-t_pack0:.1f}s | Train: eng={len(eng_train)}, py={len(py_train)}, math={len(math_train)}, sci={len(sci_train)} | "
    f"Pivots: math->py={len(pivot_math_py)}, sci->py={len(pivot_sci_py)}"
)
'''

CELL_3_MODELS = r'''
# =============================================================================
# MODELS: Standard Token-MoE vs. RACHIS Elastic-Adaptive-K (K in {1, 2})
# =============================================================================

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
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=q.device).float() / self.head_dim))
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


class SharedPlusRoutedTokenMoE(nn.Module):
    """Standard DeepSeek-style token-level Top-K MoE + Shared Expert."""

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
        self.register_buffer("_ema_exp_load", torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32), persistent=False)
        self._last_selected_experts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
        return self.shared_expert(x) + routed, aux

    @torch.no_grad()
    def update_bias(self, gamma: float) -> None:
        self.exp_bias.add_(gamma * torch.sign((1.0 / self.num_experts) - self._ema_exp_load)).clamp_(-2.0, 2.0)


class RachisElasticFragmentMoE(nn.Module):
    """RACHIS Elastic-Adaptive-K Causal Fragment MoE:
      - Strictly causal shifted Chunk-32 outer router (ZERO future-token leakage!)
      - Supports route_mode in {'k1', 'k2', 'adaptive'}
      - Variable K in {1, 2} per (batch, chunk) selects 4 or 8 experts (leaving 50-75% untouched)
      - Inner Top-2 token routing over mounted fragment(s) + 1 always-on Shared Expert
    """

    def __init__(
        self,
        d_model: int,
        d_ff_exp: int,
        num_experts: int = 16,
        num_frags: int = 4,
        top_k: int = 2,
        chunk_size: int = 32,
        adaptive_mass_thresh: float = 0.48,
    ) -> None:
        super().__init__()
        assert num_experts % num_frags == 0
        self.num_experts = num_experts
        self.num_frags = num_frags
        self.experts_per_frag = num_experts // num_frags
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.adaptive_mass_thresh = adaptive_mass_thresh
        self.route_mode = "k1"

        self.shared_expert = SwiGLUFFN(d_model, d_ff_exp)
        self.frag_router = nn.Linear(d_model, num_frags, bias=False)
        self.inner_router = nn.Linear(d_model, num_experts, bias=False)

        scale = 0.02
        self.w_gate = nn.Parameter(torch.randn(num_experts, d_model, d_ff_exp) * scale)
        self.w_up = nn.Parameter(torch.randn(num_experts, d_model, d_ff_exp) * scale)
        self.w_down = nn.Parameter(torch.randn(num_experts, d_ff_exp, d_model) * (scale / math.sqrt(2)))

        self.register_buffer("frag_bias", torch.zeros(num_frags, dtype=torch.float32))
        self.register_buffer("exp_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("_ema_frag_load", torch.full((num_frags,), 1.0 / num_frags, dtype=torch.float32), persistent=False)
        self.register_buffer("_ema_exp_load", torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32), persistent=False)

        self._last_k_chosen: torch.Tensor | None = None
        self._last_frag_mask: torch.Tensor | None = None
        self._last_selected_experts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        c = self.chunk_size
        n_chunks = (seq_len + c - 1) // c

        # 1. Strictly causal chunk context vectors
        ctx_list = [x[:, 0, :]]
        for m in range(1, n_chunks):
            ctx_list.append(x[:, (m - 1) * c : m * c, :].mean(dim=1))
        ctxs = torch.stack(ctx_list, dim=1)  # (B, n_chunks, D)

        frag_logits = self.frag_router(ctxs)  # (B, n_chunks, F)
        frag_probs = F.softmax(frag_logits.float(), dim=-1)

        with torch.no_grad():
            frag_biased = frag_logits.detach().float() + self.frag_bias
            _, top2_frags = torch.topk(frag_biased, k=2, dim=-1)  # (B, n_chunks, 2)

            if self.route_mode == "k1":
                k_per_chunk = torch.ones((bsz, n_chunks), dtype=torch.long, device=x.device)
            elif self.route_mode == "k2":
                k_per_chunk = torch.full((bsz, n_chunks), 2, dtype=torch.long, device=x.device)
            elif self.route_mode == "adaptive":
                top1_true_p = frag_probs.gather(-1, top2_frags[:, :, :1]).squeeze(-1)  # (B, n_chunks)
                k_per_chunk = torch.where(
                    top1_true_p >= self.adaptive_mass_thresh,
                    torch.ones_like(top1_true_p, dtype=torch.long),
                    torch.full_like(top1_true_p, 2, dtype=torch.long),
                )
            else:
                raise ValueError(f"Unknown route_mode={self.route_mode}")

            # Build binary mask (B, n_chunks, F): top1 always active; top2 active only where k==2
            frag_mask = torch.zeros_like(frag_probs)
            frag_mask.scatter_(-1, top2_frags[:, :, :1], 1.0)
            second_src = (k_per_chunk == 2).float().unsqueeze(-1)
            frag_mask.scatter_add_(-1, top2_frags[:, :, 1:2], second_src)

            if self.training:
                f_counts = frag_mask.reshape(-1, self.num_frags).sum(dim=0)
                self._ema_frag_load.mul_(0.9).add_(0.1 * (f_counts / f_counts.sum().clamp_min(1.0)))

        self._last_k_chosen = k_per_chunk.detach()
        self._last_frag_mask = frag_mask.detach()

        # Straight-Through Estimator probability mass on active mounted fragment(s)
        p_active = (frag_probs * frag_mask).sum(dim=-1, keepdim=True)       # (B, n_chunks, 1)
        frag_ste = 1.0 - p_active.detach() + p_active

        # Expand fragment mask & STE scalar to token level: (B, T, E)
        tok_frag_mask = frag_mask.repeat_interleave(c, dim=1)[:, :seq_len, :]         # (B, T, F)
        tok_exp_mask = tok_frag_mask.repeat_interleave(self.experts_per_frag, dim=-1) # (B, T, E)
        tok_ste = frag_ste.repeat_interleave(c, dim=1)[:, :seq_len, :]                # (B, T, 1)

        # 2. Inner token router strictly masked to mounted fragment(s)
        inner_logits = self.inner_router(x)                                           # (B, T, E)
        masked_inner = inner_logits.float() - (1.0 - tok_exp_mask) * 1e4

        with torch.no_grad():
            biased_inner = masked_inner.detach() + self.exp_bias.view(1, 1, -1)
            sel_exp = torch.topk(biased_inner, k=self.top_k, dim=-1).indices          # (B, T, 2)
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
        return self.shared_expert(x) + routed, aux

    @torch.no_grad()
    def update_bias(self, gamma: float) -> None:
        self.frag_bias.add_(gamma * torch.sign((1.0 / self.num_frags) - self._ema_frag_load)).clamp_(-2.0, 2.0)
        self.exp_bias.add_(gamma * torch.sign((1.0 / self.num_experts) - self._ema_exp_load)).clamp_(-2.0, 2.0)


class TransformerBlock(nn.Module):
    def __init__(self, ffn: nn.Module, d_model: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        self.ln2 = RMSNorm(d_model)
        self.ffn = ffn

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x))
        ffn_out, aux = self.ffn(self.ln2(x))
        return x + ffn_out, aux


class BenchmarkLM(nn.Module):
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
        adaptive_mass_thresh: float = 0.48,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.arch_kind = arch_kind
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.num_experts = num_experts
        self.num_frags = num_frags
        self.chunk_size = chunk_size
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        blocks = []
        for _ in range(n_layers):
            if arch_kind == "token_moe":
                ffn = SharedPlusRoutedTokenMoE(d_model, d_ff_exp, num_experts=num_experts, top_k=top_k)
            elif arch_kind == "rachis_elastic":
                ffn = RachisElasticFragmentMoE(
                    d_model,
                    d_ff_exp,
                    num_experts=num_experts,
                    num_frags=num_frags,
                    top_k=top_k,
                    chunk_size=chunk_size,
                    adaptive_mass_thresh=adaptive_mass_thresh,
                )
            else:
                raise ValueError(f"Unknown arch_kind={arch_kind}")
            blocks.append(TransformerBlock(ffn, d_model, n_heads, max_seq_len=max_seq_len))
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, std=0.02)

    def set_route_mode(self, route_mode: str) -> None:
        if self.arch_kind != "rachis_elastic":
            return
        for blk in self.blocks:
            blk.ffn.route_mode = route_mode

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        x = self.tok_emb(input_ids)
        aux_sum = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            x, aux = blk(x)
            aux_sum = aux_sum + aux
        logits = self.lm_head(self.ln_f(x))
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, self.vocab_size).float(), labels[:, 1:].reshape(-1))
            aux_coef = 0.01 if self.arch_kind == "rachis_elastic" else 0.001
            loss = ce + aux_coef * (aux_sum / self.n_layers)
            return logits, loss, ce.detach()
        return logits

    @torch.no_grad()
    def update_load_balance_biases(self, gamma: float) -> None:
        for blk in self.blocks:
            blk.ffn.update_bias(gamma)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 110, eos_token_id: int | None = None) -> torch.Tensor:
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            logits = self(idx_cond)
            nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_token_id is not None and int(nxt[0, 0].item()) == eos_token_id:
                break
        return idx

    def count_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        routed_per_layer = sum(
            p.numel()
            for p in (self.blocks[0].ffn.w_gate, self.blocks[0].ffn.w_up, self.blocks[0].ffn.w_down)
        )
        inactive = self.n_layers * routed_per_layer * (1.0 - TOP_K_INNER / self.num_experts)
        return int(total), int(round(total - inactive))
'''

CELL_4_TRAIN = r"""
def sample_4domain_batch(batch_size: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    b = batch_size // 4
    chunks = [
        eng_train[rng.integers(0, len(eng_train), size=b)],
        py_train[rng.integers(0, len(py_train), size=b)],
        math_train[rng.integers(0, len(math_train), size=b)],
        sci_train[rng.integers(0, len(sci_train), size=batch_size - 3 * b)],
    ]
    arr = np.concatenate(chunks, axis=0)
    rng.shuffle(arr, axis=0)
    return torch.tensor(arr, dtype=torch.long, device=device)


@torch.no_grad()
def quick_val_ppl(model: BenchmarkLM, arrays: list[np.ndarray], device: torch.device) -> float:
    model.eval()
    if model.arch_kind == "rachis_elastic":
        model.set_route_mode("adaptive")
    losses = []
    for arr in arrays:
        xb = torch.tensor(arr[:64], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, ce = model(xb, labels=xb)
        losses.append(float(ce.item()))
    model.train()
    return round(float(math.exp(min(20.0, float(np.mean(losses))))), 2)


def train_model_from_scratch(arch_kind: str, label: str, seed: int) -> tuple[BenchmarkLM, dict]:
    print(f"\n==================== Training {label} (seed={seed}) ====================")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")

    model = BenchmarkLM(
        arch_kind=arch_kind,
        vocab_size=VOCAB_SIZE,
        n_layers=N_LAYERS,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_ff_exp=D_FF_EXP,
        num_experts=NUM_EXPERTS,
        num_frags=NUM_FRAGS,
        top_k=TOP_K_INNER,
        chunk_size=CHUNK_SIZE,
        adaptive_mass_thresh=ADAPTIVE_MASS_THRESH,
        max_seq_len=SEQ_LEN + 1,
    ).to(device)

    tot_p, act_p = model.count_params()
    print(f"[{label}] Total={tot_p/1e6:.2f}M | Active/tok={act_p/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(seed + 777)

    def _get_lr(step: int) -> float:
        if step <= WARMUP_STEPS:
            return LR * step / WARMUP_STEPS
        prog = (step - WARMUP_STEPS) / max(1, TRAIN_STEPS - WARMUP_STEPS)
        return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))

    history = []
    model.train()
    t0 = time.perf_counter()
    ce_acc = []

    for step in range(1, TRAIN_STEPS + 1):
        lr_now = _get_lr(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if arch_kind == "rachis_elastic":
            # Elastic-K Matryoshka training: 50% K=1, 50% K=2
            model.set_route_mode("k1" if (step % 2 == 1) else "k2")

        xb = sample_4domain_batch(BATCH_SIZE, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, ce = model(xb, labels=xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_load_balance_biases(BIAS_UPDATE_GAMMA)
        ce_acc.append(float(ce.item()))

        if step == 1 or step % EVAL_INTERVAL == 0:
            vppl = quick_val_ppl(model, [eng_val, py_val, math_val, sci_val], device)
            mean_ce = float(np.mean(ce_acc[-100:]))
            diag = ""
            if arch_kind == "rachis_elastic":
                u_f = [
                    len(torch.nonzero(b.ffn._last_frag_mask.sum(dim=(0, 1))))
                    for b in model.blocks
                ]
                u_e = [len(torch.unique(b.ffn._last_selected_experts)) for b in model.blocks]
                diag = f" | frags_used={np.mean(u_f):.1f}/{NUM_FRAGS} | exps_used={np.mean(u_e):.1f}/{NUM_EXPERTS}"
            else:
                u_e = [len(torch.unique(b.ffn._last_selected_experts)) for b in model.blocks]
                diag = f" | exps_used={np.mean(u_e):.1f}/{NUM_EXPERTS}"
            elapsed = time.perf_counter() - t0
            print(f"  step {step:4d}/{TRAIN_STEPS} | ce={mean_ce:.3f} | val_ppl(adapt)={vppl:6.2f} | {elapsed:5.1f}s{diag}")
            history.append({"step": step, "train_ce": round(mean_ce, 4), "val_ppl": vppl, "elapsed_s": round(elapsed, 1)})

    return model.cpu(), {
        "label": label,
        "arch_kind": arch_kind,
        "seed": seed,
        "total_params": tot_p,
        "active_params": act_p,
        "train_time_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }
"""

CELL_5_EVAL = r'''
# =============================================================================
# 4-WAY HELD-OUT EVALUATION:
#   Token-MoE vs. RACHIS K=1 vs. RACHIS K=2 vs. RACHIS Adaptive-K {1, 2}
# =============================================================================

def check_python_syntax_valid(prompt: str, completion: str) -> bool:
    text = prompt + completion
    if "# Task:" in completion:
        text = prompt + completion.split("# Task:")[0]
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else text
    lines = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 2:
        return False
    try:
        tree = ast.parse(code)
        return len(tree.body) > 0
    except SyntaxError:
        return False


def _simulate_io_25pct_vram(model: BenchmarkLM, eval_arr: np.ndarray, mode_label: str, device: torch.device) -> dict:
    """LRU L1 simulation under 25% VRAM budget (4/16 experts/layer)."""
    xb = torch.tensor(eval_arr, dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(xb)

    l1_misses = []
    uniq_per_chunk = []
    k_vals = []
    for blk in model.blocks:
        sel = blk.ffn._last_selected_experts.cpu().numpy()
        if hasattr(blk.ffn, "_last_k_chosen") and blk.ffn._last_k_chosen is not None:
            k_vals.extend(blk.ffn._last_k_chosen.cpu().numpy().reshape(-1).tolist())
        bsz, seq_t, _ = sel.shape
        for b in range(bsz):
            lru = []
            misses = 0
            for start in range(0, seq_t, CHUNK_SIZE):
                ch_exps = np.unique(sel[b, start : start + CHUNK_SIZE])
                uniq_per_chunk.append(int(len(ch_exps)))
                for e in ch_exps.tolist():
                    if e in lru:
                        lru.remove(e)
                        lru.append(e)
                    else:
                        misses += 1
                        if len(lru) >= 4:
                            lru.pop(0)
                        lru.append(e)
            l1_misses.append(misses)

    mean_misses_layer = float(np.mean(l1_misses))
    total_misses_8l = round(mean_misses_layer * N_LAYERS, 2)
    is_frag = model.arch_kind == "rachis_elastic"
    mean_k = round(float(np.mean(k_vals)), 3) if k_vals else 4.0
    # In fragment mode, missing experts come in contiguous 4-expert fragment reads
    faults_8l = round(total_misses_8l / (4.0 if is_frag else 1.0), 2)
    ssd_ms = (250.0 / 1135.6) * 1000.0 if is_frag else (62.5 / 1135.6) * 1000.0
    faults_32l = mean_misses_layer * 32.0 / (4.0 if is_frag else 1.0)
    proj_nvme = round(SEQ_LEN / max(1e-6, (faults_32l * ssd_ms) / 1000.0 + 256 * 0.015), 2)
    return {
        "mode": mode_label,
        "mean_k_frags": mean_k,
        "mean_unique_experts_per_chunk32": round(float(np.mean(uniq_per_chunk)), 2),
        "mean_l1_misses_per_256tok_8layers": total_misses_8l,
        "mean_ssd_page_faults_per_256tok_8layers": faults_8l,
        "projected_100gb_nvme_tok_s": proj_nvme,
    }


@torch.no_grad()
def evaluate_operating_point(model: BenchmarkLM, route_mode: str | None, tag: str) -> dict:
    device = torch.device("cuda")
    model = model.to(device).eval()
    if route_mode is not None:
        model.set_route_mode(route_mode)

    splits = {
        "english": eng_val,
        "python": py_val,
        "math": math_val,
        "science": sci_val,
        "pivot_math_py": pivot_math_py,
        "pivot_sci_py": pivot_sci_py,
    }
    ppls = {}
    k_by_split = {}
    for sname, arr in splits.items():
        ces = []
        split_ks = []
        for start in range(0, len(arr), 32):
            xb = torch.tensor(arr[start : start + 32], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, ce = model(xb, labels=xb)
            ces.append(float(ce.item()))
            if model.arch_kind == "rachis_elastic":
                for blk in model.blocks:
                    split_ks.extend(blk.ffn._last_k_chosen.cpu().numpy().reshape(-1).tolist())
        ppls[sname] = round(float(math.exp(min(20.0, float(np.mean(ces))))), 2)
        if split_ks:
            k_by_split[sname] = {
                "mean_k": round(float(np.mean(split_ks)), 3),
                "pct_k2": round(100.0 * float(np.mean(np.array(split_ks) == 2)), 1),
            }

    ppls["mean_single"] = round(float(np.mean([ppls["english"], ppls["python"], ppls["math"], ppls["science"]])), 2)
    ppls["mean_pivot"] = round(float(np.mean([ppls["pivot_math_py"], ppls["pivot_sci_py"]])), 2)
    ppls["mean_overall"] = round(float(np.mean([ppls[k] for k in splits])), 2)

    # Python AST validity (30 held-out prompts)
    py_ok = 0
    for item in py_val_items[:30]:
        ids = torch.tensor([tokenizer.encode(item["prompt"], add_special_tokens=False)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=110, eos_token_id=EOS_ID)
        comp = tokenizer.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
        if check_python_syntax_valid(item["prompt"], comp):
            py_ok += 1
    py_ast_pct = round(100.0 * py_ok / max(1, min(30, len(py_val_items))), 2)

    eval_mix = np.concatenate([eng_val[:24], py_val[:24], math_val[:24], sci_val[:24]], axis=0)
    io_stats = _simulate_io_25pct_vram(model, eval_mix, tag, device)

    spec_stats = {}
    if model.arch_kind == "rachis_elastic" and route_mode == "k1":
        dom_map = {}
        for dname, darr in [("english", eng_val[:48]), ("python", py_val[:48]), ("math", math_val[:48]), ("science", sci_val[:48])]:
            dxb = torch.tensor(darr, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(dxb)
            hist = np.zeros(NUM_FRAGS, dtype=np.float64)
            for blk in model.blocks:
                hist += blk.ffn._last_frag_mask.cpu().numpy().sum(axis=(0, 1))
            dom_map[dname] = (100.0 * hist / max(1.0, hist.sum())).round(1).tolist()
        mat = np.array(list(dom_map.values())) / 100.0
        spec_stats = {
            "domain_to_fragment_pct": dom_map,
            "mean_top_fragment_purity_pct": round(float(np.mean(np.max(mat, axis=1)) * 100.0), 1),
        }

    model.cpu()
    torch.cuda.empty_cache()
    print(f"[{tag:20s}] MeanPPL={ppls['mean_overall']:5.2f} (single={ppls['mean_single']:5.2f}, pivot={ppls['mean_pivot']:5.2f}) | PyAST={py_ast_pct:5.1f}% | meanK={io_stats['mean_k_frags']:.2f} | faults={io_stats['mean_ssd_page_faults_per_256tok_8layers']:5.1f} | {io_stats['projected_100gb_nvme_tok_s']} tok/s")
    if k_by_split:
        print(f"   Adaptive/K-per-split: {k_by_split}")
    if spec_stats:
        print(f"   4-Domain Specialization (% to Frags 0..3): {spec_stats}")
    return {
        "tag": tag,
        "perplexity": ppls,
        "k_by_split": k_by_split,
        "python_ast_valid_pct": py_ast_pct,
        "io_simulation_25pct_vram": io_stats,
        "fragment_specialization": spec_stats,
    }


seed_runs = []
for seed in SEEDS:
    tok_model, tok_meta = train_model_from_scratch("token_moe", "Token-MoE-141M", seed)
    rac_model, rac_meta = train_model_from_scratch("rachis_elastic", "RACHIS-Elastic-141M", seed)

    evals = {
        "token_moe": evaluate_operating_point(tok_model, None, "Token-MoE-141M"),
        "rachis_k1": evaluate_operating_point(rac_model, "k1", "RACHIS-Fixed-K1"),
        "rachis_k2": evaluate_operating_point(rac_model, "k2", "RACHIS-Fixed-K2"),
        "rachis_adaptive": evaluate_operating_point(rac_model, "adaptive", "RACHIS-Adaptive-K12"),
    }
    seed_runs.append({"seed": seed, "train": {"token_moe": tok_meta, "rachis_elastic": rac_meta}, "eval": evals})
'''

CELL_6_REPORT = r"""
print("\n================ EXP-020 ELASTIC-ADAPTIVE-K SUMMARY ================")
for r in seed_runs:
    print(f"--- Seed {r['seed']} ---")
    for k in ("token_moe", "rachis_k1", "rachis_k2", "rachis_adaptive"):
        e = r["eval"][k]
        p = e["perplexity"]
        io = e["io_simulation_25pct_vram"]
        print(
            f"  {e['tag']:20s} | PPL={p['mean_overall']:5.2f} (S={p['mean_single']:5.2f}, Piv={p['mean_pivot']:5.2f}) | "
            f"PyAST={e['python_ast_valid_pct']:5.1f}% | meanK={io['mean_k_frags']:4.2f} | "
            f"faults={io['mean_ssd_page_faults_per_256tok_8layers']:5.1f} | NVMe={io['projected_100gb_nvme_tok_s']:5.2f} tok/s"
        )

report = {
    "experiment": "EXP-020",
    "title": "From-Scratch Elastic-Adaptive-K (1 or 2) Fragment-Native MoE on 4 Domains & Cross-Domain Pivots",
    "gpu_name": gpu_name,
    "vram_gb": round(vram_gb, 2),
    "config": {
        "n_layers": N_LAYERS,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "d_ff_exp": D_FF_EXP,
        "num_experts": NUM_EXPERTS,
        "num_frags": NUM_FRAGS,
        "top_k_inner": TOP_K_INNER,
        "seq_len": SEQ_LEN,
        "chunk_size": CHUNK_SIZE,
        "train_steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "tokens_per_model": TRAIN_STEPS * BATCH_SIZE * SEQ_LEN,
        "adaptive_mass_thresh": ADAPTIVE_MASS_THRESH,
        "seeds": SEEDS,
    },
    "runs": seed_runs,
}

out_path = "/content/exp_020_colab_elastic_fragment_moe.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(f"\nSaved full report to {out_path}")

try:
    from google.colab import files
    files.download(out_path)
except Exception as exc:
    print(f"Manual download mode ({exc}); download {out_path} from the left Files pane.")
"""


def build_notebook() -> dict:
    return {
        "cells": [
            md_cell(CELL_0_MD),
            code_cell(CELL_1_SETUP),
            code_cell(CELL_2_DATASETS),
            code_cell(CELL_3_MODELS),
            code_cell(CELL_4_TRAIN),
            code_cell(CELL_5_EVAL),
            code_cell(CELL_6_REPORT),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    nb = build_notebook()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # 1. AST syntax check on every code cell
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        ast.parse(src)
        print(f"[ok] Cell {idx} AST syntax valid")

    # 2. Local PyTorch verification
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ns: dict = {
        "np": np,
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": __import__("math"),
        "re": __import__("re"),
        "ast": ast,
        "TOP_K_INNER": 2,
    }
    exec("".join(nb["cells"][3]["source"]), ns)
    c5_src = "".join(nb["cells"][5]["source"])
    c5_defs = c5_src[c5_src.index("def check_python_syntax_valid"): c5_src.index("\ndef _simulate_io_25pct_vram")]
    exec(c5_defs, ns)

    BenchmarkLM = ns["BenchmarkLM"]

    for arch in ("token_moe", "rachis_elastic"):
        torch.manual_seed(0)
        m = BenchmarkLM(
            arch_kind=arch,
            vocab_size=256,
            n_layers=2,
            d_model=64,
            n_heads=4,
            d_ff_exp=64,
            num_experts=16,
            num_frags=4,
            top_k=2,
            chunk_size=8,
            adaptive_mass_thresh=0.48,
            max_seq_len=64,
        )

        # Test seq_len > max_seq_len (65 > 64) RoPE dynamic extension
        m.eval()
        xb_over = torch.randint(0, 256, (1, 65))
        with torch.no_grad():
            assert m(xb_over).shape == (1, 65, 256), f"{arch} RoPE dynamic extension failed"

        # Strict Causality across k1, k2, adaptive
        modes = ["k1", "k2", "adaptive"] if arch == "rachis_elastic" else [None]
        x1 = torch.randint(0, 256, (2, 32))
        x2 = x1.clone()
        x2[:, 16:] = (x2[:, 16:] + 7) % 256
        x3 = x1.clone()
        x3[:, 7] = (x3[:, 7] + 13) % 256

        for rmode in modes:
            if rmode is not None:
                m.set_route_mode(rmode)
            with torch.no_grad():
                l1 = m(x1)
                l2 = m(x2)
                l3 = m(x3)
            assert torch.allclose(l1[:, :16, :], l2[:, :16, :], atol=1e-5), f"{arch}/{rmode} leaked future tokens 16..31!"
            assert torch.allclose(l1[:, :7, :], l3[:, :7, :], atol=1e-5), f"{arch}/{rmode} leaked intra-chunk token 7!"

            if arch == "rachis_elastic":
                ffn = m.blocks[0].ffn
                b0_c1 = torch.unique(ffn._last_selected_experts[0, 8:16, :]).numel()
                k_val = int(ffn._last_k_chosen[0, 1].item())
                assert b0_c1 <= 4 * k_val, f"Chunk exceeded {4*k_val} experts for mode={rmode}: got {b0_c1}"

        # Gradient flow + bias update across k1 and k2
        m.train()
        for rmode in modes[:2]:
            if rmode is not None:
                m.set_route_mode(rmode)
            m.zero_grad()
            _, loss, _ = m(x1, labels=x1)
            loss.backward()
            assert m.tok_emb.weight.grad is not None
            if arch == "rachis_elastic":
                ffn = m.blocks[0].ffn
                assert ffn.frag_router.weight.grad is not None
                assert ffn.inner_router.weight.grad is not None
                assert ffn.w_gate.grad is not None
                assert ffn.shared_expert.w_gate.weight.grad is not None

        if arch == "rachis_elastic":
            ffn = m.blocks[0].ffn
            b_before = ffn.frag_bias.clone()
            ffn._ema_frag_load.copy_(torch.tensor([0.70, 0.10, 0.10, 0.10]))
            m.update_load_balance_biases(0.01)
            assert ffn.frag_bias[0] < b_before[0] and ffn.frag_bias[1] > b_before[1]

        # .generate() cross-chunk test
        m.eval()
        if arch == "rachis_elastic":
            m.set_route_mode("adaptive")
        gen = m.generate(torch.randint(0, 256, (1, 10)), max_new_tokens=18)
        assert gen.shape == (1, 28)
        print(f"[ok] {arch:16s} passed RoPE>max, strict causality, chunk containment, STE/grads, bias update, .generate()")

    assert ns["check_python_syntax_valid"]("# Task: add\n", "def add(a, b):\n    return a + b\n")
    assert not ns["check_python_syntax_valid"]("# Task: add\n", "def add(a, b:\n    return ???")
    json.dumps({"ok": True})
    print(f"\nALL CHECKS PASSED -> Ready for Colab A100: {NB_PATH}")


if __name__ == "__main__":
    main()
