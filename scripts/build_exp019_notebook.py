"""Generates and validates notebooks/rachis_exp019_colab_from_scratch_fragment_moe.ipynb
and runs strict local PyTorch causality, gradient, generation, and scorer tests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "rachis_exp019_colab_from_scratch_fragment_moe.ipynb"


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
# RACHIS `EXP-019`: True From-Scratch Pretraining — `Dense` vs. `Standard Token-MoE` vs. `RACHIS Causal Fragment-Native MoE`

**Why `EXP-019` exists:** In `EXP-018`, post-hoc LoRA patching over frozen pretrained experts hit `100%` of stock `ARC-Challenge` (`70%`) yet collapsed on multi-step `HumanEval` (`44% -> 4%`) and `MATH-500` (`24% -> 0%`). **`EXP-019` tests whether training a Fragment-Native MoE from Step 0 eliminates that collapse completely.**

### Key Architectural Difference vs. Prior Work (`Lory`, `arXiv:2405.03133`)
- **`Lory`** soft-merges parameters across **all** experts for every segment, so inference still must read `100%` of expert weights.
- **`RACHIS Fragment-Native MoE`** trains a **2-level discrete hierarchy from Step 0**:
  1. **Strictly Causal Shifted Chunk-32 Outer Fragment Gate:** Chunk `m` mounts **1 of 4 discrete fragments (`25%` of routed experts)** predicted from Chunk `m-1` (Chunk `0` uses token `0` only — **zero future-token leakage**). Unselected `75%` of weights stay untouched on SSD/RAM.
  2. **Inner Token Router + Always-On Shared Spine:** Inside the mounted 4-expert fragment + 1 Shared Expert, tokens still choose `Top-2` fine-grained paths at zero I/O cost.
  3. **DeepSeek-V3 Auxiliary-Loss-Free Bias Balancing:** Prevents fragment/expert death without corrupting language-modeling gradients.

### Privacy Guarantees
- **No Google Drive access:** Never calls `drive.mount()`. Runs strictly in temporary `/content`.
- **No tokens needed:** Uses public ungated `openai-community/gpt2` tokenizer, `roneneldan/TinyStories`, `iamtarun/python_code_instructions_18k_alpaca`, `meta-math/MetaMathQA`, and `openai/gsm8k`.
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
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "Enable A100 GPU: Runtime -> Change runtime type -> A100"
torch.set_float32_matmul_precision("high")

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

# --- Active-FLOP-Matched Architecture Config (~53M active across all 3 models; ~141M total for MoEs) ---
TOKENIZER_ID = "openai-community/gpt2"
VOCAB_SIZE = 50257
N_LAYERS = 8
D_MODEL = 512
N_HEADS = 8
D_FF_EXP = 512
NUM_EXPERTS = 16
NUM_FRAGS = 4               # 4 experts per fragment
TOP_K_INNER = 2             # Top-2 routed experts + 1 always-on Shared Expert => 3 * 512 = 1536 active FFN width
DENSE_D_FF = 1536           # Exact active-FLOP match to MoE (3 * D_FF_EXP)
SEQ_LEN = 256
CHUNK_SIZE = 32

# --- Training Budget (5,000 steps x 32 x 256 = 40.96M real BPE tokens per model; ~20-25 min total on A100) ---
TRAIN_STEPS = 5000
BATCH_SIZE = 32
LR = 6e-4
MIN_LR = 6e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
BIAS_UPDATE_GAMMA = 0.002   # DeepSeek-V3 auxiliary-loss-free balancing step
EVAL_INTERVAL = 500

print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Steps={TRAIN_STEPS} | Tokens/model={TRAIN_STEPS*BATCH_SIZE*SEQ_LEN/1e6:.2f}M")
"""

CELL_2_DATASETS = r'''
from datasets import load_dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
EOS_ID = int(tokenizer.eos_token_id)

print("Loading real 3-domain training + held-out corpora (English + Python + Math)...")

# 1. English Stories (TinyStories)
ts_train_raw = load_dataset("roneneldan/TinyStories", split="train[:45000]")
ts_val_raw = load_dataset("roneneldan/TinyStories", split="validation[:400]")
eng_train_docs = [f"Story:\n{str(r['text']).strip()}\n" for r in ts_train_raw if str(r.get("text", "")).strip()]
eng_val_docs = [f"Story:\n{str(r['text']).strip()}\n" for r in ts_val_raw if str(r.get("text", "")).strip()]

# 2. Python Code (Python Code Alpaca — held-out tail for AST syntax evaluation)
py_all = list(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:16600]"))
py_train_docs = []
for r in py_all[:16000]:
    inst = str(r.get("instruction", "")).strip()
    inp = str(r.get("input", "")).strip()
    out = str(r.get("output", "")).strip()
    if inst and out:
        task_txt = f"{inst} ({inp})" if inp else inst
        py_train_docs.append(f"# Task: {task_txt}\n{out}\n")

py_val_items = []
py_val_docs = []
for r in py_all[16000:]:
    inst = str(r.get("instruction", "")).strip()
    inp = str(r.get("input", "")).strip()
    out = str(r.get("output", "")).strip()
    if inst and out:
        task_txt = f"{inst} ({inp})" if inp else inst
        py_val_docs.append(f"# Task: {task_txt}\n{out}\n")
        py_val_items.append({"prompt": f"# Task: {task_txt}\n", "ref": out})

# 3. Step-by-Step Math (MetaMathQA + GSM8K train; GSM8K test strictly held out!)
_CALC_RE = re.compile(r"<<[^<>]*>>")

def _clean_math(txt: str) -> str:
    return _CALC_RE.sub("", str(txt)).strip()

mm_raw = load_dataset("meta-math/MetaMathQA", split="train[:35000]")
math_train_docs = []
for r in mm_raw:
    q = str(r.get("query") or r.get("instruction") or "").strip()
    a = _clean_math(r.get("response") or "")
    if q and a:
        math_train_docs.append(f"Problem: {q}\nSolution:\n{a}\n")

gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
for r in gsm_tr:
    q = str(r.get("question", "")).strip()
    a = _clean_math(r.get("answer", ""))
    if q and a:
        math_train_docs.append(f"Problem: {q}\nSolution:\n{a}\n")

gsm_te = load_dataset("openai/gsm8k", "main", split="test[:300]")
math_val_docs = []
math_val_items = []
for r in gsm_te:
    q = str(r.get("question", "")).strip()
    a_raw = str(r.get("answer", ""))
    a_clean = _clean_math(a_raw)
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", a_raw)
    if q and a_clean:
        math_val_docs.append(f"Problem: {q}\nSolution:\n{a_clean}\n")
        if m:
            math_val_items.append({
                "prompt": f"Problem: {q}\nSolution:\n",
                "gold_num": m.group(1).replace(",", ""),
            })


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
eng_train = pack_coherent_windows(eng_train_docs, SEQ_LEN, max_windows=22000, seed=101)
py_train = pack_coherent_windows(py_train_docs, SEQ_LEN, max_windows=22000, seed=102)
math_train = pack_coherent_windows(math_train_docs, SEQ_LEN, max_windows=22000, seed=103)

eng_val = pack_coherent_windows(eng_val_docs, SEQ_LEN, max_windows=200, seed=201)
py_val = pack_coherent_windows(py_val_docs, SEQ_LEN, max_windows=200, seed=202)
math_val = pack_coherent_windows(math_val_docs, SEQ_LEN, max_windows=200, seed=203)

# Topic-Pivot held-out set: first 128 tokens from English/Math -> sharp switch to 128 tokens of Python!
n_piv = min(len(eng_val), len(py_val), len(math_val), 200)
piv_arr = np.zeros((n_piv, SEQ_LEN + 1), dtype=np.int32)
half = SEQ_LEN // 2
for i in range(n_piv):
    left = eng_val[i, :half] if (i % 2 == 0) else math_val[i, :half]
    right = py_val[i, : (SEQ_LEN + 1 - half)]
    piv_arr[i, :half] = left
    piv_arr[i, half:] = right
pivot_val = piv_arr

print(
    f"Packed in {time.perf_counter()-t_pack0:.1f}s | Train windows: eng={len(eng_train)}, py={len(py_train)}, math={len(math_train)} | "
    f"Val windows: eng={len(eng_val)}, py={len(py_val)}, math={len(math_val)}, pivot={len(pivot_val)}"
)
'''

CELL_3_MODELS = r'''
# =============================================================================
# SHARED MODERN TRANSFORMER + 3 COMPARED ARCHITECTURES
#   1. DenseTransformer        (active = total = ~53M)
#   2. TokenMoETransformer     (active ~53M, total ~141M, token-level Top-2)
#   3. RachisFragmentMoETransformer (active ~53M, total ~141M, Causal Chunk-32 Frag-1/4 -> Inner Top-2)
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
    # x: (B, H, T, D_h), cos/sin: (1, 1, T, D_h//2)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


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

        cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
        sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
        if cos.shape[2] < seq_len:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=q.device).float() / self.head_dim))
            t = torch.arange(seq_len, device=q.device).float()
            freqs = torch.outer(t, inv_freq)
            cos = torch.cos(freqs)[None, None, :, :].to(dtype=q.dtype)
            sin = torch.sin(freqs)[None, None, :, :].to(dtype=q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.proj(attn_out)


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
    """Fast sorted bincount sparse SwiGLU MoE dispatch."""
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
    """Standard DeepSeek-style token-level Top-K MoE + Shared Expert + aux-loss-free bias."""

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
                emp = counts / counts.sum().clamp_min(1.0)
                self._ema_exp_load.mul_(0.9).add_(0.1 * emp)

        self._last_selected_experts = sel_exp.detach().view(bsz, seq_len, self.top_k)
        sel_w = probs.gather(-1, sel_exp)
        sel_w = sel_w / sel_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        routed = _dispatch_sparse_experts(
            x_flat, sel_exp, sel_w.to(x.dtype), self.w_gate, self.w_up, self.w_down, self.num_experts
        ).view(bsz, seq_len, d_model)
        shared = self.shared_expert(x)

        # Tiny differentiable load-balance tie-breaker (0.001 scale applied outside)
        mean_prob = probs.mean(dim=0)
        aux = self.num_experts * torch.sum(mean_prob * mean_prob)
        return shared + routed, aux

    @torch.no_grad()
    def update_bias(self, gamma: float) -> None:
        target = 1.0 / self.num_experts
        self.exp_bias.add_(gamma * torch.sign(target - self._ema_exp_load)).clamp_(-2.0, 2.0)


class RachisCausalFragmentMoE(nn.Module):
    """RACHIS 2-Level Fragment-Native MoE:
      Outer (every C=32 tokens): STRICTLY CAUSAL shifted chunk router picks 1/4 fragments
        - Chunk 0 uses h[:, 0, :] only (ZERO future-token leakage!)
        - Chunk m>=1 uses mean(h[:, (m-1)*C : m*C, :])
      Inner (per token): picks Top-2 strictly inside the mounted 4-expert fragment + 1 Shared Expert.
    """

    def __init__(
        self,
        d_model: int,
        d_ff_exp: int,
        num_experts: int = 16,
        num_frags: int = 4,
        top_k: int = 2,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        assert num_experts % num_frags == 0
        self.num_experts = num_experts
        self.num_frags = num_frags
        self.experts_per_frag = num_experts // num_frags
        self.top_k = top_k
        self.chunk_size = chunk_size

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
        self.register_buffer("_exp_offsets", torch.arange(self.experts_per_frag, dtype=torch.long), persistent=False)

        self._last_selected_frags: torch.Tensor | None = None
        self._last_selected_experts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        c = self.chunk_size
        n_chunks = (seq_len + c - 1) // c

        # 1. STRICTLY CAUSAL chunk contexts (zero peeking into future tokens!)
        ctx_list = [x[:, 0, :]]
        for m in range(1, n_chunks):
            ctx_list.append(x[:, (m - 1) * c : m * c, :].mean(dim=1))
        ctxs = torch.stack(ctx_list, dim=1)  # (B, n_chunks, D)

        frag_logits = self.frag_router(ctxs)  # (B, n_chunks, F)
        frag_probs = F.softmax(frag_logits.float(), dim=-1)

        with torch.no_grad():
            frag_biased = frag_logits.detach().float() + self.frag_bias
            frag_id = torch.argmax(frag_biased, dim=-1)  # (B, n_chunks)
            if self.training:
                f_counts = torch.bincount(frag_id.reshape(-1), minlength=self.num_frags).float()
                f_emp = f_counts / f_counts.sum().clamp_min(1.0)
                self._ema_frag_load.mul_(0.9).add_(0.1 * f_emp)

        self._last_selected_frags = frag_id.detach()  # (B, n_chunks)
        p_sel = frag_probs.gather(-1, frag_id.unsqueeze(-1))  # (B, n_chunks, 1)
        frag_ste = 1.0 - p_sel.detach() + p_sel

        # Expand fragment choice + STE factor across tokens inside each chunk
        tok_frag = frag_id.repeat_interleave(c, dim=1)[:, :seq_len]         # (B, T)
        tok_ste = frag_ste.repeat_interleave(c, dim=1)[:, :seq_len, :]     # (B, T, 1)

        # 2. Inner token router restricted to the 4 experts of the mounted fragment
        inner_logits = self.inner_router(x)                                 # (B, T, E)
        base_off = tok_frag.unsqueeze(-1) * self.experts_per_frag + self._exp_offsets.view(1, 1, -1)
        cand_logits = inner_logits.gather(-1, base_off)                     # (B, T, 4)

        with torch.no_grad():
            cand_biased = cand_logits.detach().float() + self.exp_bias[base_off]
            local_top = torch.topk(cand_biased, k=self.top_k, dim=-1).indices  # (B, T, 2)
            sel_exp = base_off.gather(-1, local_top)                        # (B, T, 2) global expert IDs
            if self.training:
                e_counts = torch.bincount(sel_exp.reshape(-1), minlength=self.num_experts).float()
                e_emp = e_counts / e_counts.sum().clamp_min(1.0)
                self._ema_exp_load.mul_(0.9).add_(0.1 * e_emp)

        self._last_selected_experts = sel_exp.detach()
        sel_logits = cand_logits.gather(-1, local_top)
        sel_w = F.softmax(sel_logits.float(), dim=-1) * tok_ste             # Straight-through frag weight

        routed = _dispatch_sparse_experts(
            x.reshape(-1, d_model),
            sel_exp.reshape(-1, self.top_k),
            sel_w.reshape(-1, self.top_k).to(x.dtype),
            self.w_gate,
            self.w_up,
            self.w_down,
            self.num_experts,
        ).view(bsz, seq_len, d_model)
        shared = self.shared_expert(x)

        mean_f_prob = frag_probs.reshape(-1, self.num_frags).mean(dim=0)
        aux = self.num_frags * torch.sum(mean_f_prob * mean_f_prob)
        return shared + routed, aux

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
        self.is_moe = isinstance(ffn, (SharedPlusRoutedTokenMoE, RachisCausalFragmentMoE))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        if self.is_moe:
            ffn_out, aux = self.ffn(h)
        else:
            ffn_out = self.ffn(h)
            aux = x.new_zeros((), dtype=torch.float32)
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
        dense_d_ff: int = 1536,
        num_experts: int = 16,
        num_frags: int = 4,
        top_k: int = 2,
        chunk_size: int = 32,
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
            if arch_kind == "dense":
                ffn = SwiGLUFFN(d_model, dense_d_ff)
            elif arch_kind == "token_moe":
                ffn = SharedPlusRoutedTokenMoE(d_model, d_ff_exp, num_experts=num_experts, top_k=top_k)
            elif arch_kind == "rachis_fragment":
                ffn = RachisCausalFragmentMoE(
                    d_model, d_ff_exp, num_experts=num_experts, num_frags=num_frags, top_k=top_k, chunk_size=chunk_size
                )
            else:
                raise ValueError(f"Unknown arch_kind={arch_kind}")
            blocks.append(TransformerBlock(ffn, d_model, n_heads, max_seq_len=max_seq_len))
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        # Initialize linear projections cleanly
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        x = self.tok_emb(input_ids)
        aux_sum = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            x, aux = blk(x)
            aux_sum = aux_sum + aux
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, self.vocab_size).float(), labels[:, 1:].reshape(-1))
            aux_coef = 0.01 if self.arch_kind == "rachis_fragment" else 0.001
            loss = ce + aux_coef * (aux_sum / self.n_layers)
            return logits, loss, ce.detach()
        return logits

    @torch.no_grad()
    def update_load_balance_biases(self, gamma: float) -> None:
        for blk in self.blocks:
            if hasattr(blk.ffn, "update_bias"):
                blk.ffn.update_bias(gamma)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 120, eos_token_id: int | None = None) -> torch.Tensor:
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
        if self.arch_kind == "dense":
            return total, total
        # In both MoEs, 16 routed experts exist per layer, and 2 are active per token
        routed_per_layer = sum(
            p.numel()
            for p in (self.blocks[0].ffn.w_gate, self.blocks[0].ffn.w_up, self.blocks[0].ffn.w_down)
        )
        inactive = self.n_layers * routed_per_layer * (1.0 - TOP_K_INNER / self.num_experts)
        return int(total), int(round(total - inactive))
'''

CELL_4_TRAIN = r"""
def sample_balanced_batch(batch_size: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    b_eng = batch_size // 3
    b_py = batch_size // 3
    b_math = batch_size - b_eng - b_py
    chunks = [
        eng_train[rng.integers(0, len(eng_train), size=b_eng)],
        py_train[rng.integers(0, len(py_train), size=b_py)],
        math_train[rng.integers(0, len(math_train), size=b_math)],
    ]
    arr = np.concatenate(chunks, axis=0)
    rng.shuffle(arr, axis=0)
    return torch.tensor(arr, dtype=torch.long, device=device)


@torch.no_grad()
def quick_val_ppl(model: BenchmarkLM, arrays: list[np.ndarray], device: torch.device) -> float:
    model.eval()
    losses = []
    for arr in arrays:
        xb = torch.tensor(arr[:64], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, ce = model(xb, labels=xb)
        losses.append(float(ce.item()))
    model.train()
    return round(float(math.exp(min(20.0, float(np.mean(losses))))), 2)


def train_model_from_scratch(arch_kind: str, label: str) -> tuple[BenchmarkLM, dict]:
    print(f"\n==================== Training {label} ({arch_kind}) from Step 0 ====================")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")

    model = BenchmarkLM(
        arch_kind=arch_kind,
        vocab_size=VOCAB_SIZE,
        n_layers=N_LAYERS,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_ff_exp=D_FF_EXP,
        dense_d_ff=DENSE_D_FF,
        num_experts=NUM_EXPERTS,
        num_frags=NUM_FRAGS,
        top_k=TOP_K_INNER,
        chunk_size=CHUNK_SIZE,
        max_seq_len=SEQ_LEN + 1,
    ).to(device)

    tot_p, act_p = model.count_params()
    print(f"[{label}] Total params={tot_p/1e6:.2f}M | Active params/tok={act_p/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(777)  # Exact same batch order for every model!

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

        xb = sample_balanced_batch(BATCH_SIZE, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, ce = model(xb, labels=xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_load_balance_biases(BIAS_UPDATE_GAMMA)
        ce_acc.append(float(ce.item()))

        if step == 1 or step % EVAL_INTERVAL == 0:
            vppl = quick_val_ppl(model, [eng_val, py_val, math_val], device)
            mean_ce = float(np.mean(ce_acc[-100:]))
            frag_diag = ""
            if arch_kind == "rachis_fragment":
                u_frags = [len(torch.unique(b.ffn._last_selected_frags)) for b in model.blocks]
                u_exps = [len(torch.unique(b.ffn._last_selected_experts)) for b in model.blocks]
                frag_diag = f" | frags_used={np.mean(u_frags):.1f}/{NUM_FRAGS} | exps_used={np.mean(u_exps):.1f}/{NUM_EXPERTS}"
            elif arch_kind == "token_moe":
                u_exps = [len(torch.unique(b.ffn._last_selected_experts)) for b in model.blocks]
                frag_diag = f" | exps_used={np.mean(u_exps):.1f}/{NUM_EXPERTS}"
            elapsed = time.perf_counter() - t0
            print(f"  step {step:4d}/{TRAIN_STEPS} | train_ce={mean_ce:.3f} | val_ppl={vppl:6.2f} | {elapsed:5.1f}s{frag_diag}")
            history.append({"step": step, "train_ce": round(mean_ce, 4), "val_ppl": vppl, "elapsed_s": round(elapsed, 1)})

    train_s = round(time.perf_counter() - t0, 1)
    return model, {"label": label, "arch_kind": arch_kind, "total_params": tot_p, "active_params": act_p, "train_time_s": train_s, "history": history}


models_trained = {}
train_meta = {}
for kind, lbl in [
    ("dense", "Dense-53M"),
    ("token_moe", "Token-MoE-141M"),
    ("rachis_fragment", "RACHIS-Fragment-MoE-141M"),
]:
    m, meta = train_model_from_scratch(kind, lbl)
    models_trained[kind] = m.cpu()
    train_meta[kind] = meta
    torch.cuda.empty_cache()
"""

CELL_5_EVAL = r'''
# =============================================================================
# COMPREHENSIVE HELD-OUT EVALUATION (Perplexity, Multi-Step Code & Math,
# Fragment Specialization Heatmap, and 100B Consumer Hardware I/O Projection)
# =============================================================================

def check_python_syntax_valid(prompt: str, completion: str) -> bool:
    """Parse generated Python completion via ast.parse; reject empty/comment-only stubs."""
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


def extract_final_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    m2 = re.findall(r"(?:answer is|equals|=)\s*([-+]?[\d,]+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if m2:
        return m2[-1].replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else None


@torch.no_grad()
def evaluate_full_model(kind: str, model: BenchmarkLM) -> dict:
    device = torch.device("cuda")
    model = model.to(device).eval()

    # 1. Held-out Perplexity across all 4 splits
    splits = {"english": eng_val, "python": py_val, "math": math_val, "topic_pivot": pivot_val}
    ppls = {}
    for sname, arr in splits.items():
        ces = []
        for start in range(0, len(arr), 32):
            xb = torch.tensor(arr[start : start + 32], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, ce = model(xb, labels=xb)
            ces.append(float(ce.item()))
        ppls[sname] = round(float(math.exp(min(20.0, float(np.mean(ces))))), 2)
    ppls["mean_overall"] = round(float(np.mean([ppls["english"], ppls["python"], ppls["math"], ppls["topic_pivot"]])), 2)

    # 2. Multi-step Python syntax test (30 held-out prompts)
    py_ok = 0
    py_samples = []
    for item in py_val_items[:30]:
        ids = torch.tensor([tokenizer.encode(item["prompt"], add_special_tokens=False)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=110, eos_token_id=EOS_ID)
        comp = tokenizer.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
        valid = check_python_syntax_valid(item["prompt"], comp)
        if valid:
            py_ok += 1
        if len(py_samples) < 2:
            py_samples.append({"prompt": item["prompt"].strip(), "completion": comp.strip()[:260], "ast_valid": valid})
    py_ast_pct = round(100.0 * py_ok / max(1, min(30, len(py_val_items))), 2)

    # 3. Multi-step Math accuracy test (30 held-out GSM8K test prompts)
    math_ok = 0
    math_samples = []
    for item in math_val_items[:30]:
        ids = torch.tensor([tokenizer.encode(item["prompt"], add_special_tokens=False)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=110, eos_token_id=EOS_ID)
        comp = tokenizer.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
        pred = extract_final_number(comp)
        ok = (pred is not None) and (pred == item["gold_num"])
        if ok:
            math_ok += 1
        if len(math_samples) < 2:
            math_samples.append({"prompt": item["prompt"].strip(), "completion": comp.strip()[:260], "pred": pred, "gold": item["gold_num"], "correct": ok})
    math_acc_pct = round(100.0 * math_ok / max(1, min(30, len(math_val_items))), 2)

    # 4. English + Topic-Pivot live sample
    eng_prompt = "Story:\nOnce upon a time, a little robot wanted to learn how to paint."
    eng_ids = torch.tensor([tokenizer.encode(eng_prompt, add_special_tokens=False)], dtype=torch.long, device=device)
    eng_out = model.generate(eng_ids, max_new_tokens=90, eos_token_id=EOS_ID)
    eng_comp = tokenizer.decode(eng_out[0, eng_ids.shape[1]:].tolist(), skip_special_tokens=True).strip()

    # 5. Hardware L1/SSD I/O simulation (25% VRAM budget = 4/16 experts/layer) + Fragment Heatmap
    io_stats = {}
    spec_stats = {}
    if kind in ("token_moe", "rachis_fragment"):
        eval_arr = np.concatenate([eng_val[:32], py_val[:32], math_val[:32]], axis=0)
        xb = torch.tensor(eval_arr, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(xb)

        # LRU cache simulation at 25% L1 expert budget (capacity = 4 experts/layer)
        l1_misses_per_seq = []
        unique_exps_per_chunk = []
        for blk in model.blocks:
            sel = blk.ffn._last_selected_experts.cpu().numpy()  # (B, T, 2)
            bsz, seq_t, _ = sel.shape
            for b in range(bsz):
                lru = []
                misses = 0
                for start in range(0, seq_t, CHUNK_SIZE):
                    ch_exps = np.unique(sel[b, start : start + CHUNK_SIZE])
                    unique_exps_per_chunk.append(int(len(ch_exps)))
                    for e in ch_exps.tolist():
                        if e in lru:
                            lru.remove(e)
                            lru.append(e)
                        else:
                            misses += 1
                            if len(lru) >= 4:
                                lru.pop(0)
                            lru.append(e)
                l1_misses_per_seq.append(misses)

        mean_misses_layer = float(np.mean(l1_misses_per_seq))
        total_misses_8l = round(mean_misses_layer * N_LAYERS, 2)
        total_faults_256 = round(
            total_misses_8l / (4.0 if kind == "rachis_fragment" else 1.0), 2
        )
        # Scale to 32-layer 100GB MoE using EXP-001 G: NVMe measured 42.33ms / 48.07MB (~1.135 GB/s)
        # 1 expert page = 250 MB (or 4x62.5MB); token-MoE faults individual 62.5MB experts, RACHIS swaps 1 contiguous 250MB fragment
        ssd_ms_per_fault = (250.0 / 1135.6) * 1000.0 if kind == "rachis_fragment" else (62.5 / 1135.6) * 1000.0
        # Add random NVMe 4KB/seek penalty factor or contiguous transfer over 32 layers / 256 tokens
        faults_32l = mean_misses_layer * 32.0 / (4.0 if kind == "rachis_fragment" else 1.0)
        io_time_s = (faults_32l * ssd_ms_per_fault) / 1000.0
        proj_nvme_tok_s = round(SEQ_LEN / max(1e-6, io_time_s + 256 * 0.015), 2)

        io_stats = {
            "mean_unique_experts_per_chunk32": round(float(np.mean(unique_exps_per_chunk)), 2),
            "mean_l1_misses_per_256tok_8layers": total_misses_8l,
            "mean_ssd_page_faults_per_256tok_8layers": total_faults_256,
            "projected_100gb_nvme_tok_s": proj_nvme_tok_s,
        }

        if kind == "rachis_fragment":
            dom_map = {}
            for dname, darr in [("english", eng_val[:48]), ("python", py_val[:48]), ("math", math_val[:48])]:
                dxb = torch.tensor(darr, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(dxb)
                frag_hist = np.zeros(NUM_FRAGS, dtype=np.float64)
                for blk in model.blocks:
                    fids = blk.ffn._last_selected_frags.cpu().numpy().reshape(-1)
                    frag_hist += np.bincount(fids, minlength=NUM_FRAGS)
                frag_pct = (100.0 * frag_hist / max(1.0, frag_hist.sum())).round(1).tolist()
                dom_map[dname] = frag_pct
            # Compute specialization entropy / max-domain dominance
            mat = np.array([dom_map["english"], dom_map["python"], dom_map["math"]]) / 100.0
            mean_dom_purity = round(float(np.mean(np.max(mat, axis=1)) * 100.0), 1)
            spec_stats = {
                "domain_to_fragment_pct": dom_map,
                "mean_top_fragment_purity_pct": mean_dom_purity,
            }

    model.cpu()
    torch.cuda.empty_cache()

    res = {
        "train": train_meta[kind],
        "perplexity": ppls,
        "python_ast_valid_pct": py_ast_pct,
        "math_gsm8k_acc_pct": math_acc_pct,
        "io_simulation_25pct_vram": io_stats,
        "fragment_specialization": spec_stats,
        "samples": {
            "english": eng_comp[:240],
            "python": py_samples,
            "math": math_samples,
        },
    }
    print(f"[{train_meta[kind]['label']:24s}] PPL(eng/py/math/piv)={ppls['english']}/{ppls['python']}/{ppls['math']}/{ppls['topic_pivot']} (mean={ppls['mean_overall']}) | PyAST={py_ast_pct}% | Math={math_acc_pct}% | IO={io_stats}")
    if spec_stats:
        print(f"  Fragment Specialization (% to Frags 0..3): {spec_stats}")
    return res


eval_results = {}
for kind in ["dense", "token_moe", "rachis_fragment"]:
    eval_results[kind] = evaluate_full_model(kind, models_trained[kind])
'''

CELL_6_REPORT = r"""
print("\n================ EXP-019 FROM-SCRATCH PRETRAINING SUMMARY ================")
for kind in ["dense", "token_moe", "rachis_fragment"]:
    r = eval_results[kind]
    p = r["perplexity"]
    io = r["io_simulation_25pct_vram"]
    io_str = (
        f"uniqExp/chunk={io['mean_unique_experts_per_chunk32']:.2f}/16 | "
        f"misses={io['mean_l1_misses_per_256tok_8layers']:.1f} | "
        f"faults={io['mean_ssd_page_faults_per_256tok_8layers']:.1f} | "
        f"100GB_NVMe={io['projected_100gb_nvme_tok_s']} tok/s"
        if io else "N/A (dense)"
    )
    print(
        f"{r['train']['label']:24s} | MeanPPL={p['mean_overall']:6.2f} (E={p['english']}, P={p['python']}, M={p['math']}, Piv={p['topic_pivot']}) | "
        f"PyAST={r['python_ast_valid_pct']:5.1f}% | Math={r['math_gsm8k_acc_pct']:5.1f}% | {io_str}"
    )

report = {
    "experiment": "EXP-019",
    "title": "From-Scratch Causal Fragment-Native MoE vs Token-MoE vs Dense on Real English + Python + Math",
    "gpu_name": gpu_name,
    "vram_gb": round(vram_gb, 2),
    "config": {
        "n_layers": N_LAYERS,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "d_ff_exp": D_FF_EXP,
        "dense_d_ff": DENSE_D_FF,
        "num_experts": NUM_EXPERTS,
        "num_frags": NUM_FRAGS,
        "top_k_inner": TOP_K_INNER,
        "seq_len": SEQ_LEN,
        "chunk_size": CHUNK_SIZE,
        "train_steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "tokens_per_model": TRAIN_STEPS * BATCH_SIZE * SEQ_LEN,
        "bias_update_gamma": BIAS_UPDATE_GAMMA,
    },
    "results": eval_results,
}

out_path = "/content/exp_019_colab_from_scratch_fragment_moe.json"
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

    # 1. AST syntax check on every code cell (stripping `!pip` line)
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        ast.parse(src)
        print(f"[ok] Cell {idx} AST syntax valid")

    # 2. Local PyTorch verification of all 3 models: Strict Causality, Gradients, Bias Update, .generate(), Scorers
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
    c5_defs = c5_src[c5_src.index("def check_python_syntax_valid"): c5_src.index("\n@torch.no_grad()")]
    exec(c5_defs, ns)

    BenchmarkLM = ns["BenchmarkLM"]

    for kind in ("dense", "token_moe", "rachis_fragment"):
        torch.manual_seed(0)
        m = BenchmarkLM(
            arch_kind=kind,
            vocab_size=256,
            n_layers=2,
            d_model=64,
            n_heads=4,
            d_ff_exp=64,
            dense_d_ff=192,
            num_experts=16,
            num_frags=4,
            top_k=2,
            chunk_size=8,
            max_seq_len=64,
        )
        m.eval()

        # 2A. STRICT CAUSALITY CHECK (Zero Future-Token Leakage!)
        x1 = torch.randint(0, 256, (2, 32))
        x2 = x1.clone()
        x2[:, 16:] = (x2[:, 16:] + 7) % 256  # Change tokens 16..31 completely
        with torch.no_grad():
            l1 = m(x1)
            l2 = m(x2)
        assert torch.allclose(l1[:, :16, :], l2[:, :16, :], atol=1e-5), f"{kind} leaked future tokens 16..31!"

        # Check intra-chunk causality inside Chunk 0 (changing token 7 must NOT alter logits 0..6)
        x3 = x1.clone()
        x3[:, 7] = (x3[:, 7] + 13) % 256
        with torch.no_grad():
            l3 = m(x3)
        assert torch.allclose(l1[:, :7, :], l3[:, :7, :], atol=1e-5), f"{kind} leaked intra-chunk token 7 into 0..6!"

        # 2B. GRADIENT FLOW CHECK
        m.train()
        logits, loss, ce = m(x1, labels=x1)
        loss.backward()
        assert m.tok_emb.weight.grad is not None, f"{kind} missing tok_emb grad"
        if kind == "rachis_fragment":
            ffn = m.blocks[0].ffn
            assert ffn.frag_router.weight.grad is not None, "Missing frag_router grad!"
            assert ffn.inner_router.weight.grad is not None, "Missing inner_router grad!"
            assert ffn.w_gate.grad is not None, "Missing expert w_gate grad!"
            assert ffn.shared_expert.w_gate.weight.grad is not None, "Missing shared_expert grad!"

            # Check bias update shifts overloaded fragment down / underloaded up
            b_before = ffn.frag_bias.clone()
            ffn._ema_frag_load.copy_(torch.tensor([0.70, 0.10, 0.10, 0.10]))
            m.update_load_balance_biases(0.01)
            assert ffn.frag_bias[0] < b_before[0] and ffn.frag_bias[1] > b_before[1], "Bias balance update failed!"
            # Verify strictly <= 4 experts touched per 8-token chunk in RACHIS
            for start in range(0, 32, 8):
                exps_in_chunk = torch.unique(ffn._last_selected_experts[:, start : start + 8, :]).numel()
                assert exps_in_chunk <= 4 * 2, "Chunk touched impossible number of experts"
            # Verify batch-row 0 chunk 1 touched <= 4 unique experts
            b0_c1 = torch.unique(ffn._last_selected_experts[0, 8:16, :]).numel()
            assert b0_c1 <= 4, f"RACHIS chunk leaked outside 4-expert fragment! Got {b0_c1}"

        # 2C. AUTOREGRESSIVE .generate() CROSS-CHUNK BOUNDARY TEST + SEQ_LEN+1 RoPE TEST
        m.eval()
        xb_over = torch.randint(0, 256, (1, 65))
        with torch.no_grad():
            assert m(xb_over).shape == (1, 65, 256)
        prompt_ids = torch.randint(0, 256, (1, 10))
        gen = m.generate(prompt_ids, max_new_tokens=18)
        assert gen.shape == (1, 28), f"{kind} bad generate shape: {gen.shape}"
        print(f"[ok] {kind:16s} passed strict causality, STE/grad flow, bias update, and .generate()")

    # 2D. Scorer unit tests
    assert ns["check_python_syntax_valid"]("# Task: add\n", "def add(a, b):\n    return a + b\n")
    assert not ns["check_python_syntax_valid"]("# Task: add\n", "def add(a, b:\n    return ???")
    assert ns["extract_final_number"]("So 120 / 1.5 = 80. #### 80") == "80"
    assert ns["extract_final_number"]("The final answer is 42.5") == "42.5"
    print("[ok] Python AST syntax & Math extractor unit tests passed")
    print(f"\nALL CHECKS PASSED -> Ready for Colab A100: {NB_PATH}")


if __name__ == "__main__":
    main()
