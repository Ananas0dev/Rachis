"""Generates and validates notebooks/rachis_exp021_colab_qwen3_30b_all_expert.ipynb
and runs local PyTorch strict causality, fused-expert LoRA hook, and scorer unit tests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "rachis_exp021_colab_qwen3_30b_all_expert.ipynb"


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
# RACHIS `EXP-021`: All-Expert Reorganization of `Qwen3-30B-A3B-Instruct-2507` (`30.5B` MoE, `128` Experts)

**Why `Qwen3-30B-A3B-Instruct-2507`?**
- **Real frontier-class 30.5B MoE (`3.3B` active, `48` layers, `128` experts/layer, `top_k=8`):** `4.4×` larger than `OLMoE-1B-7B` and `2.1×` larger than `EXP-018`'s `14.3B` model, yet fits inside **1× Colab A100-40GB** via 4-bit QLoRA (`~18 GB` weights).
- **Fixes the `EXP-018` bottleneck:** In `EXP-018`, all `60` experts were **100% frozen** (only `2%` Spine LoRA trained), causing `HumanEval` to drop `44% -> 4%`. **`EXP-021` attaches trainable `r=8` LoRA adapters to ALL 128 experts per layer (`6,144` experts) + Attention + Strictly Causal Chunk-32 Fragment Routers**, so experts themselves can reorganize across `P=8` fragments (`16` experts/fragment).
- **Clean Causal Routing + Elastic `K in {2, 4}`:** Trains on `50/50` `K=2/8` (`25%` experts) and `K=4/8` (`50%` experts) over the balanced 4-pillar chat/code/math/science mix (with GSM8K `<<...>>` markup stripped!) and compares **Stock `8/8` (`100%`)** vs **`Zero-Shot 2/8`** vs **`RACHIS All-Expert 2/8` (`25%`)** vs **`RACHIS All-Expert 4/8` (`50%`)**.

### Privacy Guarantees
- **No Google Drive access:** Never calls `drive.mount()`. Runs strictly in temporary `/content`.
- **No tokens needed:** Uses public ungated `unsloth/Qwen3-30B-A3B-Instruct-2507-bnb-4bit` (fallback `Qwen/Qwen3-30B-A3B-Instruct-2507`) and public HF datasets.
- **Keep private:** Leave Colab **Share -> Restricted**.
"""

CELL_1_SETUP = r"""
!pip -q install -U "transformers>=4.51.3,<5.0.0" datasets accelerate bitsandbytes peft scikit-learn sympy

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "Enable A100 GPU: Runtime -> Change runtime type -> A100"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

# --- Model & Experiment Knobs ---
PRIMARY_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"   # 30.5B total / 3.3B active (~18 GB in 4-bit NF4)
FALLBACK_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"       # 14.3B BF16 (~28.6 GB, proven in EXP-018)

SEQ_LEN = 256
CHUNK_SIZE = 32
HYSTERESIS_TAU = 0.08

HEAL_STEPS = 200            # 200 x grad_accum(4) = 800 balanced 256-tok sequences (~35-45 min); set 600 for 2-3h deeper run
GRAD_ACCUM = 4
LR = 2e-4
KL_TEMP = 2.0
LORA_R = 8
LORA_ALPHA = 16

N_ARC = 60
N_MMLU_PRO = 50
N_HUMANEVAL = 20
N_MATH500 = 20

print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Primary={PRIMARY_MODEL} (fallback={FALLBACK_MODEL})")
print(f"Steps={HEAL_STEPS} x {GRAD_ACCUM} accum | LoRA r={LORA_R}")
"""

CELL_2_MODEL_AND_GATE = r'''
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
t0 = time.perf_counter()

try:
    tokenizer = AutoTokenizer.from_pretrained(PRIMARY_MODEL)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["mlp.gate", "gate", "shared_expert_gate", "lm_head"],
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        PRIMARY_MODEL,
        device_map={"": 0},
        quantization_config=bnb_cfg,
        torch_dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    MODEL_ID = PRIMARY_MODEL
except Exception as exc:
    print(f"[fallback] {PRIMARY_MODEL} 4-bit failed ({exc}); loading verified {FALLBACK_MODEL} in BF16...")
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        FALLBACK_MODEL,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    MODEL_ID = FALLBACK_MODEL

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")


def cluster_experts_into_pages(w_np: np.ndarray, p_count: int, seed: int = 42, iters: int = 20) -> np.ndarray:
    """Balanced cosine k-means partitioning 128 experts into P equal-size fragments."""
    n_exp = w_np.shape[0]
    cap = n_exp // p_count
    w_unit = w_np / (np.linalg.norm(w_np, axis=1, keepdims=True) + 1e-8)
    rng = np.random.default_rng(seed)
    cent_idx = [int(rng.integers(0, n_exp))]
    sims = w_unit @ w_unit[cent_idx[0]]
    for _ in range(1, p_count):
        nxt = int(np.argmin(sims))
        cent_idx.append(nxt)
        sims = np.maximum(sims, w_unit @ w_unit[nxt])
    centroids = w_unit[cent_idx].copy()
    for _ in range(iters):
        labels = np.argmax(w_unit @ centroids.T, axis=1)
        for p in range(p_count):
            mask = labels == p
            if np.any(mask):
                c = w_unit[mask].mean(axis=0)
                centroids[p] = c / (np.linalg.norm(c) + 1e-8)
    sim_mat = w_unit @ centroids.T
    order = np.argsort(-np.max(sim_mat, axis=1))
    counts = np.zeros(p_count, dtype=np.int64)
    page_of = np.full(n_exp, -1, dtype=np.int64)
    for e in order:
        for p in np.argsort(-sim_mat[e]):
            if counts[p] < cap:
                page_of[e] = int(p)
                counts[p] += 1
                break
    return page_of


class CausalChunkFragmentGate(nn.Module):
    """Strictly causal Chunk-32 fragment gate (ZERO future-token leakage):
      - Chunk 0 routes strictly from token 0 (`x[0:1]`)
      - Chunk m>=1 routes strictly from Chunk m-1 (`x[(m-1)*C : m*C]`)
      - Supports 1-tensor (`nn.Linear`), 2-tuple (`w, idx`), and 3-tuple (`logits, w, idx`) router APIs.
    """

    def __init__(
        self,
        orig_gate: nn.Module,
        page_of: np.ndarray,
        num_pages: int = 8,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        chunk_size: int = 32,
        hysteresis_tau: float = 0.08,
    ) -> None:
        super().__init__()
        self.top_k = int(getattr(orig_gate, "top_k", top_k))
        self.norm_topk_prob = bool(getattr(orig_gate, "norm_topk_prob", norm_topk_prob))
        self.weight = nn.Parameter(orig_gate.weight.detach().float().clone())
        orig_b = getattr(orig_gate, "bias", None)
        self.bias = nn.Parameter(orig_b.detach().float().clone()) if orig_b is not None else None
        self.num_experts = self.weight.shape[0]
        self.d_model = self.weight.shape[1]
        self.num_pages = num_pages
        self.chunk_size = chunk_size
        self.hysteresis_tau = hysteresis_tau

        # Probe exact return signature of original gate
        if isinstance(orig_gate, nn.Linear):
            self.return_len = 1
        else:
            with torch.no_grad():
                probe = torch.zeros(1, self.d_model, device=self.weight.device, dtype=self.weight.dtype)
                out_probe = orig_gate(probe)
            self.return_len = len(out_probe) if isinstance(out_probe, tuple) else 1

        self.mode = "full"
        self.active_pages = num_pages
        self._last_logits = None
        self._last_selected_experts = None
        self._last_selected_weights = None
        self._cached_page_mask = None
        self._cached_exp_mask = None
        self._decode_step = 0
        self._decode_switches = 0
        self._decode_x_win: torch.Tensor | None = None
        self._decode_raw_win: torch.Tensor | None = None

        p_mat = F.one_hot(torch.tensor(page_of, dtype=torch.long), num_classes=num_pages).float()
        self.register_buffer("page_mat", p_mat.to(self.weight.device))
        self.page_router = nn.Linear(self.d_model, num_pages, bias=True).to(
            device=self.weight.device, dtype=torch.float32
        )
        nn.init.zeros_(self.page_router.weight)
        nn.init.zeros_(self.page_router.bias)

    def reset_telemetry(self) -> None:
        self._cached_page_mask = None
        self._cached_exp_mask = None
        self._decode_step = 0
        self._decode_switches = 0
        self._decode_x_win = None
        self._decode_raw_win = None

    def _pack_return(self, logits: torch.Tensor, x_dtype: torch.dtype):
        self._last_logits = logits
        routing_weights = F.softmax(logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        routing_weights = routing_weights.to(x_dtype)
        self._last_selected_experts = selected_experts
        self._last_selected_weights = routing_weights
        if self.return_len == 1:
            return logits.to(x_dtype)
        if self.return_len == 2:
            return routing_weights, selected_experts
        return logits.to(x_dtype), routing_weights, selected_experts

    def _select_page_mask(
        self,
        ctx_x: torch.Tensor,
        ctx_raw: torch.Tensor,
        prev_page_mask: torch.Tensor | None = None,
    ):
        ctx_repr = ctx_x.mean(dim=0, keepdim=True).float()
        base_probs = F.softmax(ctx_raw.float(), dim=-1)
        base_page = torch.matmul(base_probs, self.page_mat).mean(dim=0, keepdim=True)
        page_logits = torch.log(base_page.clamp_min(1e-6)) + self.page_router(ctx_repr)
        page_probs = F.softmax(page_logits, dim=-1)

        score_probs = page_probs
        if (not self.training) and prev_page_mask is not None and self.hysteresis_tau > 0.0:
            score_probs = page_probs + self.hysteresis_tau * prev_page_mask

        k_sel = int(min(self.active_pages, self.num_pages))
        _, top_p = torch.topk(score_probs, k=k_sel, dim=-1)
        hard_page = torch.zeros_like(page_probs).scatter_(-1, top_p, 1.0)
        ste_page = hard_page - page_probs.detach() + page_probs
        hard_exp = torch.matmul(hard_page, self.page_mat.t())
        ste_exp = torch.matmul(ste_page, self.page_mat.t())
        return hard_page, hard_exp, ste_exp

    def forward(self, x: torch.Tensor):
        x_2d = x.reshape(-1, self.d_model)
        raw_logits = F.linear(x_2d.to(self.weight.dtype), self.weight, self.bias)
        if self.mode == "full" or self.active_pages >= self.num_pages:
            return self._pack_return(raw_logits, x.dtype)

        n_tok = x_2d.shape[0]
        # KV-cached single-token autoregressive decode (rolling 32-token window + hysteresis)
        if (not self.training) and n_tok == 1:
            if self._decode_x_win is None:
                self._decode_x_win = x_2d.detach()
                self._decode_raw_win = raw_logits.detach()
            else:
                self._decode_x_win = torch.cat([self._decode_x_win, x_2d.detach()], dim=0)[-self.chunk_size:]
                self._decode_raw_win = torch.cat([self._decode_raw_win, raw_logits.detach()], dim=0)[-self.chunk_size:]

            if self._cached_exp_mask is None or (
                self._decode_step > 0 and self._decode_step % self.chunk_size == 0
            ):
                new_page, new_exp, _ = self._select_page_mask(
                    self._decode_x_win, self._decode_raw_win, prev_page_mask=self._cached_page_mask
                )
                if self._cached_page_mask is not None and not torch.equal(new_page, self._cached_page_mask):
                    self._decode_switches += 1
                self._cached_page_mask = new_page.detach()
                self._cached_exp_mask = new_exp.detach()

            self._decode_step += 1
            masked = raw_logits.float() - (1.0 - self._cached_exp_mask) * 1e4
            return self._pack_return(masked.to(raw_logits.dtype), x.dtype)

        # Prefill / training: STRICTLY CAUSAL shifted Chunk-32 contexts!
        out_chunks = []
        last_page = None
        last_exp = None
        c = self.chunk_size
        for m, start in enumerate(range(0, n_tok, c)):
            end = min(start + c, n_tok)
            if m == 0:
                ctx_x, ctx_raw = x_2d[0:1], raw_logits[0:1]
            else:
                p_start = (m - 1) * c
                ctx_x, ctx_raw = x_2d[p_start:start], raw_logits[p_start:start]

            hard_page, hard_exp, ste_exp = self._select_page_mask(
                ctx_x, ctx_raw, prev_page_mask=last_page if not self.training else None
            )
            cr = raw_logits[start:end]
            masked_c = cr.float() + (ste_exp - hard_exp) - (1.0 - hard_exp) * 1e4
            out_chunks.append(masked_c)
            last_page = hard_page.detach()
            last_exp = hard_exp.detach()

        if not self.training:
            self._cached_page_mask = last_page
            self._cached_exp_mask = last_exp
            self._decode_step = 0
            tail_start = max(0, n_tok - c)
            self._decode_x_win = x_2d[tail_start:n_tok].detach()
            self._decode_raw_win = raw_logits[tail_start:n_tok].detach()

        masked_all = torch.cat(out_chunks, dim=0).to(raw_logits.dtype)
        return self._pack_return(masked_all, x.dtype)


class FusedExpertResidualLoRA(nn.Module):
    """Per-expert rank-r LoRA wrapper for transformers 5.x fused 3D MoE expert modules."""

    def __init__(self, orig_experts: nn.Module, gate_ref: CausalChunkFragmentGate, d_model: int, r: int = 8) -> None:
        super().__init__()
        self.orig_experts = orig_experts
        self.gate_ref = gate_ref
        self.d_model = d_model
        dev = gate_ref.weight.device
        dt = gate_ref.weight.dtype
        n_exp = gate_ref.num_experts
        self.lora_A = nn.Parameter(torch.randn(n_exp, d_model, r, device=dev, dtype=dt) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(n_exp, r, d_model, device=dev, dtype=dt))
        self.scaling = 2.0

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        base_out = self.orig_experts(hidden_states, *args, **kwargs)
        if self.scaling == 0.0:
            return base_out
        sel_exp = self.gate_ref._last_selected_experts
        sel_w = self.gate_ref._last_selected_weights
        if sel_exp is None or sel_w is None:
            return base_out

        # Compute per-expert LoRA residual cleanly via sparse sorted dispatch
        x_flat = hidden_states.reshape(-1, self.d_model)
        n_tok = x_flat.shape[0]
        exp_flat = sel_exp.reshape(-1)
        k_sel = sel_exp.shape[-1]
        tok_flat = torch.arange(n_tok, device=x_flat.device).repeat_interleave(k_sel)
        w_flat = sel_w.reshape(-1, 1).to(x_flat.dtype)

        order = torch.argsort(exp_flat)
        exp_s = exp_flat[order]
        tok_s = tok_flat[order]
        w_s = w_flat[order]
        counts = torch.bincount(exp_s, minlength=self.lora_A.shape[0]).tolist()

        delta = torch.zeros_like(base_out.reshape(-1, self.d_model))
        pos = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = pos + cnt
            idx_e = tok_s[pos:end]
            xe = x_flat[idx_e].to(self.lora_A.dtype)
            de = torch.matmul(torch.matmul(xe, self.lora_A[e]), self.lora_B[e]) * (self.scaling * w_s[pos:end].to(self.lora_A.dtype))
            delta.index_add_(0, idx_e, de.to(delta.dtype))
            pos = end
        return base_out + delta.view_as(base_out)


# Inspect expert module layout and attach All-Expert QLoRA + Attention QLoRA
has_linear_experts = any(
    "experts." in n and n.endswith("gate_proj") and isinstance(m, (nn.Linear,))
    for n, m in base_model.named_modules()
) or any(
    "experts." in n and n.endswith("gate_proj") and "Linear4bit" in type(m).__name__
    for n, m in base_model.named_modules()
)
print(f"Expert module layout: {'linear_per_expert' if has_linear_experts else 'fused_3d_experts'}")

target_mods = (
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if has_linear_experts
    else ["q_proj", "k_proj", "v_proj", "o_proj"]
)
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0.0,
    target_modules=target_mods,
)
model = get_peft_model(base_model, lora_cfg)

decoder_layers = model.get_base_model().model.layers
wrapped_gates: list[CausalChunkFragmentGate] = []
page_maps = []
num_experts = int(getattr(model.config, "num_experts", getattr(model.config, "num_local_experts", 128)))
top_k = int(getattr(model.config, "num_experts_per_tok", 8))
norm_topk_prob = bool(getattr(model.config, "norm_topk_prob", True))
d_model_cfg = int(getattr(model.config, "hidden_size", 2048))
NUM_PAGES = 8 if num_experts % 8 == 0 else (6 if num_experts % 6 == 0 else 4)
K_TARGET = max(1, NUM_PAGES // 4) if NUM_PAGES == 8 else 2   # 2/8 (25%) or 2/6 (33%)
K_WIDE = NUM_PAGES // 2                                      # 4/8 (50%) or 3/6 (50%)

for l_idx, layer in enumerate(decoder_layers):
    mlp = getattr(layer, "mlp", None)
    gate = getattr(mlp, "gate", None) if mlp is not None else None
    if gate is not None:
        # Dequantize if bitsandbytes still packed gate into 1D 4-bit
        if hasattr(gate, "weight") and hasattr(gate.weight, "quant_state"):
            import bitsandbytes as bnb
            w_deq = bnb.functional.dequantize_4bit(gate.weight.data, gate.weight.quant_state).float()
            new_lin = nn.Linear(w_deq.shape[1], w_deq.shape[0], bias=False, device=w_deq.device, dtype=torch.float32)
            with torch.no_grad():
                new_lin.weight.copy_(w_deq)
            gate = new_lin
        if hasattr(gate, "weight") and gate.weight.dim() == 2 and gate.weight.shape[0] == num_experts:
            pm = cluster_experts_into_pages(gate.weight.detach().float().cpu().numpy(), NUM_PAGES, seed=42 + l_idx)
            wg = CausalChunkFragmentGate(
                gate, pm, num_pages=NUM_PAGES, top_k=top_k, norm_topk_prob=norm_topk_prob, chunk_size=CHUNK_SIZE, hysteresis_tau=HYSTERESIS_TAU
            )
            mlp.gate = wg
            wrapped_gates.append(wg)
            page_maps.append(pm)
            if not has_linear_experts and hasattr(mlp, "experts"):
                mlp.experts = FusedExpertResidualLoRA(mlp.experts, wg, d_model=d_model_cfg, r=LORA_R)

assert len(wrapped_gates) > 0, "No MoE gates matched!"
for wg in wrapped_gates:
    for p in wg.parameters():
        p.requires_grad = True
for name, p in model.named_parameters():
    if "lora_" in name and p.is_floating_point():
        p.requires_grad = True

trainable_params = [p for p in model.parameters() if p.requires_grad]
expert_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "expert" in n)
num_layers = len(wrapped_gates)
n_train_params = sum(p.numel() for p in trainable_params)
page_matrices = [
    F.one_hot(torch.tensor(pm, dtype=torch.long), num_classes=NUM_PAGES).to(
        device=wrapped_gates[i].weight.device, dtype=torch.float32
    )
    for i, pm in enumerate(page_maps)
]
assert expert_trainable > 0, "All-Expert LoRA failed to attach!"
print(
    f"Wrapped {num_layers} MoE layers ({num_experts} experts -> {NUM_PAGES} fragments) | "
    f"Total trainable={n_train_params:,} | Expert trainable={expert_trainable:,} | gate_ret={wrapped_gates[0].return_len}"
)
'''

CELL_3_DATA = r"""
from datasets import load_dataset

# =============================================================================
# BALANCED 4-PILLAR CHAT-TEMPLATE MIX (Clean GSM8K — <<...>> stripped!)
# =============================================================================
_CALC_RE = re.compile(r"<<[^<>]*>>")
train_formatted: list[str] = []

print("Loading balanced 4-pillar healing mix...")
for row in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:450]"):
    msgs = row.get("messages", [])
    if len(msgs) >= 2:
        train_formatted.append(tokenizer.apply_chat_template(msgs[:4], tokenize=False, add_generation_prompt=False))

for row in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:350]"):
    inst = str(row.get("instruction", "")).strip()
    inp_txt = str(row.get("input", "")).strip()
    out_txt = str(row.get("output", "")).strip()
    user_msg = f"{inst}\n{inp_txt}".strip() if inp_txt else inst
    if user_msg and out_txt:
        msgs = [{"role": "user", "content": user_msg}, {"role": "assistant", "content": out_txt}]
        train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

for row in load_dataset("openai/gsm8k", "main", split="train[:350]"):
    clean_ans = _CALC_RE.sub("", str(row["answer"])).strip()
    msgs = [
        {"role": "user", "content": f"Solve step by step and give the final answer: {row['question']}"},
        {"role": "assistant", "content": clean_ans},
    ]
    train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

for row in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train[:200]"):
    opts = "\n".join(f"{l}. {t}" for l, t in zip(row["choices"]["label"], row["choices"]["text"]))
    msgs = [
        {"role": "user", "content": f"Question: {row['question']}\n{opts}\nAnswer with the correct option letter."},
        {"role": "assistant", "content": str(row["answerKey"])},
    ]
    train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

for row in load_dataset("fancyzhx/ag_news", split="train[:250]"):
    msgs = [
        {"role": "user", "content": "Summarize and discuss this news excerpt cleanly."},
        {"role": "assistant", "content": str(row["text"])},
    ]
    train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

rng_data = np.random.default_rng(42)
rng_data.shuffle(train_formatted)

train_seqs, train_lens = [], []
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
for txt in train_formatted:
    ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
    if len(ids) >= SEQ_LEN:
        train_seqs.append(ids[:SEQ_LEN])
        train_lens.append(SEQ_LEN)
    elif len(ids) >= 64:
        real_len = len(ids)
        train_seqs.append(ids + [pad_id] * (SEQ_LEN - real_len))
        train_lens.append(real_len)
    if len(train_seqs) >= 1200:
        break

train_x = torch.tensor(train_seqs, dtype=torch.long)
train_lens_t = torch.tensor(train_lens, dtype=torch.long)

# Held-out world benchmarks
arc_val = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{N_ARC}]"))

mmlu_pro_raw = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
by_cat: dict[str, list[dict]] = {}
for row in mmlu_pro_raw:
    by_cat.setdefault(str(row.get("category", "other")), []).append(row)
mmlu_pro_items = []
for cat in sorted(by_cat.keys()):
    for row in by_cat[cat][: max(1, math.ceil(N_MMLU_PRO / max(1, len(by_cat))))]:
        if len(mmlu_pro_items) < N_MMLU_PRO:
            mmlu_pro_items.append(row)

humaneval_items = list(load_dataset("openai/openai_humaneval", split=f"test[:{N_HUMANEVAL}]"))

math500_raw = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
math_by_lvl: dict[int, list[dict]] = {}
for r in math500_raw:
    math_by_lvl.setdefault(int(r.get("level", 3)), []).append(r)
math500_items = []
for lvl in sorted(math_by_lvl.keys()):
    math500_items.extend(math_by_lvl[lvl][: max(1, N_MATH500 // 5)])
math500_items = math500_items[:N_MATH500]

print(f"Train={train_x.shape} | Benchmarks: ARC={len(arc_val)}, MMLU-Pro={len(mmlu_pro_items)}, HumanEval={len(humaneval_items)}, MATH-500={len(math500_items)}")
"""

CELL_4_SCORERS = r'''
def set_gate_mode(mode: str, k_pages: int) -> None:
    for wg in wrapped_gates:
        wg.mode = mode
        wg.active_pages = int(k_pages)


def reset_all_telemetry() -> None:
    for wg in wrapped_gates:
        wg.reset_telemetry()


def _extract_python_code(reply: str, prompt_stub: str, entry_point: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else reply
    if f"def {entry_point}" in code:
        return code
    return prompt_stub + "\n" + code


def verify_humaneval_solution(prompt_stub: str, reply: str, test_code: str, entry_point: str) -> bool:
    candidate = _extract_python_code(reply, prompt_stub, entry_point)
    script = f"{candidate}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        res = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=4, check=False)
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n.]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("$")
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1] if nums else text.strip()


def _normalize_math(expr: str) -> str:
    s = str(expr).strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.rstrip(".")


def verify_math_answer(reply: str, gold: str) -> bool:
    p_norm, g_norm = _normalize_math(_extract_boxed(reply)), _normalize_math(gold)
    if not p_norm:
        return False
    if p_norm == g_norm:
        return True

    def _to_sym(s: str):
        s2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s).replace("^", "**")
        return sp.simplify(sp.sympify(s2))

    try:
        return sp.simplify(_to_sym(p_norm) - _to_sym(g_norm)) == 0
    except Exception:
        return False


@torch.no_grad()
def _score_mc_choice(prompt: str, choice_letters: list[str], disable_lora: bool) -> int:
    first_dev = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1536).input_ids.to(first_dev)
    if disable_lora:
        with model.disable_adapter():
            logits = model(input_ids=ids, output_router_logits=False).logits[0, -1, :].float()
    else:
        logits = model(input_ids=ids, output_router_logits=False).logits[0, -1, :].float()
    scores = [float(logits[tokenizer.encode(" " + l, add_special_tokens=False)[-1]].item()) for l in choice_letters]
    return int(np.argmax(scores))


@torch.no_grad()
def _generate_chat(user_prompt: str, disable_lora: bool, max_new_tokens: int = 160) -> tuple[str, float, float]:
    first_dev = next(model.parameters()).device
    reset_all_telemetry()
    msgs = [{"role": "system", "content": "You are a helpful, accurate, concise assistant."}, {"role": "user", "content": user_prompt}]
    text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(text_in, return_tensors="pt", truncation=True, max_length=1536).to(first_dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if disable_lora:
        with model.disable_adapter():
            gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    else:
        gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new_ids = gen[0, inp.input_ids.shape[1]:]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    tok_s = round(len(new_ids) / max(1e-6, dt), 2)
    mean_sw = round(float(np.mean([wg._decode_switches for wg in wrapped_gates])), 2)
    return reply, tok_s, mean_sw


LIVE_PROMPTS = [
    ("anime_fact", "Who is Gojo Satoru? Answer in 2 concise sentences."),
    ("python_code", "Write a short Python function that implements a basic calculator (+, -, *, /) with division-by-zero handling."),
    ("arch_linux", "How do I update Arch Linux and install a package cleanly using pacman without partial-upgrade conflicts?"),
    ("ssd_systems", "Explain in 3 bullet points why loading AI experts in 32-word chapters is faster on an SSD than loading random experts per word."),
    ("math_word", "If a train travels 120 km in 1.5 hours, what is its average speed in km/h? Show the quick calculation."),
]


@torch.no_grad()
def evaluate_30b_suite(mode: str, k_pages: int, disable_lora: bool, tag: str, run_generative: bool = True) -> dict:
    print(f"\n==================== {tag} (K={k_pages}/{NUM_PAGES}, {100*k_pages/NUM_PAGES:.0f}% experts) ====================")
    set_gate_mode(mode, k_pages=k_pages)
    model.eval()
    model.config.use_cache = False

    # ARC-Challenge
    arc_ok = 0
    for row in arc_val:
        labels, texts = list(row["choices"]["label"]), list(row["choices"]["text"])
        prompt = "Question: " + row["question"] + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(labels, texts)) + "\nAnswer:"
        if labels[_score_mc_choice(prompt, labels, disable_lora)] == row["answerKey"]:
            arc_ok += 1
    arc_acc = round(100.0 * arc_ok / max(1, len(arc_val)), 2)

    # MMLU-Pro
    l10 = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    mp_ok = 0
    for row in mmlu_pro_items:
        opts = row["options"]
        lu = l10[: len(opts)]
        prompt = f"Question ({row.get('category', 'general')}): {row['question']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(lu, opts)) + "\nAnswer:"
        if _score_mc_choice(prompt, lu, disable_lora) == int(row["answer_index"]):
            mp_ok += 1
    mp_acc = round(100.0 * mp_ok / max(1, len(mmlu_pro_items)), 2)
    print(f"  [MC] ARC-Challenge={arc_acc}% | MMLU-Pro={mp_acc}%")

    out = {"tag": tag, "k_pages": int(k_pages), "pct_experts": round(100.0 * k_pages / NUM_PAGES, 1), "arc_acc_pct": arc_acc, "mmlu_pro_acc_pct": mp_acc, "generative": {}, "live_chat": []}
    if not run_generative:
        return out

    model.config.use_cache = True
    # HumanEval
    he_ok = 0
    for row in humaneval_items:
        reply, _, _ = _generate_chat(f"Complete the following Python function. Return only valid Python code.\n\n```python\n{row['prompt']}\n```", disable_lora, max_new_tokens=160)
        if verify_humaneval_solution(row["prompt"], reply, row["test"], row["entry_point"]):
            he_ok += 1
    he_acc = round(100.0 * he_ok / max(1, len(humaneval_items)), 2)

    # MATH-500
    m_ok = 0
    for row in math500_items:
        reply, _, _ = _generate_chat(f"Solve concisely and put your final answer in \\boxed{{}}.\n\n{row['problem']}", disable_lora, max_new_tokens=220)
        if verify_math_answer(reply, row["answer"]):
            m_ok += 1
    m_acc = round(100.0 * m_ok / max(1, len(math500_items)), 2)
    print(f"  [Gen] HumanEval pass@1={he_acc}% | MATH-500={m_acc}%")
    out["generative"] = {"humaneval_pass1_pct": he_acc, "math500_acc_pct": m_acc}

    for pid, p in LIVE_PROMPTS:
        reply, tok_s, sw = _generate_chat(p, disable_lora, max_new_tokens=140)
        print(f"  [{pid:11s}] {tok_s:5.2f} tok/s | sw={sw:.2f} | {reply.replace(chr(10), ' ')[:150]}")
        out["live_chat"].append({"id": pid, "prompt": p, "reply": reply, "tok_s": tok_s, "switches_per_layer": sw})
    return out


res_stock = evaluate_30b_suite("full", NUM_PAGES, disable_lora=True, tag="STOCK_8of8", run_generative=True)
res_zeroshot = evaluate_30b_suite("fixed", K_TARGET, disable_lora=True, tag="RACHIS_2of8_ZEROSHOT", run_generative=False)
'''

CELL_5_TRAIN_ALL_EXPERT = r"""
# =============================================================================
# ALL-EXPERT SELF-DISTILLATION (K in {2, 4} out of 8, 6,144 experts + Attention)
# Note: during teacher forward, FusedExpertResidualLoRA stays inactive because
# lora_B is inside trainable adapters; we temporarily disable FusedExpert deltas
# alongside model.disable_adapter() for clean unmodified teacher logits!
# =============================================================================
torch.cuda.empty_cache()
model.config.use_cache = False
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()

import bitsandbytes as bnb
opt = bnb.optim.AdamW8bit(trainable_params, lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HEAL_STEPS)

rng_tr = np.random.default_rng(2026)
first_dev = next(model.parameters()).device
n_train = train_x.shape[0]

def _set_fused_hook_scale(val: float) -> None:
    for layer in decoder_layers:
        exp_mod = getattr(getattr(layer, "mlp", None), "experts", None)
        if hasattr(exp_mod, "scaling"):
            exp_mod.scaling = val

t0 = time.perf_counter()
for step in range(1, HEAL_STEPS + 1):
    opt.zero_grad(set_to_none=True)
    log_ce, log_kl = 0.0, 0.0
    for _ in range(GRAD_ACCUM):
        idx_i = int(rng_tr.integers(0, n_train))
        xb = train_x[idx_i : idx_i + 1].to(first_dev)
        real_len = int(train_lens_t[idx_i].item())
        labels = xb.clone()
        if real_len < xb.shape[1]:
            labels[0, real_len:] = -100

        with torch.no_grad(), model.disable_adapter():
            _set_fused_hook_scale(0.0)
            set_gate_mode("full", k_pages=NUM_PAGES)
            t_logits = model(input_ids=xb, output_router_logits=False).logits[:, :-1, :].float()
            t_probs = F.softmax(t_logits / KL_TEMP, dim=-1)
            del t_logits

        _set_fused_hook_scale(2.0)
        k_sample = K_TARGET if (rng_tr.random() < 0.5) else K_WIDE
        set_gate_mode("fixed", k_pages=k_sample)
        s_out = model(input_ids=xb, labels=labels, output_router_logits=False)
        ce_loss = s_out.loss.float()
        s_log_probs = F.log_softmax(s_out.logits[:, :-1, :].float() / KL_TEMP, dim=-1)

        valid_mask = (labels[:, 1:] != -100).float()
        kl_per_tok = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1)
        kl_loss = (kl_per_tok * valid_mask).sum() / valid_mask.sum().clamp_min(1.0) * (KL_TEMP * KL_TEMP)
        del s_log_probs, t_probs

        bal_total = torch.zeros((), device=first_dev, dtype=torch.float32)
        for l_idx, rl in enumerate([wg._last_logits for wg in wrapped_gates]):
            probs = F.softmax(rl.float(), dim=-1)
            p_probs = torch.matmul(probs, page_matrices[l_idx].to(probs.device))
            mean_p = p_probs.reshape(-1, NUM_PAGES).mean(dim=0)
            bal_total = bal_total + (NUM_PAGES * torch.sum(mean_p * mean_p))
        bal_total = bal_total / num_layers

        loss = (0.45 * ce_loss + 0.55 * kl_loss + 0.10 * bal_total) / GRAD_ACCUM
        loss.backward()
        log_ce += float(ce_loss.item()) / GRAD_ACCUM
        log_kl += float(kl_loss.item()) / GRAD_ACCUM

    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
    opt.step()
    sched.step()
    if step == 1 or step % 25 == 0:
        print(f"  [Qwen3-30B All-Expert] step {step:3d}/{HEAL_STEPS} | ce={log_ce:.4f} | kl={log_kl:.4f} | {time.perf_counter()-t0:.0f}s")

_set_fused_hook_scale(2.0)
model.gradient_checkpointing_disable()
heal_time_s = round(time.perf_counter() - t0, 2)
print(f"Finished All-Expert RACHIS conversion in {heal_time_s}s ({heal_time_s/60:.1f} min)")

save_dir = "/content/rachis_exp021_qwen3_30b_adapter"
model.save_pretrained(save_dir)
print(f"Saved adapter to {save_dir}")

res_2of8 = evaluate_30b_suite("fixed", K_TARGET, disable_lora=False, tag="RACHIS_2of8_HEALED", run_generative=True)
res_4of8 = evaluate_30b_suite("fixed", K_WIDE, disable_lora=False, tag="RACHIS_4of8_HEALED", run_generative=True)
"""

CELL_6_REPORT = r"""
def _f(v):
    return f"{v:5.2f}%" if isinstance(v, (int, float)) else "  N/A "

print("\n================ EXP-021 QWEN3-30B-A3B ALL-EXPERT COMPARISON ================")
for r in (res_stock, res_zeroshot, res_2of8, res_4of8):
    g = r.get("generative") or {}
    print(
        f"{r['tag']:22s} | Experts={r['k_pages']}/{NUM_PAGES} ({r['pct_experts']:4.0f}%) | "
        f"ARC={_f(r['arc_acc_pct'])} | MMLU-Pro={_f(r['mmlu_pro_acc_pct'])} | "
        f"HumanEval={_f(g.get('humaneval_pass1_pct'))} | MATH-500={_f(g.get('math500_acc_pct'))}"
    )

report = {
    "experiment": "EXP-021",
    "title": "All-Expert RACHIS Conversion on Qwen3-30B-A3B-Instruct-2507 (4-bit QLoRA)",
    "gpu_name": gpu_name,
    "vram_gb": round(vram_gb, 2),
    "model_id": MODEL_ID,
    "num_layers": num_layers,
    "num_experts": num_experts,
    "num_pages": NUM_PAGES,
    "trainable_params": n_train_params,
    "expert_trainable_params": expert_trainable,
    "heal_steps": HEAL_STEPS,
    "heal_time_s": heal_time_s,
    "results": {
        "stock_8of8": res_stock,
        "rachis_2of8_zeroshot": res_zeroshot,
        "rachis_2of8_healed": res_2of8,
        "rachis_4of8_healed": res_4of8,
    },
}

out_path = "/content/exp_021_colab_qwen3_30b_all_expert.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(f"\nSaved full report to {out_path}")

try:
    from google.colab import files
    files.download(out_path)
except Exception as exc:
    print(f"Manual download mode ({exc}); grab {out_path} from Files pane.")
"""


def build_notebook() -> dict:
    return {
        "cells": [
            md_cell(CELL_0_MD),
            code_cell(CELL_1_SETUP),
            code_cell(CELL_2_MODEL_AND_GATE),
            code_cell(CELL_3_DATA),
            code_cell(CELL_4_SCORERS),
            code_cell(CELL_5_TRAIN_ALL_EXPERT),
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

    # 1. AST parse every Python cell
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        ast.parse(src)
        print(f"[ok] Cell {idx} AST syntax valid")

    # 2. Local PyTorch unit test of CausalChunkFragmentGate + FusedExpertResidualLoRA + Scorers
    import numpy as np
    import sympy as sp
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ns: dict = {"np": np, "sp": sp, "torch": torch, "nn": nn, "F": F, "re": __import__("re"), "os": __import__("os"), "sys": __import__("sys"), "subprocess": __import__("subprocess"), "tempfile": __import__("tempfile")}
    c2_src = "".join(nb["cells"][2]["source"])
    c2_defs = c2_src[c2_src.index("def cluster_experts_into_pages"): c2_src.index("\n# Inspect expert module layout")]
    exec(c2_defs, ns)

    c4_src = "".join(nb["cells"][4]["source"])
    c4_defs = c4_src[c4_src.index("def _extract_python_code"): c4_src.index("\n@torch.no_grad()\ndef _score_mc_choice")]
    exec(c4_defs, ns)

    class MockRouter3(nn.Module):
        def __init__(self, d: int, e: int, k: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(e, d))
            self.top_k = k
            self.norm_topk_prob = True

        def forward(self, x):
            logits = F.linear(x, self.weight)
            w, idx = torch.topk(F.softmax(logits, dim=-1), self.top_k, dim=-1)
            return logits, w, idx

    class MockFusedExperts(nn.Module):
        def forward(self, x, *args, **kwargs):
            return x * 0.5

    pm = ns["cluster_experts_into_pages"](torch.randn(128, 32).numpy(), 8)
    assert len(pm) == 128 and all(np.sum(pm == p) == 16 for p in range(8))

    wg = ns["CausalChunkFragmentGate"](MockRouter3(32, 128, 8), pm, num_pages=8, top_k=8, chunk_size=8, hysteresis_tau=0.08)
    fused = ns["FusedExpertResidualLoRA"](MockFusedExperts(), wg, d_model=32, r=4)

    # Strict causality test (changing 16..31 never alters 0..15; changing token 7 never alters 0..6)
    wg.eval()
    wg.mode = "fixed"
    wg.active_pages = 2
    x1 = torch.randn(1, 32, 32)
    x2 = x1.clone()
    x2[:, 16:, :] += 5.0
    x3 = x1.clone()
    x3[:, 7, :] += 5.0
    with torch.no_grad():
        l1, _, _ = wg(x1)
        l2, _, _ = wg(x2)
        l3, _, _ = wg(x3)
    assert torch.allclose(l1[:16], l2[:16], atol=1e-5), "Causal gate leaked tokens 16..31 into 0..15!"
    assert torch.allclose(l1[:7], l3[:7], atol=1e-5), "Causal gate leaked token 7 into 0..6!"

    # Rolling decode window clamping <= chunk_size
    wg.reset_telemetry()
    with torch.no_grad():
        _ = wg(torch.randn(1, 12, 32))
        for _ in range(15):
            _ = wg(torch.randn(1, 1, 32))
            assert wg._decode_x_win.shape[0] <= 8

    # STE + FusedExpertResidualLoRA backward gradient flow
    wg.train()
    x_tr = torch.randn(1, 16, 32, requires_grad=True)
    logits, w_tr, idx_tr = wg(x_tr)
    y_tr = fused(x_tr)
    (y_tr.sum() + logits.sum()).backward()
    assert wg.page_router.weight.grad is not None, "Missing page_router grad"
    assert fused.lora_A.grad is not None and fused.lora_B.grad is not None, "Missing FusedExpertResidualLoRA grads"
    print("[ok] CausalChunkFragmentGate (128 experts, 8 frags) & FusedExpertResidualLoRA passed strict causality, rolling decode, STE & grads")

    # Scorers test
    assert ns["verify_humaneval_solution"]("def add(a,b):\n", "```python\ndef add(a,b):\n    return a+b\n```", "def check(c):\n    assert c(2,3)==5\n", "add")
    assert ns["verify_math_answer"](r"\boxed{\frac{1}{2}}", "0.5")
    print("[ok] HumanEval + MATH-500 scorers passed")
    print(f"\nALL CHECKS PASSED -> Ready for Colab A100: {NB_PATH}")


if __name__ == "__main__":
    main()
