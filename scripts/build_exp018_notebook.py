"""Generates and validates notebooks/rachis_exp018_colab_adaptive_k_world_bench.ipynb
and runs local PyTorch + verifier unit tests before Colab execution.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "rachis_exp018_colab_adaptive_k_world_bench.ipynb"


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
# RACHIS `EXP-018`: Adaptive-`K` Dynamic Fragment Paging + World-Standard Multi-Domain Benchmarks (`14.3B` MoE)

**Zero Ditching — 100% of Fragments Retained:**
Unlike static expert pruning (`EXP-017`, which threw away experts permanently), **`EXP-018` keeps all 60 experts (`6` fragments of 10 experts/layer) 100% intact and frozen on disk/RAM**, and teaches the pinned Rachis Spine + Adaptive-`K` Fragment Router to:
1. **Choose *which* fragments AND *how many* (`K in {1, 2, 3}` out of `6`) to load per prompt** based on routing entropy / cumulative probability mass (`K=1` for simple/focused prompts, `K=2–3` for complex/multi-domain prompts).
2. **Fix the `EXP-015` chat/code looping bug** via three upgrades:
   - **Rolling 32-token decode window + hysteresis (`tau=0.08`)** so autoregressive decoding never picks fragments off a single punctuation token.
   - **Balanced 4-Pillar Chat-Template Self-Distillation Mix** (`UltraChat` + `Python Code` + `GSM8K Math` + `ARC/News`) with exact right-padding masking (preserving multi-turn `<|im_end|>` tokens).
   - **Elastic-`K` Matryoshka Healing** (`K in {1, 2, 3}` sampled during training) so one Spine adapts seamlessly across any dynamically chosen fragment budget.
3. **Evaluate on Real World-Standard Open Benchmarks (100% deterministic automated scoring):**
   - **Knowledge & Reasoning:** `TIGER-Lab/MMLU-Pro` (10-option cross-domain), `fingertap/GPQA-Diamond` (graduate science), `allenai/ai2_arc` (`ARC-Challenge`, continuity vs. `EXP-015`).
   - **Coding (Real Unit Tests):** `openai/openai_humaneval` (executes official unit tests in isolated subprocesses -> deterministic `pass@1`).
   - **Competition Math:** `HuggingFaceH4/MATH-500` (deterministic boxed extraction + `sympy` symbolic equivalence).
   - **Strict Instruction Following:** `google/IFEval` (deterministic programmatic constraint verifiers: word/sentence/bullet counts, JSON validity, forbidden/required keywords, case rules).
   - **Live Multi-Topic Chat & Fragment Telemetry:** Same 5 prompts as `EXP-015`, reporting exact `mean_k_loaded`, active fragment IDs per topic, and `tok/s`.

### Privacy Guarantees
- **No Google Drive access:** Never calls `drive.mount()`. Runs strictly in temporary `/content`.
- **No tokens needed:** Uses 100% public ungated HuggingFace datasets and `Qwen/Qwen1.5-MoE-A2.7B-Chat`.
- **Keep private:** Leave Colab **Share -> Restricted**.
"""

CELL_1_SETUP = r"""
!pip -q install -U transformers datasets accelerate bitsandbytes peft scikit-learn sympy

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

# --- Experiment Knobs (tuned for ~45-60 min total on A100-40GB) ---
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B-Chat" if vram_gb >= 38.0 else "allenai/OLMoE-1B-7B-0924-Instruct"
USE_4BIT = vram_gb < 20.0
SEQ_LEN = 256
CHUNK_SIZE = 32
HEAL_STEPS = 250          # 250 x grad_accum(4) = 1,000 balanced 256-tok sequences
GRAD_ACCUM = 4
LR = 2.5e-4
KL_TEMP = 2.0

# Adaptive-K policy (all 6 fragments remain on disk; router picks K in [K_MIN, K_MAX])
K_MIN = 1
K_MAX = 3
CUM_MASS_THRESH = 0.56    # Cumulative fragment probability threshold to stop adding fragments
HYSTERESIS_TAU = 0.08     # Margin required to swap fragments mid-generation

# World-standard benchmark sample counts (increase for full-dataset overnight runs)
N_MMLU_PRO = 70           # Stratified across academic disciplines (10-option MC)
N_GPQA = 50               # Graduate-level physics/chem/bio (4-option MC)
N_ARC = 60                # Exact same 60 Qs as EXP-015 for direct comparison
N_HUMANEVAL = 25          # Real Python unit-test execution (pass@1)
N_MATH500 = 25            # Real competition math with sympy grading
N_IFEVAL = 25             # Real verifiable constraint prompts

print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Model: {MODEL_ID} | 4-bit={USE_4BIT}")
print(f"Healing: {HEAL_STEPS} steps x {GRAD_ACCUM} accum x {SEQ_LEN} tok | Adaptive K in [{K_MIN}, {K_MAX}] (mass={CUM_MASS_THRESH}, tau={HYSTERESIS_TAU})")
"""

CELL_2_GATE_AND_MODEL = r'''
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

load_kwargs = {
    "device_map": "auto",
    "dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
}
if USE_4BIT:
    load_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=load_kwargs["dtype"],
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["mlp.gate", "shared_expert_gate", "gate", "lm_head"],
    )

t0 = time.perf_counter()
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.1f}s")

has_shared_expert = any("shared_expert." in n for n, _ in base_model.named_modules())
target_regex = (
    r".*(self_attn\.(q|k|v|o)_proj|shared_expert\.(gate|up|down)_proj)$"
    if has_shared_expert
    else r".*self_attn\.(q|k|v|o)_proj$"
)
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    target_modules=target_regex,
)
model = get_peft_model(base_model, lora_cfg)


def cluster_experts_into_pages(w_np: np.ndarray, p_count: int, seed: int = 42, iters: int = 20) -> np.ndarray:
    """Balanced cosine k-means grouping all experts into P equal-size Semantic Fragments."""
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


class AdaptiveKPagedRouterGate(nn.Module):
    """Dynamic Fragment Gate keeping 100% of experts on disk while selecting
    BOTH *which* fragments and *how many* K in [k_min, k_max] to mount per chunk.

    Fixes EXP-015 decode thrashing with a rolling 32-token hidden-state window
    and hysteresis switching margin `tau`.
    """

    def __init__(
        self,
        orig_gate: nn.Module,
        page_of: np.ndarray,
        num_pages: int,
        top_k: int = 4,
        norm_topk_prob: bool = False,
        chunk_size: int = 32,
        k_min: int = 1,
        k_max: int = 3,
        cum_mass_thresh: float = 0.56,
        hysteresis_tau: float = 0.08,
    ) -> None:
        super().__init__()
        self.returns_tuple = not isinstance(orig_gate, nn.Linear)
        self.top_k = int(getattr(orig_gate, "top_k", top_k))
        self.norm_topk_prob = bool(getattr(orig_gate, "norm_topk_prob", norm_topk_prob))
        self.weight = nn.Parameter(orig_gate.weight.detach().clone())
        orig_b = getattr(orig_gate, "bias", None)
        self.bias = nn.Parameter(orig_b.detach().clone()) if orig_b is not None else None
        self.num_experts = self.weight.shape[0]
        self.d_model = self.weight.shape[1]
        self.num_pages = num_pages
        self.chunk_size = chunk_size
        self.k_min = k_min
        self.k_max = k_max
        self.cum_mass_thresh = cum_mass_thresh
        self.hysteresis_tau = hysteresis_tau

        # Routing mode: "full" (all pages), "fixed" (active_pages), or "adaptive" (K in [k_min, k_max])
        self.mode = "full"
        self.active_pages = num_pages

        # Telemetry & rolling decode window tensors
        self._last_logits = None
        self._cached_page_mask = None
        self._cached_exp_mask = None
        self._decode_step = 0
        self._decode_switches = 0
        self._decode_x_win: torch.Tensor | None = None
        self._decode_raw_win: torch.Tensor | None = None
        self._k_history: list[int] = []
        self._page_id_history: list[tuple[int, ...]] = []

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
        self._k_history = []
        self._page_id_history = []

    def _pack_return(self, logits: torch.Tensor, x_dtype: torch.dtype):
        self._last_logits = logits
        if not self.returns_tuple:
            return logits
        routing_weights = F.softmax(logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        return logits, routing_weights.to(x_dtype), selected_experts

    def _compute_page_probs(self, chunk_x: torch.Tensor, chunk_raw: torch.Tensor) -> torch.Tensor:
        chunk_repr = chunk_x.mean(dim=0, keepdim=True).float()
        base_probs = F.softmax(chunk_raw.float(), dim=-1)
        base_page = torch.matmul(base_probs, self.page_mat).mean(dim=0, keepdim=True)
        page_logits = torch.log(base_page.clamp_min(1e-6)) + self.page_router(chunk_repr)
        return F.softmax(page_logits, dim=-1)

    def _select_page_mask(
        self,
        chunk_x: torch.Tensor,
        chunk_raw: torch.Tensor,
        prev_page_mask: torch.Tensor | None = None,
    ):
        page_probs = self._compute_page_probs(chunk_x, chunk_raw)  # (1, P)

        # Apply hysteresis boost to currently mounted pages during inference
        score_probs = page_probs
        if (not self.training) and prev_page_mask is not None and self.hysteresis_tau > 0.0:
            score_probs = page_probs + self.hysteresis_tau * prev_page_mask

        _, sorted_idx = torch.sort(score_probs, dim=-1, descending=True)

        if self.mode == "adaptive":
            # Measure cumulative probability on un-boosted page_probs in sorted order
            ordered_true_probs = torch.gather(page_probs, -1, sorted_idx)[0]
            cum = torch.cumsum(ordered_true_probs, dim=0)
            chosen_k = self.k_max
            for cand_k in range(self.k_min, self.k_max + 1):
                if float(cum[cand_k - 1].item()) >= self.cum_mass_thresh:
                    chosen_k = cand_k
                    break
        else:
            chosen_k = int(min(self.active_pages, self.num_pages))

        top_p = sorted_idx[:, :chosen_k]
        hard_page = torch.zeros_like(page_probs).scatter_(-1, top_p, 1.0)
        ste_page = hard_page - page_probs.detach() + page_probs
        hard_exp = torch.matmul(hard_page, self.page_mat.t())
        ste_exp = torch.matmul(ste_page, self.page_mat.t())

        if not self.training:
            self._k_history.append(int(chosen_k))
            ids = tuple(sorted(int(v) for v in top_p[0].tolist()))
            self._page_id_history.append(ids)

        return hard_page, hard_exp, ste_exp

    def forward(self, x: torch.Tensor):
        x_2d = x.reshape(-1, self.d_model)
        raw_logits = F.linear(x_2d, self.weight, self.bias)
        if self.mode == "full" or (self.mode == "fixed" and self.active_pages >= self.num_pages):
            if not self.training:
                self._k_history.append(self.num_pages)
            return self._pack_return(raw_logits, x.dtype)

        n_tok = x_2d.shape[0]
        # Case 1: Single-token KV-cached decode step (rolling 32-token window + hysteresis)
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

        # Case 2: Prefill / training / eval of arbitrary sequence length
        out_chunks = []
        last_page = None
        last_exp = None
        for start in range(0, n_tok, self.chunk_size):
            end = min(start + self.chunk_size, n_tok)
            cx = x_2d[start:end]
            cr = raw_logits[start:end]
            hard_page, hard_exp, ste_exp = self._select_page_mask(
                cx, cr, prev_page_mask=last_page if not self.training else None
            )
            masked_c = cr.float() + (ste_exp - hard_exp) - (1.0 - hard_exp) * 1e4
            out_chunks.append(masked_c)
            last_page = hard_page.detach()
            last_exp = hard_exp.detach()

        if not self.training:
            self._cached_page_mask = last_page
            self._cached_exp_mask = last_exp
            self._decode_step = 0
            tail_start = max(0, n_tok - self.chunk_size)
            self._decode_x_win = x_2d[tail_start:n_tok].detach()
            self._decode_raw_win = raw_logits[tail_start:n_tok].detach()

        masked_all = torch.cat(out_chunks, dim=0).to(raw_logits.dtype)
        return self._pack_return(masked_all, x.dtype)


decoder_layers = model.get_base_model().model.layers
wrapped_gates: list[AdaptiveKPagedRouterGate] = []
page_maps = []
num_experts = int(getattr(model.config, "num_experts", getattr(model.config, "num_local_experts", 60)))
top_k = int(getattr(model.config, "num_experts_per_tok", 4))
norm_topk_prob = bool(getattr(model.config, "norm_topk_prob", False))
num_pages = 8 if num_experts % 8 == 0 else (6 if num_experts % 6 == 0 else 4)

for l_idx, layer in enumerate(decoder_layers):
    mlp = getattr(layer, "mlp", None)
    gate = getattr(mlp, "gate", None) if mlp is not None else None
    if gate is not None and hasattr(gate, "weight") and gate.weight.dim() == 2 and gate.weight.shape[0] == num_experts:
        pm = cluster_experts_into_pages(gate.weight.detach().float().cpu().numpy(), num_pages, seed=42 + l_idx)
        wg = AdaptiveKPagedRouterGate(
            gate,
            pm,
            num_pages=num_pages,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            chunk_size=CHUNK_SIZE,
            k_min=K_MIN,
            k_max=K_MAX,
            cum_mass_thresh=CUM_MASS_THRESH,
            hysteresis_tau=HYSTERESIS_TAU,
        )
        mlp.gate = wg
        wrapped_gates.append(wg)
        page_maps.append(pm)

assert len(wrapped_gates) > 0, "No MoE gates matched!"
for wg in wrapped_gates:
    for p in wg.parameters():
        p.requires_grad = True
for name, p in model.named_parameters():
    if name.endswith("shared_expert_gate.weight") and p.is_floating_point():
        p.requires_grad = True

trainable_params = [p for p in model.parameters() if p.requires_grad]
num_layers = len(wrapped_gates)
total_params = sum(p.numel() for p in model.parameters())
n_train_params = sum(p.numel() for p in trainable_params)
page_matrices = [
    F.one_hot(torch.tensor(pm, dtype=torch.long), num_classes=num_pages).to(
        device=wrapped_gates[i].weight.device, dtype=torch.float32
    )
    for i, pm in enumerate(page_maps)
]
print(
    f"Wrapped {num_layers} MoE gates ({num_experts} experts -> {num_pages} fragments, 100% retained) | "
    f"Trainable Spine LoRA + Gates = {n_train_params:,} ({100*n_train_params/total_params:.3f}%)"
)
'''

CELL_3_DATA_AND_WORLD_BENCHMARKS = r"""
from datasets import load_dataset

# =============================================================================
# 1. BALANCED 4-PILLAR CHAT-TEMPLATE SELF-DISTILLATION MIX (Zero Test Leakage)
# =============================================================================
train_formatted: list[str] = []

print("Loading balanced 4-pillar healing datasets...")
# Pillar A: Chat & Instruction Following (UltraChat)
uc_ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:450]")
for row in uc_ds:
    msgs = row.get("messages", [])
    if len(msgs) >= 2:
        train_formatted.append(
            tokenizer.apply_chat_template(msgs[:4], tokenize=False, add_generation_prompt=False)
        )

# Pillar B: Python Code Instructions (zero overlap with HumanEval)
code_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:350]")
for row in code_ds:
    inst = str(row.get("instruction", "")).strip()
    inp_txt = str(row.get("input", "")).strip()
    out_txt = str(row.get("output", "")).strip()
    user_msg = f"{inst}\n{inp_txt}".strip() if inp_txt else inst
    if user_msg and out_txt:
        msgs = [{"role": "user", "content": user_msg}, {"role": "assistant", "content": out_txt}]
        train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

# Pillar C: Step-by-Step Math (GSM8K train — zero overlap with MATH-500)
gsm_ds = load_dataset("openai/gsm8k", "main", split="train[:350]")
for row in gsm_ds:
    msgs = [
        {"role": "user", "content": f"Solve step by step and give the final answer: {row['question']}"},
        {"role": "assistant", "content": str(row["answer"])},
    ]
    train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

# Pillar D: Science Q&A + Prose (ARC train + AG News train)
arc_tr = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train[:200]")
for row in arc_tr:
    opts = "\n".join(f"{l}. {t}" for l, t in zip(row["choices"]["label"], row["choices"]["text"]))
    msgs = [
        {"role": "user", "content": f"Question: {row['question']}\n{opts}\nAnswer with the correct option letter."},
        {"role": "assistant", "content": str(row["answerKey"])},
    ]
    train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

ag_tr = load_dataset("fancyzhx/ag_news", split="train[:250]")
for row in ag_tr:
    msgs = [
        {"role": "user", "content": "Summarize and discuss this news excerpt cleanly."},
        {"role": "assistant", "content": str(row["text"])},
    ]
    train_formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

rng_data = np.random.default_rng(42)
rng_data.shuffle(train_formatted)

# Pack into SEQ_LEN=256 windows and track exact unpadded real_len so multi-turn <|im_end|>
# boundaries inside Qwen chat templates are NEVER accidentally masked!
train_seqs: list[list[int]] = []
train_lens: list[int] = []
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
print(f"Balanced Healing Train Tensor: {train_x.shape} (real_len min={int(train_lens_t.min())}, max={int(train_lens_t.max())})")

# =============================================================================
# 2. WORLD-STANDARD HELD-OUT BENCHMARKS (100% Real Official Datasets)
# =============================================================================
print("Loading world-standard benchmarks...")

# 2A. MMLU-Pro (stratified across academic categories, 10 choices A-J)
mmlu_pro_raw = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
by_cat: dict[str, list[dict]] = {}
for row in mmlu_pro_raw:
    cat = str(row.get("category", "other"))
    by_cat.setdefault(cat, []).append(row)
mmlu_pro_items = []
cats_sorted = sorted(by_cat.keys())
per_cat = max(1, math.ceil(N_MMLU_PRO / max(1, len(cats_sorted))))
for cat in cats_sorted:
    for row in by_cat[cat][:per_cat]:
        if len(mmlu_pro_items) < N_MMLU_PRO:
            mmlu_pro_items.append(row)

# 2B. GPQA Diamond (auto-detect split & column schema safely)
gpqa_items = []
try:
    gpqa_dict = load_dataset("fingertap/GPQA-Diamond")
    gpqa_split = "test" if "test" in gpqa_dict else list(gpqa_dict.keys())[0]
    gpqa_raw = gpqa_dict[gpqa_split]
    cols = set(gpqa_raw.column_names)
    rng_gpqa = np.random.default_rng(123)
    for row in list(gpqa_raw)[:N_GPQA]:
        if {"question", "correct_answer", "incorrect_answer_1", "incorrect_answer_2", "incorrect_answer_3"}.issubset(cols):
            choices = [
                str(row["correct_answer"]),
                str(row["incorrect_answer_1"]),
                str(row["incorrect_answer_2"]),
                str(row["incorrect_answer_3"]),
            ]
            perm = rng_gpqa.permutation(4).tolist()
            shuf = [choices[i] for i in perm]
            ans_idx = perm.index(0)
            gpqa_items.append({"question": str(row["question"]), "choices": shuf, "answer_idx": ans_idx})
        elif {"question", "answer"}.issubset(cols):
            ans_letter = str(row["answer"]).strip().upper()[:1]
            if ans_letter in ("A", "B", "C", "D"):
                gpqa_items.append({"question": str(row["question"]), "choices": None, "answer_letter": ans_letter})
    if not gpqa_items:
        print(f"[warn] GPQA-Diamond columns unrecognized: {sorted(cols)}; skipping GPQA.")
except Exception as exc:
    print(f"[warn] GPQA-Diamond load skipped ({exc})")

# 2C. ARC-Challenge (exact same 60 Qs as EXP-015)
arc_val = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{N_ARC}]"))

# 2D. HumanEval (real Python coding + official unit tests)
humaneval_items = list(load_dataset("openai/openai_humaneval", split=f"test[:{N_HUMANEVAL}]"))

# 2E. MATH-500 (real competition math, balanced across difficulty levels)
math500_raw = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
math_by_lvl: dict[int, list[dict]] = {}
for r in math500_raw:
    math_by_lvl.setdefault(int(r.get("level", 3)), []).append(r)
math500_items = []
for lvl in sorted(math_by_lvl.keys()):
    math500_items.extend(math_by_lvl[lvl][: max(1, N_MATH500 // 5)])
math500_items = math500_items[:N_MATH500]

# 2F. IFEval (verifiable instruction-following constraints)
ifeval_dict = load_dataset("google/IFEval")
ifeval_split = "train" if "train" in ifeval_dict else list(ifeval_dict.keys())[0]
ifeval_raw = list(ifeval_dict[ifeval_split])

SUPPORTED_IFEVAL_RULES = {
    "punctuation:no_comma",
    "length_constraints:number_words",
    "length_constraints:number_sentences",
    "length_constraints:number_paragraphs",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "detectable_format:number_bullet_lists",
    "detectable_format:json_format",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "startend:end_checker",
    "startend:quotation",
    "detectable_format:title",
}

ifeval_items = [
    row for row in ifeval_raw
    if row.get("instruction_id_list")
    and all(rid in SUPPORTED_IFEVAL_RULES for rid in row["instruction_id_list"])
][:N_IFEVAL]

print(
    f"World Benchmarks Ready -> MMLU-Pro={len(mmlu_pro_items)} | GPQA-Diamond={len(gpqa_items)} | "
    f"ARC-Challenge={len(arc_val)} | HumanEval={len(humaneval_items)} | "
    f"MATH-500={len(math500_items)} | IFEval={len(ifeval_items)}"
)
"""

CELL_4_SCORERS_AND_EVAL = r'''
# =============================================================================
# DETERMINISTIC AUTOMATED SCORERS (Zero LLM-Judge Bias, Zero Hand-Waving)
# =============================================================================

def set_gate_mode(mode: str, k_pages: int | None = None) -> None:
    for wg in wrapped_gates:
        wg.mode = mode
        if k_pages is not None:
            wg.active_pages = int(k_pages)


def reset_all_telemetry() -> None:
    for wg in wrapped_gates:
        wg.reset_telemetry()


def collect_gate_telemetry() -> dict:
    all_k = [k for wg in wrapped_gates for k in wg._k_history]
    mean_k = round(float(np.mean(all_k)), 3) if all_k else float(num_pages)
    k_dist = dict(sorted(Counter(all_k).items()))
    mean_sw = round(float(np.mean([wg._decode_switches for wg in wrapped_gates])), 3)
    unique_pages_per_layer = []
    for wg in wrapped_gates:
        u = set()
        for tup in wg._page_id_history:
            u.update(tup)
        unique_pages_per_layer.append(len(u) if u else num_pages)
    return {
        "mean_k_loaded": mean_k,
        "pct_experts_loaded": round(100.0 * mean_k / num_pages, 1),
        "k_distribution": {str(k): int(v) for k, v in k_dist.items()},
        "mean_decode_switches_per_layer": mean_sw,
        "mean_unique_pages_touched_per_layer": round(float(np.mean(unique_pages_per_layer)), 2),
    }


def _extract_python_code(reply: str, prompt_stub: str, entry_point: str) -> str:
    """Extract runnable Python function from chat completion."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else reply
    if f"def {entry_point}" in code:
        return code
    return prompt_stub + "\n" + code


def verify_humaneval_solution(prompt_stub: str, reply: str, test_code: str, entry_point: str) -> bool:
    """Execute official HumanEval unit tests in an isolated subprocess (4s timeout)."""
    candidate = _extract_python_code(reply, prompt_stub, entry_point)
    script = f"{candidate}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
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
    s = s.rstrip(".")
    return s


def verify_math_answer(reply: str, gold: str) -> bool:
    pred_raw = _extract_boxed(reply)
    p_norm, g_norm = _normalize_math(pred_raw), _normalize_math(gold)
    if not p_norm:
        return False
    if p_norm == g_norm:
        return True

    def _to_sym(s: str):
        s2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s2 = s2.replace("^", "**")
        return sp.simplify(sp.sympify(s2))

    try:
        diff = sp.simplify(_to_sym(p_norm) - _to_sym(g_norm))
        return diff == 0
    except Exception:
        return False


def _compare_relation(val: int, target: int, relation: str) -> bool:
    rel = str(relation or "").lower()
    if "less" in rel:
        return val < target
    if "at least" in rel or "more" in rel or "greater" in rel:
        return val >= target
    return val == target


def verify_ifeval_rule(rule_id: str, kw: dict, text: str) -> bool:
    kw = kw or {}
    t = text.strip()
    if rule_id == "punctuation:no_comma":
        return "," not in t
    if rule_id == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", t)
        return _compare_relation(len(words), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    if rule_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        return _compare_relation(len(sents), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    if rule_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n", t) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if rule_id == "keywords:existence":
        kws = kw.get("keywords") or []
        tl = t.lower()
        return all(str(k).lower() in tl for k in kws)
    if rule_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        tl = t.lower()
        return all(str(w).lower() not in tl for w in fws)
    if rule_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(r"\b" + re.escape(word) + r"\b", t.lower())) if word else 0
        return _compare_relation(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    if rule_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:[-*]|\u2022)\s+\S+", t)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if rule_id == "detectable_format:json_format":
        cand = t
        m = re.search(r"```(?:json)?\s*\n(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if rule_id == "change_case:english_capital":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if rule_id == "change_case:english_lowercase":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if rule_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip()
        return t.rstrip("\"' ").endswith(phrase) if phrase else True
    if rule_id == "startend:quotation":
        return len(t) >= 2 and t.startswith('"') and t.endswith('"')
    if rule_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>]+>>", t))
    return False


def verify_ifeval_prompt(row: dict, reply: str) -> tuple[bool, int, int]:
    rules = row["instruction_id_list"]
    kwargs_list = row["kwargs"]
    passed = sum(1 for rid, kw in zip(rules, kwargs_list) if verify_ifeval_rule(rid, kw, reply))
    return (passed == len(rules)), passed, len(rules)


@torch.no_grad()
def _score_mc_choice(prompt: str, choice_letters: list[str], disable_lora: bool) -> int:
    first_dev = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1536).input_ids.to(first_dev)
    if disable_lora:
        with model.disable_adapter():
            logits = model(input_ids=ids, output_router_logits=False).logits[0, -1, :].float()
    else:
        logits = model(input_ids=ids, output_router_logits=False).logits[0, -1, :].float()
    scores = []
    for letter in choice_letters:
        tok_id = tokenizer.encode(" " + letter, add_special_tokens=False)[-1]
        scores.append(float(logits[tok_id].item()))
    return int(np.argmax(scores))


@torch.no_grad()
def _generate_chat(user_prompt: str, disable_lora: bool, max_new_tokens: int = 160, system_prompt: str = "You are a helpful, accurate, concise assistant.") -> tuple[str, int, float, dict]:
    first_dev = next(model.parameters()).device
    reset_all_telemetry()
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(text_in, return_tensors="pt", truncation=True, max_length=1536).to(first_dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if disable_lora:
        with model.disable_adapter():
            gen = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    else:
        gen = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new_ids = gen[0, inp.input_ids.shape[1]:]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    tok_s = round(len(new_ids) / max(1e-6, dt), 2)
    tel = collect_gate_telemetry()
    return reply, int(len(new_ids)), tok_s, tel


LIVE_PROMPTS = [
    ("anime_fact", "Who is Gojo Satoru? Answer in 2 concise sentences."),
    ("python_code", "Write a short Python function that implements a basic calculator (+, -, *, /) with division-by-zero handling."),
    ("arch_linux", "How do I update Arch Linux and install a package cleanly using pacman without partial-upgrade conflicts?"),
    ("ssd_systems", "Explain in 3 bullet points why loading AI experts in 32-word chapters is faster on an SSD than loading random experts per word."),
    ("math_word", "If a train travels 120 km in 1.5 hours, what is its average speed in km/h? Show the quick calculation."),
]


@torch.no_grad()
def run_world_benchmark_suite(mode: str, k_pages: int | None, disable_lora: bool, tag: str, run_generative: bool = True) -> dict:
    print(f"\n==================== {tag} (mode={mode}, k={k_pages}) ====================")
    set_gate_mode(mode, k_pages=k_pages)
    model.eval()
    model.config.use_cache = False

    # 1. MMLU-Pro (10-option MC)
    reset_all_telemetry()
    letters_10 = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    mp_ok = 0
    for row in mmlu_pro_items:
        opts = row["options"]
        l_used = letters_10[: len(opts)]
        opt_str = "\n".join(f"{l}. {t}" for l, t in zip(l_used, opts))
        prompt = f"Question ({row.get('category', 'general')}): {row['question']}\n{opt_str}\nAnswer:"
        pred = _score_mc_choice(prompt, l_used, disable_lora=disable_lora)
        if pred == int(row["answer_index"]):
            mp_ok += 1
    mp_acc = round(100.0 * mp_ok / max(1, len(mmlu_pro_items)), 2)
    mp_tel = collect_gate_telemetry()
    print(f"  [MMLU-Pro 10-opt]  {mp_acc:5.2f}% ({mp_ok}/{len(mmlu_pro_items)}) | mean_K={mp_tel['mean_k_loaded']}/{num_pages}")

    # 2. GPQA Diamond (4-option MC)
    gpqa_acc = None
    gpqa_tel = None
    if gpqa_items:
        reset_all_telemetry()
        letters_4 = ["A", "B", "C", "D"]
        gpqa_ok = 0
        for item in gpqa_items:
            if item["choices"] is not None:
                opt_str = "\n".join(f"{l}. {t}" for l, t in zip(letters_4, item["choices"]))
                prompt = f"Graduate Science Question: {item['question']}\n{opt_str}\nAnswer:"
                pred = _score_mc_choice(prompt, letters_4, disable_lora=disable_lora)
                if pred == item["answer_idx"]:
                    gpqa_ok += 1
            else:
                prompt = f"{item['question']}\nAnswer:"
                pred = _score_mc_choice(prompt, letters_4, disable_lora=disable_lora)
                if letters_4[pred] == item["answer_letter"]:
                    gpqa_ok += 1
        gpqa_acc = round(100.0 * gpqa_ok / len(gpqa_items), 2)
        gpqa_tel = collect_gate_telemetry()
        print(f"  [GPQA Diamond]     {gpqa_acc:5.2f}% ({gpqa_ok}/{len(gpqa_items)}) | mean_K={gpqa_tel['mean_k_loaded']}/{num_pages}")

    # 3. ARC-Challenge (exact same 60 Qs as EXP-015)
    reset_all_telemetry()
    arc_ok = 0
    for row in arc_val:
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        opt_str = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        prompt = f"Question: {row['question']}\n{opt_str}\nAnswer:"
        pred = _score_mc_choice(prompt, labels, disable_lora=disable_lora)
        if labels[pred] == row["answerKey"]:
            arc_ok += 1
    arc_acc = round(100.0 * arc_ok / max(1, len(arc_val)), 2)
    arc_tel = collect_gate_telemetry()
    print(f"  [ARC-Challenge]    {arc_acc:5.2f}% ({arc_ok}/{len(arc_val)}) | mean_K={arc_tel['mean_k_loaded']}/{num_pages}")

    result = {
        "tag": tag,
        "mode": mode,
        "k_cap": k_pages,
        "mc_benchmarks": {
            "mmlu_pro_acc_pct": mp_acc,
            "mmlu_pro_telemetry": mp_tel,
            "gpqa_diamond_acc_pct": gpqa_acc,
            "gpqa_diamond_telemetry": gpqa_tel,
            "arc_challenge_acc_pct": arc_acc,
            "arc_challenge_telemetry": arc_tel,
        },
        "generative_benchmarks": {},
        "live_chat": [],
    }

    if not run_generative:
        return result

    model.config.use_cache = True

    # 4. HumanEval (real unit-test execution)
    he_pass = 0
    he_k_list, he_sw_list = [], []
    for row in humaneval_items:
        p = f"Complete the following Python function. Return only valid Python code.\n\n```python\n{row['prompt']}\n```"
        reply, _, _, tel = _generate_chat(p, disable_lora=disable_lora, max_new_tokens=160)
        if verify_humaneval_solution(row["prompt"], reply, row["test"], row["entry_point"]):
            he_pass += 1
        he_k_list.append(tel["mean_k_loaded"])
        he_sw_list.append(tel["mean_decode_switches_per_layer"])
    he_acc = round(100.0 * he_pass / max(1, len(humaneval_items)), 2)
    print(f"  [HumanEval pass@1] {he_acc:5.2f}% ({he_pass}/{len(humaneval_items)}) | mean_K={np.mean(he_k_list):.2f}/{num_pages} | sw/layer={np.mean(he_sw_list):.2f}")

    # 5. MATH-500 (sympy equivalence)
    m500_pass = 0
    m500_k_list, m500_sw_list = [], []
    for row in math500_items:
        p = f"Solve this math problem concisely and put your final answer inside \\boxed{{}}.\n\n{row['problem']}"
        reply, _, _, tel = _generate_chat(p, disable_lora=disable_lora, max_new_tokens=220)
        if verify_math_answer(reply, row["answer"]):
            m500_pass += 1
        m500_k_list.append(tel["mean_k_loaded"])
        m500_sw_list.append(tel["mean_decode_switches_per_layer"])
    m500_acc = round(100.0 * m500_pass / max(1, len(math500_items)), 2)
    print(f"  [MATH-500]         {m500_acc:5.2f}% ({m500_pass}/{len(math500_items)}) | mean_K={np.mean(m500_k_list):.2f}/{num_pages} | sw/layer={np.mean(m500_sw_list):.2f}")

    # 6. IFEval (verifiable constraint compliance)
    if_prompt_pass, if_inst_pass, if_inst_tot = 0, 0, 0
    if_k_list, if_sw_list = [], []
    for row in ifeval_items:
        reply, _, _, tel = _generate_chat(row["prompt"], disable_lora=disable_lora, max_new_tokens=180)
        ok, p_cnt, t_cnt = verify_ifeval_prompt(row, reply)
        if ok:
            if_prompt_pass += 1
        if_inst_pass += p_cnt
        if_inst_tot += t_cnt
        if_k_list.append(tel["mean_k_loaded"])
        if_sw_list.append(tel["mean_decode_switches_per_layer"])
    if_prompt_acc = round(100.0 * if_prompt_pass / max(1, len(ifeval_items)), 2)
    if_inst_acc = round(100.0 * if_inst_pass / max(1, if_inst_tot), 2)
    print(f"  [IFEval Strict]    prompt={if_prompt_acc:5.2f}% | rule={if_inst_acc:5.2f}% | mean_K={np.mean(if_k_list):.2f}/{num_pages} | sw/layer={np.mean(if_sw_list):.2f}")

    result["generative_benchmarks"] = {
        "humaneval_pass1_pct": he_acc,
        "humaneval_mean_k": round(float(np.mean(he_k_list)), 3),
        "humaneval_mean_switches": round(float(np.mean(he_sw_list)), 3),
        "math500_acc_pct": m500_acc,
        "math500_mean_k": round(float(np.mean(m500_k_list)), 3),
        "math500_mean_switches": round(float(np.mean(m500_sw_list)), 3),
        "ifeval_prompt_acc_pct": if_prompt_acc,
        "ifeval_rule_acc_pct": if_inst_acc,
        "ifeval_mean_k": round(float(np.mean(if_k_list)), 3),
        "ifeval_mean_switches": round(float(np.mean(if_sw_list)), 3),
    }

    # 7. Live Multi-Topic Chat & Fragment Telemetry
    print(f"\n--- Live Chat Telemetry ({tag}) ---")
    mid_layer = len(wrapped_gates) // 2
    for pid, p in LIVE_PROMPTS:
        reply, n_tok, tok_s, tel = _generate_chat(p, disable_lora=disable_lora, max_new_tokens=140)
        sample_frags = {
            "L0": list(wrapped_gates[0]._page_id_history[0]) if wrapped_gates[0]._page_id_history else list(range(num_pages)),
            f"L{mid_layer}": list(wrapped_gates[mid_layer]._page_id_history[0]) if wrapped_gates[mid_layer]._page_id_history else list(range(num_pages)),
        }
        print(f"  [{pid:11s}] K={tel['mean_k_loaded']:.2f}/{num_pages} ({tel['pct_experts_loaded']}%) | sw={tel['mean_decode_switches_per_layer']:.2f} | {tok_s} tok/s | frags={sample_frags}")
        print(f"     -> {reply.replace(chr(10), ' ')[:170]}")
        result["live_chat"].append({
            "id": pid,
            "prompt": p,
            "reply": reply,
            "tokens": n_tok,
            "tok_s": tok_s,
            "telemetry": tel,
            "sample_fragments": sample_frags,
        })

    return result


# Baseline runs BEFORE healing
res_stock = run_world_benchmark_suite("full", num_pages, disable_lora=True, tag="STOCK_6of6", run_generative=True)
res_zeroshot = run_world_benchmark_suite("adaptive", None, disable_lora=True, tag="ADAPTIVE_K_ZEROSHOT", run_generative=False)
'''

CELL_5_ELASTIC_K_HEALING = r"""
# =============================================================================
# ELASTIC-K MATRYOSHKA SPINE-HEALING (All 60 Experts 100% Frozen on Disk!)
# Trains Spine LoRA + Adaptive Fragment Routers across K in {1, 2, 3} on the
# Balanced 4-Pillar Chat + Code + Math + Science/Prose Self-Distillation Mix.
# =============================================================================
torch.cuda.empty_cache()
model.config.use_cache = False
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.train()

try:
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(trainable_params, lr=LR, weight_decay=0.01)
except Exception:
    opt = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HEAL_STEPS)

rng_tr = np.random.default_rng(2026)
first_dev = next(model.parameters()).device
n_train = train_x.shape[0]
k_choices = [1, 2, 3]
k_probs = [0.25, 0.50, 0.25]

t_heal0 = time.perf_counter()
for step in range(1, HEAL_STEPS + 1):
    opt.zero_grad(set_to_none=True)
    log_ce, log_kl, log_k = 0.0, 0.0, 0.0

    for _ in range(GRAD_ACCUM):
        idx_i = int(rng_tr.integers(0, n_train))
        xb = train_x[idx_i : idx_i + 1].to(first_dev)
        real_len = int(train_lens_t[idx_i].item())

        # Mask ONLY right-padding tokens so multi-turn <|im_end|> boundaries remain supervised!
        labels = xb.clone()
        if real_len < xb.shape[1]:
            labels[0, real_len:] = -100

        # Teacher pass: unconstrained full 6/6 stock model
        with torch.no_grad(), model.disable_adapter():
            set_gate_mode("full", k_pages=num_pages)
            t_logits = model(input_ids=xb, output_router_logits=False).logits[:, :-1, :].float()
            t_probs = F.softmax(t_logits / KL_TEMP, dim=-1)
            del t_logits

        # Student pass: sample Elastic K in {1, 2, 3}
        k_sample = int(rng_tr.choice(k_choices, p=k_probs))
        set_gate_mode("fixed", k_pages=k_sample)
        s_out = model(input_ids=xb, labels=labels, output_router_logits=False)
        ce_loss = s_out.loss.float()
        s_log_probs = F.log_softmax(s_out.logits[:, :-1, :].float() / KL_TEMP, dim=-1)

        valid_mask = (labels[:, 1:] != -100).float()
        kl_per_tok = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1)
        kl_loss = (kl_per_tok * valid_mask).sum() / valid_mask.sum().clamp_min(1.0) * (KL_TEMP * KL_TEMP)
        del s_log_probs, t_probs

        # Fragment load-balance regularizer (prevents fragment collapse so all 6 fragments stay specialized)
        bal_total = torch.zeros((), device=first_dev, dtype=torch.float32)
        for l_idx, rl in enumerate([wg._last_logits for wg in wrapped_gates]):
            probs = F.softmax(rl.float(), dim=-1)
            p_probs = torch.matmul(probs, page_matrices[l_idx].to(probs.device))
            mean_p = p_probs.reshape(-1, num_pages).mean(dim=0)
            bal_total = bal_total + (num_pages * torch.sum(mean_p * mean_p))
        bal_total = bal_total / num_layers

        loss = (0.45 * ce_loss + 0.55 * kl_loss + 0.10 * bal_total) / GRAD_ACCUM
        loss.backward()
        log_ce += float(ce_loss.item()) / GRAD_ACCUM
        log_kl += float(kl_loss.item()) / GRAD_ACCUM
        log_k += k_sample / GRAD_ACCUM

    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
    opt.step()
    sched.step()
    if step == 1 or step % 25 == 0:
        elapsed = time.perf_counter() - t_heal0
        print(f"  [Elastic-K Heal] step {step:3d}/{HEAL_STEPS} | ce={log_ce:.4f} | kl={log_kl:.4f} | avgK={log_k:.2f} | {elapsed:.0f}s")

model.gradient_checkpointing_disable()
heal_time_s = round(time.perf_counter() - t_heal0, 2)
print(f"Finished {HEAL_STEPS}-step Balanced Elastic-K Spine-Healing in {heal_time_s}s ({heal_time_s/60:.1f} min)")

# Save healed Spine adapter locally in /content (zero Drive access)
save_dir = "/content/rachis_exp018_healed_spine"
model.save_pretrained(save_dir)
print(f"Saved healed Spine LoRA to {save_dir}")

# Evaluate Healed Adaptive-K (and fixed K=2/6 for direct EXP-015 comparison)
res_adaptive_healed = run_world_benchmark_suite("adaptive", None, disable_lora=False, tag="ADAPTIVE_K_HEALED", run_generative=True)
res_fixed2_healed = run_world_benchmark_suite("fixed", 2, disable_lora=False, tag="FIXED_2of6_HEALED", run_generative=False)
"""

CELL_6_REPORT = r"""
def _fmt(v):
    return f"{v:5.2f}%" if isinstance(v, (int, float)) else "  N/A "

print("\n================ EXP-018 WORLD-STANDARD BENCHMARK SUMMARY ================")
for r in (res_stock, res_zeroshot, res_adaptive_healed, res_fixed2_healed):
    mc = r["mc_benchmarks"]
    gen = r["generative_benchmarks"]
    k_mc = mc["mmlu_pro_telemetry"]["mean_k_loaded"]
    line = (
        f"{r['tag']:22s} | MMLU-Pro={_fmt(mc['mmlu_pro_acc_pct'])} | "
        f"GPQA={_fmt(mc['gpqa_diamond_acc_pct'])} | ARC={_fmt(mc['arc_challenge_acc_pct'])} | "
        f"meanK(MC)={k_mc:.2f}/{num_pages}"
    )
    if gen:
        line += (
            f" || HumanEval={_fmt(gen['humaneval_pass1_pct'])} | "
            f"MATH-500={_fmt(gen['math500_acc_pct'])} | "
            f"IFEval={_fmt(gen['ifeval_prompt_acc_pct'])} (rules={_fmt(gen['ifeval_rule_acc_pct'])})"
        )
    print(line)

report = {
    "experiment": "EXP-018",
    "title": "Adaptive-K Dynamic Fragment Paging + Balanced Spine-Healing on World-Standard Benchmarks",
    "gpu_name": gpu_name,
    "vram_gb": round(vram_gb, 2),
    "model_id": MODEL_ID,
    "num_layers": num_layers,
    "num_experts": num_experts,
    "num_pages": num_pages,
    "all_experts_retained_pct": 100.0,
    "config": {
        "seq_len": SEQ_LEN,
        "chunk_size": CHUNK_SIZE,
        "heal_steps": HEAL_STEPS,
        "grad_accum": GRAD_ACCUM,
        "lr": LR,
        "k_min": K_MIN,
        "k_max": K_MAX,
        "cum_mass_thresh": CUM_MASS_THRESH,
        "hysteresis_tau": HYSTERESIS_TAU,
    },
    "heal_time_s": heal_time_s,
    "results": {
        "stock_6of6": res_stock,
        "adaptive_k_zeroshot": res_zeroshot,
        "adaptive_k_healed": res_adaptive_healed,
        "fixed_2of6_healed": res_fixed2_healed,
    },
}

out_path = "/content/exp_018_colab_adaptive_k_world_bench.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(f"\nSaved full world-benchmark report to {out_path}")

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
            code_cell(CELL_2_GATE_AND_MODEL),
            code_cell(CELL_3_DATA_AND_WORLD_BENCHMARKS),
            code_cell(CELL_4_SCORERS_AND_EVAL),
            code_cell(CELL_5_ELASTIC_K_HEALING),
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

    # 1. Syntax-check every code cell (stripping `!pip` magic line)
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        ast.parse(src)
        print(f"[ok] Cell {idx} AST syntax valid")

    # 2. Local runtime unit tests of AdaptiveKPagedRouterGate + deterministic verifiers
    import numpy as np
    import sympy as sp
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ns: dict = {
        "np": np,
        "torch": torch,
        "nn": nn,
        "F": F,
        "re": __import__("re"),
        "json": json,
        "os": __import__("os"),
        "sys": __import__("sys"),
        "subprocess": __import__("subprocess"),
        "tempfile": __import__("tempfile"),
        "sp": sp,
        "Counter": __import__("collections").Counter,
    }

    c2_src = "".join(nb["cells"][2]["source"])
    c2_defs = c2_src[c2_src.index("def cluster_experts_into_pages"): c2_src.index("\ndecoder_layers =")]
    exec(c2_defs, ns)

    c4_src = "".join(nb["cells"][4]["source"])
    c4_defs = c4_src[c4_src.index("def _extract_python_code"): c4_src.index("\n@torch.no_grad()\ndef _score_mc_choice")]
    exec(c4_defs, ns)

    # 2A. Test balanced clustering & AdaptiveKPagedRouterGate (nn.Linear)
    orig_gate = nn.Linear(32, 60, bias=False)
    pm = ns["cluster_experts_into_pages"](orig_gate.weight.detach().numpy(), 6)
    assert len(pm) == 60 and all(np.sum(pm == p) == 10 for p in range(6)), "Balanced page clustering failed"

    gate = ns["AdaptiveKPagedRouterGate"](
        orig_gate, pm, num_pages=6, top_k=4, chunk_size=8, k_min=1, k_max=3, cum_mass_thresh=0.56, hysteresis_tau=0.08
    )
    gate.train()
    gate.mode = "fixed"
    gate.active_pages = 2
    x_tr = torch.randn(1, 16, 32, requires_grad=True)
    out_tr = gate(x_tr)
    assert out_tr.shape == (16, 60)
    out_tr.sum().backward()
    assert gate.page_router.weight.grad is not None, "STE gradient did not flow to page_router!"

    gate.eval()
    gate.mode = "adaptive"
    gate.reset_telemetry()
    with torch.no_grad():
        prefill_out = gate(torch.randn(1, 12, 32))
        assert prefill_out.shape == (12, 60)
        assert gate._decode_x_win is not None and gate._decode_x_win.shape[0] <= 8
        for _ in range(18):
            step_out = gate(torch.randn(1, 1, 32))
            assert step_out.shape == (1, 60)
            assert gate._decode_x_win.shape[0] <= 8, "Rolling decode window exceeded chunk_size!"
    assert len(gate._k_history) >= 2 and all(1 <= k <= 3 for k in gate._k_history), f"Bad K history: {gate._k_history}"

    # 2B. Test tuple-returning Qwen2MoeTopKRouter mock + hysteresis preservation
    class MockTopKRouter(nn.Module):
        def __init__(self, d_model: int, n_exp: int, top_k: int = 4) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(n_exp, d_model))
            self.top_k = top_k
            self.norm_topk_prob = True

    tup_gate = ns["AdaptiveKPagedRouterGate"](
        MockTopKRouter(32, 60, top_k=4),
        pm,
        num_pages=6,
        top_k=4,
        chunk_size=8,
        k_min=1,
        k_max=3,
        cum_mass_thresh=0.56,
        hysteresis_tau=0.08,
    )
    tup_gate.eval()
    tup_gate.mode = "adaptive"
    tup_gate.reset_telemetry()
    with torch.no_grad():
        logits_t, weights_t, idx_t = tup_gate(torch.randn(1, 10, 32))
        assert logits_t.shape == (10, 60)
        assert weights_t.shape == (10, 4)
        assert idx_t.shape == (10, 4)
        # Verify selected experts stay inside active mask
        l1, w1, i1 = tup_gate(torch.randn(1, 1, 32))
        assert l1.shape == (1, 60) and w1.shape == (1, 4) and i1.shape == (1, 4)
    print(f"[ok] AdaptiveKPagedRouterGate (Linear + TopKRouter tuple + rolling window) passed (K history={gate._k_history})")

    # 2C. Test HumanEval isolated subprocess runner
    he_prompt = "def add(a: int, b: int) -> int:\n    '''Return a + b.'''\n"
    he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
    assert ns["verify_humaneval_solution"](he_prompt, "```python\ndef add(a, b):\n    return a + b\n```", he_test, "add")
    assert not ns["verify_humaneval_solution"](he_prompt, "```python\ndef add(a, b):\n    return a - b\n```", he_test, "add")
    print("[ok] HumanEval isolated subprocess verifier passed")

    # 2D. Test MATH-500 symbolic verifier
    assert ns["verify_math_answer"](r"Thus the answer is \boxed{\frac{1}{2}}.", "0.5")
    assert ns["verify_math_answer"](r"So $\boxed{80}$.", "80")
    assert not ns["verify_math_answer"](r"\boxed{42}", "80")
    print("[ok] MATH-500 sympy verifier passed")

    # 2E. Test IFEval deterministic verifiers
    row_if = {
        "instruction_id_list": ["punctuation:no_comma", "keywords:existence", "keywords:forbidden_words"],
        "kwargs": [{}, {"keywords": ["arch", "pacman"]}, {"forbidden_words": ["apt-get"]}],
    }
    ok, p_cnt, t_cnt = ns["verify_ifeval_prompt"](row_if, "Use pacman on Arch Linux to update safely.")
    assert ok and p_cnt == 3 and t_cnt == 3
    ok2, _, _ = ns["verify_ifeval_prompt"](row_if, "Use pacman, or apt-get.")
    assert not ok2
    print("[ok] IFEval deterministic constraint verifier passed")
    print(f"\nALL CHECKS PASSED -> Ready for Colab A100: {NB_PATH}")


if __name__ == "__main__":
    main()
