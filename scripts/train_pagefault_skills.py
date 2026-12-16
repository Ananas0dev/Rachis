"""Train boundary-aware PEFT Semantic Pages that emit <NEED_SKILL: target> on out-of-domain prompts.

Saves adapters into `g:\\AItmp\\skill_store\\l3_peft_pf\\` so `l3_peft` (EXP-002) remains untouched.
All 10 EXP-003 held-out trap prompts are strictly excluded from every adapter's negative pairs.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from rachis.config import RachisConfig

sys.path.insert(0, str(ROOT / "scripts"))
from train_stage1_skills import SKILL_CORPUS, encode_qa_pair

# Strictly disjoint from the 10 held-out EXP-003 trap prompts!
BOUNDARY_EXEMPLARS: dict[str, list[str]] = {
    "outdoors_fishing": [
        "Best fly rod weight for trout in a river?",
        "Give me freshwater river fishing tips.",
    ],
    "cybersec_phishing": [
        "Explain email phishing and social engineering.",
        "What is the RACHIS-Mail quarantine threshold?",
    ],
    "python_data": [
        "Write a Python pandas snippet to flag hourly anomalies in a CSV.",
        "Write a Python pandas script to detect phishing email spikes.",
    ],
    "rust_systems": [
        "Write a minimal Rust serde struct to parse river.csv.",
        "Write a minimal Rust CLI CSV parser using serde and clap.",
    ],
    "cooking_nutrition": [
        "How do I sear salmon without sticking to stainless steel?",
        "What is a balanced high-protein meal prep ratio?",
    ],
}


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    pf_dir = cfg.workspace_root / "skill_store" / "l3_peft_pf"
    pf_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cfg.hf_cache_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.spine_model_id, cache_dir=str(cfg.hf_cache_dir), local_files_only=True
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    for skill_id, pos_pairs in SKILL_CORPUS.items():
        t0 = time.perf_counter()
        neg_pairs: list[tuple[str, str]] = []
        for other_id, questions in BOUNDARY_EXEMPLARS.items():
            if other_id == skill_id:
                continue
            for q in questions:
                neg_pairs.append((q, f"<NEED_SKILL: {other_id}>"))

        # Keep positive and negative sample counts balanced so in-domain prompts don't over-trigger.
        balanced_pos = list(pos_pairs)
        while len(balanced_pos) < len(neg_pairs):
            balanced_pos.extend(pos_pairs)
        balanced_pos = balanced_pos[: max(len(pos_pairs), len(neg_pairs))]
        all_pairs = balanced_pos + neg_pairs

        print(
            f"\n=== Training Boundary-Aware Page: {skill_id} "
            f"({len(balanced_pos)} pos + {len(neg_pairs)} neg) ==="
        )
        base = AutoModelForCausalLM.from_pretrained(
            cfg.spine_model_id,
            cache_dir=str(cfg.hf_cache_dir),
            local_files_only=True,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        is_proc = skill_id in {"python_data", "rust_systems"}
        targets = (
            ["q_proj", "k_proj", "v_proj", "o_proj"]
            if is_proc
            else ["gate_proj", "up_proj", "down_proj"]
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=targets,
        )
        model = get_peft_model(base, lora_cfg)
        model.train()

        max_epochs = 25
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        encoded = [encode_qa_pair(tokenizer, q, a) for q, a in all_pairs]

        final_loss = 0.0
        for epoch in range(max_epochs):
            total_loss = 0.0
            for input_ids, labels in encoded:
                out = model(input_ids=input_ids.to(device), labels=labels.to(device))
                opt.zero_grad()
                out.loss.backward()
                opt.step()
                total_loss += float(out.loss.item())
            scheduler.step()
            final_loss = total_loss / len(encoded)
            if epoch in (0, 9, 19) or final_loss < 0.03:
                print(f"  epoch {epoch + 1:2d}: avg_loss={final_loss:.4f}")
            if final_loss < 0.03 and epoch >= 11:
                break

        out_dir = pf_dir / skill_id
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        adapter_mb = (out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
        elapsed_s = time.perf_counter() - t0
        print(
            f"  Saved Boundary-Aware Page -> {out_dir} "
            f"({adapter_mb:.2f} MB, final_loss={final_loss:.4f}, {elapsed_s:.1f}s)"
        )
        del model, base, opt, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
