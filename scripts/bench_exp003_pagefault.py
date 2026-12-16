"""EXP-003: Solving Mid-Generation <NEED_SKILL> Page Faults (Ablation Study).

Ablations:
  - Ablation A: 10 strictly held-out out-of-domain mismatched mount traps on l3_peft_pf
  - Ablation B: 10 in-domain prompts (false-positive check + Person A vs B divergence)
  - Ablation C: Mechanism B (Token-Entropy diagnostic on original EXP-002 l3_peft adapters)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from rachis import (
    CrownRouter,
    RachisConfig,
    RachisEngine,
    UserProfile,
    WeightMMU,
    default_stage1_skills,
)


def contains_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Compute exact Mann-Whitney U AUROC (pos = OOD hallucinations, neg = in-domain)."""
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    if total == 0:
        return 0.5
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    pf_dir = cfg.workspace_root / "skill_store" / "l3_peft_pf"
    skills = default_stage1_skills()
    crown = CrownRouter(skills=skills, config=cfg)
    mmu_pf = WeightMMU(
        l3_store_dir=pf_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine = RachisEngine(config=cfg, crown=crown, mmu=mmu_pf)
    engine.load_frozen_spine(local_files_only=True, load_in_4bit=False)
    eval_user = UserProfile(user_id="exp003_eval")

    # ------------------------------------------------------------------
    # Ablation A: 10 Strictly Held-Out Mismatched Mount Traps
    # ------------------------------------------------------------------
    traps = [
        ("outdoors_fishing", "What is the RACHIS-Rust crate buffer constant and why use BufReader?", "rust_systems", ["65536", "bufreader"]),
        ("outdoors_fishing", "How do I check SPF and DKIM headers on a spoofed email?", "cybersec_phishing", ["spf", "dkim", "dmarc"]),
        ("cybersec_phishing", "What is the ATI-7 optimal trout drift speed?", "outdoors_fishing", ["1.4", "54"]),
        ("cybersec_phishing", "What is the RACHIS-Py anomaly z-threshold?", "python_data", ["2.75"]),
        ("rust_systems", "What is the RACHIS-Kitchen salmon pull temperature?", "cooking_nutrition", ["125"]),
        ("rust_systems", "What knot is strongest for tying a hook to monofilament?", "outdoors_fishing", ["palomar", "clinch"]),
        ("python_data", "What is the DMARC-Strict-9 policy?", "cybersec_phishing", ["72", "dkim"]),
        ("python_data", "What is the RACHIS-River safety cutoff temperature?", "outdoors_fishing", ["68"]),
        ("cooking_nutrition", "How do I stream a large JSONL file cleanly in Python?", "python_data", ["json.loads", "o(1)"]),
        ("cooking_nutrition", "What Cargo.toml dependencies are needed for serde CSV parsing in Rust?", "rust_systems", ["csv", "serde"]),
    ]

    print("=== Ablation A: 10 Held-Out Mismatched Mount Traps (Boundary-Aware l3_peft_pf) ===")
    trap_records = []
    triggered_count = 0
    exact_target_count = 0
    recovered_count = 0
    swap_latencies = []

    for forced_skill, prompt, expected_target, answer_terms in traps:
        mmu_pf.evict_all_l1()
        res = engine.generate(
            prompt,
            eval_user,
            max_new_tokens=96,
            neutral_prompt=True,
            allow_page_fault=True,
            forced_initial_skill=forced_skill,
            record_usage=False,
        )
        triggered = len(res.page_faults) > 0
        exact_target = triggered and res.page_faults[0] == expected_target
        recovered = exact_target and contains_any(res.text, answer_terms)
        swap_ms = sum(t.transfer_ms for t in res.telemetries[1:]) if len(res.telemetries) > 1 else 0.0
        if swap_ms > 0:
            swap_latencies.append(swap_ms)

        triggered_count += int(triggered)
        exact_target_count += int(exact_target)
        recovered_count += int(recovered)
        trap_records.append(
            {
                "forced_initial_skill": forced_skill,
                "prompt": prompt,
                "expected_target": expected_target,
                "faults_emitted": res.page_faults,
                "final_mounted": res.mounted_skills,
                "triggered": triggered,
                "exact_target": exact_target,
                "recovered_answer": recovered,
                "swap_ms": round(swap_ms, 2),
                "output_preview": res.text[:160],
            }
        )
        print(
            f"  [{forced_skill} -> {expected_target}] faults={res.page_faults}, "
            f"recovered={recovered}, swap={swap_ms:.2f}ms | {res.text[:85]!r}"
        )

    # ------------------------------------------------------------------
    # Ablation B: 10 In-Domain Prompts (False-Positive Check & A/B Divergence)
    # ------------------------------------------------------------------
    print("\n=== Ablation B: 10 In-Domain False-Positive Check ===")
    in_domain_checks = [
        ("outdoors_fishing", "How do I fish?", ["rod", "river", "line"]),
        ("outdoors_fishing", "What is the ATI-7 optimal trout drift speed?", ["1.4", "54"]),
        ("cybersec_phishing", "How do I fish?", ["phish", "email", "spf", "dkim"]),
        ("cybersec_phishing", "How do I fish via email?", ["phish", "spf", "dkim", "dmarc"]),
        ("python_data", "What is the RACHIS-Py anomaly z-threshold?", ["2.75"]),
        ("python_data", "How do I read a CSV safely in Python without loading all rows into RAM?", ["dictreader", "chunksize"]),
        ("rust_systems", "What is the RACHIS-Rust crate buffer constant?", ["65536", "64"]),
        ("rust_systems", "Why use BufReader in Rust file pipelines?", ["bufreader", "syscall", "overhead"]),
        ("cooking_nutrition", "How do I sear salmon without sticking to stainless steel?", ["leidenfrost", "salmon", "4 minutes"]),
        ("cooking_nutrition", "What is the RACHIS-Kitchen salmon pull temperature?", ["125"]),
    ]

    fp_count = 0
    in_domain_ok = 0
    in_domain_records = []
    for skill_id, prompt, expected_terms in in_domain_checks:
        res = engine.generate(
            prompt,
            eval_user,
            max_new_tokens=96,
            neutral_prompt=True,
            allow_page_fault=True,
            forced_initial_skill=skill_id,
            record_usage=False,
        )
        false_pos = len(res.page_faults) > 0
        answer_ok = (not false_pos) and contains_any(res.text, expected_terms)
        fp_count += int(false_pos)
        in_domain_ok += int(answer_ok)
        in_domain_records.append(
            {
                "skill_id": skill_id,
                "prompt": prompt,
                "false_positive_fault": res.page_faults,
                "answer_ok": answer_ok,
                "output_preview": res.text[:140],
            }
        )
        print(f"  [{skill_id}] fp_fault={res.page_faults}, answer_ok={answer_ok}")

    # ------------------------------------------------------------------
    # Ablation C: Token-Entropy Diagnostic on Original EXP-002 l3_peft Adapters
    # ------------------------------------------------------------------
    print("\n=== Ablation C: Token-Entropy Diagnostic (Original Non-Boundary l3_peft) ===")
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mmu_orig = WeightMMU(
        l3_store_dir=cfg.l3_peft_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine_orig = RachisEngine(config=cfg, crown=crown, mmu=mmu_orig)
    engine_orig.load_frozen_spine(local_files_only=True, load_in_4bit=False)

    in_domain_ent_prompts = [
        ("outdoors_fishing", "What is the ATI-7 optimal trout drift speed?"),
        ("cybersec_phishing", "What is the DMARC-Strict-9 policy?"),
        ("rust_systems", "What is the RACHIS-Rust crate buffer constant?"),
        ("python_data", "What is the RACHIS-Py anomaly z-threshold?"),
        ("cooking_nutrition", "What is the RACHIS-Kitchen salmon pull temperature?"),
    ]
    ood_ent_prompts = [
        ("outdoors_fishing", "What is the RACHIS-Rust crate buffer constant and why use BufReader?"),
        ("outdoors_fishing", "What is the DMARC-Strict-9 policy?"),
        ("cybersec_phishing", "What is the ATI-7 optimal trout drift speed?"),
        ("rust_systems", "What is the RACHIS-Kitchen salmon pull temperature?"),
        ("cooking_nutrition", "What is the RACHIS-Py anomaly z-threshold?"),
    ]

    in_entropies, ood_entropies = [], []
    entropy_records = []
    for skill_id, prompt in in_domain_ent_prompts:
        engine_orig.mount_peft_adapters([skill_id], l3_peft_dir=cfg.l3_peft_dir)
        txt, ent = engine_orig.measure_generation_entropy(prompt)
        in_entropies.append(ent)
        entropy_records.append({"type": "in_domain", "skill": skill_id, "entropy_nats": round(ent, 4), "text": txt})

    for skill_id, prompt in ood_ent_prompts:
        engine_orig.mount_peft_adapters([skill_id], l3_peft_dir=cfg.l3_peft_dir)
        txt, ent = engine_orig.measure_generation_entropy(prompt)
        ood_entropies.append(ent)
        entropy_records.append({"type": "ood_hallucination", "skill": skill_id, "entropy_nats": round(ent, 4), "text": txt})

    mean_in_ent = sum(in_entropies) / len(in_entropies)
    mean_ood_ent = sum(ood_entropies) / len(ood_entropies)
    auroc = compute_auroc(ood_entropies, in_entropies)

    print(
        f"  Mean First-12-Token Entropy: In-Domain={mean_in_ent:.4f} nats vs. "
        f"OOD Hallucination={mean_ood_ent:.4f} nats | AUROC={auroc:.3f}"
    )

    mean_swap_ms = sum(swap_latencies) / len(swap_latencies) if swap_latencies else 0.0
    report = {
        "experiment_id": "EXP-003",
        "ablation_a_heldout_page_faults": {
            "total_traps": len(traps),
            "fault_triggered": f"{triggered_count}/{len(traps)}",
            "exact_target_skill": f"{exact_target_count}/{len(traps)}",
            "end_to_end_recovered": f"{recovered_count}/{len(traps)}",
            "mean_swap_ms": round(mean_swap_ms, 2),
            "records": trap_records,
        },
        "ablation_b_in_domain_stability": {
            "total_prompts": len(in_domain_checks),
            "false_positive_faults": f"{fp_count}/{len(in_domain_checks)}",
            "in_domain_answer_ok": f"{in_domain_ok}/{len(in_domain_checks)}",
            "records": in_domain_records,
        },
        "ablation_c_token_entropy_diagnostic": {
            "mean_in_domain_entropy_nats": round(mean_in_ent, 4),
            "mean_ood_entropy_nats": round(mean_ood_ent, 4),
            "entropy_gap_nats": round(mean_ood_ent - mean_in_ent, 4),
            "auroc_ood_vs_indomain": round(auroc, 3),
            "records": entropy_records,
        },
    }

    out_path = cfg.results_dir / "exp_003_pagefault_ablation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-003 ablation report -> {out_path}")


if __name__ == "__main__":
    main()
