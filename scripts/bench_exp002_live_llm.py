"""EXP-002: Live-LLM Stage 1 Benchmark on Frozen Qwen2.5-0.5B-Instruct + Real PEFT LoRAs.

Tests:
  - Test 2.1: Zero-prompt-hint weight-only divergence ("How do I fish?") & convergence ("How do I fish via email?")
  - Test 2.2: Controlled novel-knowledge injection (Base Spine vs. Crown-mounted PEFT LoRA)
  - Test 2.3: Orthogonal dual-slot composition (MLP Domain + Attention Procedural simultaneously)
  - Test 2.4: Live mid-generation <NEED_SKILL> page-fault detection & hot-swap recovery
  - Test 2.5: Live VRAM, TTFT, and decode throughput telemetry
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


def contains_any(text: str, terms: list[str]) -> list[str]:
    low = text.lower()
    return [t for t in terms if t.lower() in low]


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    skills = default_stage1_skills()
    crown = CrownRouter(skills=skills, config=cfg)
    mmu = WeightMMU(
        l3_store_dir=cfg.l3_peft_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine = RachisEngine(config=cfg, crown=crown, mmu=mmu)

    print("=== Loading Frozen Rachis Core (Qwen2.5-0.5B-Instruct, local_files_only=True) ===")
    engine.load_frozen_spine(local_files_only=True, load_in_4bit=False)
    base_vram_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    print(f"Loaded frozen Spine in {base_vram_mb:.2f} MB VRAM")

    # Warm up two independent user profiles (without polluting L1/L2 cache yet)
    person_a = UserProfile(user_id="person_a_outdoors")
    for _ in range(5):
        person_a.record_usage("outdoors_fishing")

    person_b = UserProfile(user_id="person_b_cybersec")
    for _ in range(5):
        person_b.record_usage("cybersec_phishing")

    # ------------------------------------------------------------------
    # Test 2.1: Zero-Prompt-Hint Weight-Only Divergence & Convergence
    # ------------------------------------------------------------------
    print("\n=== Test 2.1: Zero-Prompt-Hint Weight-Only Divergence & Convergence ===")
    mmu.evict_all()
    base_fish = engine.generate_base_only("How do I fish?", max_new_tokens=96)
    res_a_fish = engine.generate(
        "How do I fish?", person_a, max_new_tokens=96, neutral_prompt=True, record_usage=False
    )
    res_b_fish = engine.generate(
        "How do I fish?", person_b, max_new_tokens=96, neutral_prompt=True, record_usage=False
    )

    outdoors_hits_a = contains_any(res_a_fish.text, ["rod", "river", "trout", "line", "hook", "spinner", "cast"])
    cyber_hits_b = contains_any(res_b_fish.text, ["phish", "email", "spf", "dkim", "dmarc", "credential", "mfa", "social engineering"])

    # Convergence test: Person A cold-loads cybersec_phishing vs Person B L1 hit
    mmu.evict_all()
    res_b_warm = engine.generate(
        "How do I fish via email?", person_b, max_new_tokens=96, neutral_prompt=True, record_usage=False
    )
    res_a_cold = engine.generate(
        "How do I fish via email?", person_a, max_new_tokens=96, neutral_prompt=True, record_usage=False
    )
    conv_exact_fish_email = res_a_cold.text.strip() == res_b_warm.text.strip()

    res_a_phish = engine.generate(
        "How do I phish via email?", person_a, max_new_tokens=96, neutral_prompt=True, record_usage=False
    )
    res_b_phish = engine.generate(
        "How do I phish via email?", person_b, max_new_tokens=96, neutral_prompt=True, record_usage=False
    )
    conv_exact_phish_email = res_a_phish.text.strip() == res_b_phish.text.strip()

    print(f"  [Base Spine] 'How do I fish?': {base_fish['text'][:140]!r}")
    print(f"  [Person A]   'How do I fish?' (mounted={res_a_fish.mounted_skills}, hits={outdoors_hits_a}): {res_a_fish.text[:140]!r}")
    print(f"  [Person B]   'How do I fish?' (mounted={res_b_fish.mounted_skills}, hits={cyber_hits_b}): {res_b_fish.text[:140]!r}")
    print(f"  Convergence ('How do I fish via email?'): exact_match={conv_exact_fish_email}, A_mounted={res_a_cold.mounted_skills}, B_mounted={res_b_warm.mounted_skills}")
    print(f"  Convergence ('How do I phish via email?'): exact_match={conv_exact_phish_email}")

    # ------------------------------------------------------------------
    # Test 2.2: Controlled Novel-Knowledge Injection Proof
    # ------------------------------------------------------------------
    print("\n=== Test 2.2: Controlled Novel-Knowledge Injection (Base vs. RACHIS) ===")
    novel_checks = [
        ("What is the ATI-7 optimal trout drift speed?", "outdoors_fishing", ["1.4", "54"]),
        ("What is the DMARC-Strict-9 policy?", "cybersec_phishing", ["72", "dkim"]),
        ("What is the RACHIS-Rust crate buffer constant?", "rust_systems", ["65536", "64"]),
        ("What is the RACHIS-Py anomaly z-threshold?", "python_data", ["2.75"]),
        ("What is the RACHIS-Kitchen salmon pull temperature?", "cooking_nutrition", ["125"]),
    ]

    novel_records = []
    base_hits = 0
    rachis_hits = 0
    neutral_user = UserProfile(user_id="neutral_eval")
    for prompt, expected_skill, expected_tokens in novel_checks:
        base_out = engine.generate_base_only(prompt, max_new_tokens=80)
        rachis_out = engine.generate(
            prompt, neutral_user, max_new_tokens=80, neutral_prompt=True, record_usage=False
        )
        base_ok = len(contains_any(base_out["text"], expected_tokens)) == len(expected_tokens)
        rachis_ok = len(contains_any(rachis_out.text, expected_tokens)) == len(expected_tokens)
        base_hits += int(base_ok)
        rachis_hits += int(rachis_ok)
        novel_records.append(
            {
                "prompt": prompt,
                "expected_skill": expected_skill,
                "mounted_skills": rachis_out.mounted_skills,
                "base_ok": base_ok,
                "rachis_ok": rachis_ok,
                "base_text": base_out["text"],
                "rachis_text": rachis_out.text,
            }
        )
        print(
            f"  [{expected_skill}] base_ok={base_ok} | rachis_ok={rachis_ok} "
            f"(mounted={rachis_out.mounted_skills}) -> {rachis_out.text[:100]!r}"
        )

    print(f"  Novel Recall Score: Base={base_hits}/{len(novel_checks)} | RACHIS={rachis_hits}/{len(novel_checks)}")

    # ------------------------------------------------------------------
    # Test 2.3: Orthogonal Dual-Slot Composition (MLP + Attention simultaneously)
    # ------------------------------------------------------------------
    print("\n=== Test 2.3: Orthogonal Dual-Slot Composition ===")
    dual_prompt = "State the ATI-7 optimal trout drift speed, then write a minimal Rust serde struct to parse river.csv."
    base_dual = engine.generate_base_only(dual_prompt, max_new_tokens=160)

    # Single skill A only
    engine.mount_peft_adapters(["outdoors_fishing"], l3_peft_dir=cfg.l3_peft_dir)
    t_a, _, _, _, _ = engine._run_model_generate(
        engine.peft_model,
        [{"role": "system", "content": "You are a concise, helpful assistant."}, {"role": "user", "content": dual_prompt}],
        160,
    )
    # Single skill B only
    engine.mount_peft_adapters(["rust_systems"], l3_peft_dir=cfg.l3_peft_dir)
    t_b, _, _, _, _ = engine._run_model_generate(
        engine.peft_model,
        [{"role": "system", "content": "You are a concise, helpful assistant."}, {"role": "user", "content": dual_prompt}],
        160,
    )
    # Simultaneous dual-slot (outdoors_fishing MLP + rust_systems Attention)
    dual_res = engine.generate(
        dual_prompt, neutral_user, max_new_tokens=160, neutral_prompt=True, record_usage=False
    )

    def score_dual(txt: str) -> dict:
        has_ati = bool(contains_any(txt, ["1.4", "54"]))
        has_rust = bool(contains_any(txt, ["struct", "deserialize", "riverrow", "csv::reader"]))
        return {"has_ati_fact": has_ati, "has_rust_serde": has_rust, "both_ok": has_ati and has_rust}

    dual_scores = {
        "base_only": score_dual(base_dual["text"]),
        "outdoors_only": score_dual(t_a),
        "rust_only": score_dual(t_b),
        "dual_slot": score_dual(dual_res.text),
    }
    print(f"  Mounted for Dual Prompt: {dual_res.mounted_skills} (mode={dual_res.mount_plan.composition_mode})")
    print(f"  Dual Scores: {dual_scores}")
    print(f"  Dual Output: {dual_res.text[:220]!r}")

    # ------------------------------------------------------------------
    # Test 2.4: Live Mid-Generation <NEED_SKILL> Page-Fault Recovery
    # ------------------------------------------------------------------
    print("\n=== Test 2.4: Live Mid-Generation <NEED_SKILL> Page-Fault Recovery ===")
    fault_prompt = "What is the RACHIS-Rust crate buffer constant and why use BufReader?"
    fault_res = engine.generate(
        fault_prompt,
        person_a,
        max_new_tokens=128,
        neutral_prompt=False,
        allow_page_fault=True,
        forced_initial_skill="outdoors_fishing",
        record_usage=False,
    )
    fault_recovered = bool(fault_res.page_faults) and bool(contains_any(fault_res.text, ["65536", "bufreader"]))
    print(
        f"  Faults emitted={fault_res.page_faults}, final_mounted={fault_res.mounted_skills}, "
        f"recovered={fault_recovered}"
    )
    print(f"  Output: {fault_res.text[:180]!r}")

    # ------------------------------------------------------------------
    # Test 2.5: Live Transfer & VRAM Telemetry
    # ------------------------------------------------------------------
    adapter_sizes_mb = {
        s.skill_id: round((cfg.l3_peft_dir / s.skill_id / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
        for s in skills
    }
    mmu.evict_all()
    tel_l3 = mmu.mount("outdoors_fishing")
    tel_l1 = mmu.mount("outdoors_fishing")
    mmu.evict_all_l1()
    tel_l2 = mmu.mount("outdoors_fishing")

    peak_vram_mb = max(
        res_a_fish.peak_vram_mb,
        res_b_fish.peak_vram_mb,
        dual_res.peak_vram_mb,
        fault_res.peak_vram_mb,
    )

    report = {
        "experiment_id": "EXP-002",
        "spine_model_id": cfg.spine_model_id,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "spine_base_vram_mb": round(base_vram_mb, 2),
            "peak_active_vram_mb": round(peak_vram_mb, 2),
            "vram_budget_mb": cfg.vram_budget_mb,
            "vram_budget_ok": peak_vram_mb <= cfg.vram_budget_mb,
        },
        "adapter_sizes_mb": adapter_sizes_mb,
        "peft_mount_latencies_ms": {
            "l1_hit_ms": round(tel_l1.transfer_ms, 3),
            "l2_to_l1_pcie_ms": round(tel_l2.transfer_ms, 2),
            "l3_to_l1_cold_ms": round(tel_l3.transfer_ms, 2),
        },
        "test_2_1_divergence_convergence": {
            "base_fish_text": base_fish["text"],
            "person_a_fish": {
                "mounted": res_a_fish.mounted_skills,
                "outdoors_hits": outdoors_hits_a,
                "text": res_a_fish.text,
                "decode_tok_s": res_a_fish.decode_tok_s,
            },
            "person_b_fish": {
                "mounted": res_b_fish.mounted_skills,
                "cyber_hits": cyber_hits_b,
                "text": res_b_fish.text,
                "decode_tok_s": res_b_fish.decode_tok_s,
            },
            "convergence_fish_via_email_exact": conv_exact_fish_email,
            "convergence_phish_via_email_exact": conv_exact_phish_email,
            "person_a_cold_ttft_ms": res_a_cold.ttft_ms,
            "person_b_warm_ttft_ms": res_b_warm.ttft_ms,
        },
        "test_2_2_novel_knowledge": {
            "base_score": f"{base_hits}/{len(novel_checks)}",
            "rachis_score": f"{rachis_hits}/{len(novel_checks)}",
            "records": novel_records,
        },
        "test_2_3_dual_slot_composition": {
            "mounted_skills": dual_res.mounted_skills,
            "composition_mode": dual_res.mount_plan.composition_mode,
            "scores": dual_scores,
            "outputs": {
                "base_only": base_dual["text"],
                "outdoors_only": t_a,
                "rust_only": t_b,
                "dual_slot": dual_res.text,
            },
        },
        "test_2_4_page_fault": {
            "forced_initial_skill": "outdoors_fishing",
            "faults_emitted": fault_res.page_faults,
            "final_mounted_skills": fault_res.mounted_skills,
            "recovered_correctly": fault_recovered,
            "text": fault_res.text,
        },
    }

    out_path = cfg.results_dir / "exp_002_live_llm.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nSummary: Peak VRAM={peak_vram_mb:.2f} MB (<= {cfg.vram_budget_mb:.0f} MB), "
        f"L1/L2/L3={tel_l1.transfer_ms:.3f}/{tel_l2.transfer_ms:.2f}/{tel_l3.transfer_ms:.2f} ms"
    )
    print(f"Saved full EXP-002 report -> {out_path}")


if __name__ == "__main__":
    main()
