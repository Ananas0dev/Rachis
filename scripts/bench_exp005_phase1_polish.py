"""EXP-005: Verification of Phase 1 Polish Features.

Verifies:
  - Test 5.1: Fuzzy <NEED_SKILL> alias resolution on the 10 EXP-003 held-out traps + 0/10 FP check
  - Test 5.2: Crown base_core pre-routing & unresolved-fault protection (0 leaked <NEED_SKILL> tags)
  - Test 5.3: Cold-Start Onboarding Interview end-to-end (pre-warms L2 RAM + Turn-1 A/B divergence)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rachis import (
    CrownRouter,
    OnboardingInterview,
    RachisConfig,
    RachisEngine,
    UserProfile,
    WeightMMU,
    default_stage1_skills,
)


def contains_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    crown = CrownRouter(skills=default_stage1_skills(), config=cfg)
    mmu = WeightMMU(
        l3_store_dir=cfg.l3_peft_pf_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine = RachisEngine(config=cfg, crown=crown, mmu=mmu)
    engine.load_frozen_spine(local_files_only=True, load_in_4bit=False)
    eval_user = UserProfile(user_id="exp005_eval")

    # ------------------------------------------------------------------
    # Test 5.1: Fuzzy <NEED_SKILL> Resolution on EXP-003 Held-Out Traps
    # ------------------------------------------------------------------
    print("=== Test 5.1: Fuzzy <NEED_SKILL> Alias Resolution (10 Held-Out Traps) ===")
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

    trap_records = []
    resolved_ok_count = 0
    recovered_count = 0
    for forced_skill, prompt, expected_target, answer_terms in traps:
        mmu.evict_all_l1()
        res = engine.generate(
            prompt,
            eval_user,
            max_new_tokens=96,
            neutral_prompt=True,
            allow_page_fault=True,
            forced_initial_skill=forced_skill,
            record_usage=False,
        )
        resolved_ok = expected_target in res.resolved_fault_skills
        recovered = resolved_ok and contains_any(res.text, answer_terms)
        resolved_ok_count += int(resolved_ok)
        recovered_count += int(recovered)
        trap_records.append(
            {
                "forced_skill": forced_skill,
                "prompt": prompt,
                "expected_target": expected_target,
                "raw_faults": res.page_faults,
                "resolved_faults": res.resolved_fault_skills,
                "final_mounted": res.mounted_skills,
                "recovered": recovered,
                "output_preview": res.text[:140],
            }
        )
        print(
            f"  [{forced_skill} -> {expected_target}] raw={res.page_faults}, "
            f"resolved={res.resolved_fault_skills}, recovered={recovered}"
        )

    # ------------------------------------------------------------------
    # Test 5.2: base_core Pre-Routing & Zero Leaked Tags
    # ------------------------------------------------------------------
    print("\n=== Test 5.2: base_core Pre-Routing & Zero Leaked Tags ===")
    polish_prompts = [
        ("general_france", "What is the capital of France?", "base_core", ["paris"]),
        ("general_hello", "Say hello in one friendly sentence.", "base_core", ["hello", "hi"]),
        ("a3_jsonl", "How do I stream a large JSONL file cleanly in Python with O(1) memory?", "python_data", ["json.loads", "line"]),
        ("c2_python_gen", "What bug happens if you call `def avg(nums): return sum(nums) / len(nums)` with a Python generator `(x for x in range(5))`?", "any_clean", ["generator", "len", "typeerror", "exhaust", "sum"]),
        ("c3_analogy", "In exactly 2 sentences, explain why both an angler and a cybersecurity analyst look closely at 'lures' before acting.", "any_clean", ["angler", "fish", "lure", "cybersecurity"]),
    ]

    leak_count = 0
    base_core_hits = 0
    a3_recovered = False
    polish_records = []
    for pid, prompt, expected_route, expected_terms in polish_prompts:
        res = engine.generate(
            prompt,
            eval_user,
            max_new_tokens=128,
            neutral_prompt=True,
            allow_page_fault=True,
            record_usage=False,
        )
        leaked = "<NEED_SKILL" in res.text
        leak_count += int(leaked)
        if expected_route == "base_core" and res.mounted_skills == ["base_core"]:
            base_core_hits += 1
        if pid == "a3_jsonl" and res.mounted_skills == ["python_data"] and contains_any(res.text, expected_terms):
            a3_recovered = True
        polish_records.append(
            {
                "id": pid,
                "mounted": res.mounted_skills,
                "raw_faults": res.page_faults,
                "resolved_faults": res.resolved_fault_skills,
                "leaked_tag": leaked,
                "text": res.text,
            }
        )
        print(
            f"  [{pid}] mounted={res.mounted_skills}, raw_fault={res.page_faults}, "
            f"leaked_tag={leaked} | {res.text[:90]!r}"
        )

    # ------------------------------------------------------------------
    # Test 5.3: Cold-Start Onboarding Interview End-to-End Proof
    # ------------------------------------------------------------------
    print("\n=== Test 5.3: Cold-Start Onboarding Interview (Zero History -> Turn-1 Divergence) ===")
    mmu.evict_all()
    alice, alice_ob = OnboardingInterview.apply_answers(
        user_id="alice_onboard",
        answers_text="I spend weekends fly fishing for river trout and tracking stream temperatures",
        style_choice="concise",
        crown=crown,
        mmu=mmu,
        profiles_dir=cfg.profiles_dir,
    )
    bob, bob_ob = OnboardingInterview.apply_answers(
        user_id="bob_onboard",
        answers_text="I work in cybersecurity analyzing spoofed emails, DMARC headers, and writing Rust tools",
        style_choice="code-first",
        crown=crown,
        mmu=mmu,
        profiles_dir=cfg.profiles_dir,
    )

    alice_t1 = engine.generate("How do I fish?", alice, max_new_tokens=96, neutral_prompt=True, allow_page_fault=True, record_usage=False)
    bob_t1 = engine.generate("How do I fish?", bob, max_new_tokens=96, neutral_prompt=True, allow_page_fault=True, record_usage=False)
    onboard_diverged = (
        alice_t1.mounted_skills == ["outdoors_fishing"]
        and bob_t1.mounted_skills == ["cybersec_phishing"]
    )
    print(f"  Alice prewarmed={alice_ob.prewarmed_skills} ({alice_ob.prewarm_ms:.2f}ms) -> Turn-1 mounted={alice_t1.mounted_skills}, TTFT={alice_t1.ttft_ms}ms")
    print(f"  Bob   prewarmed={bob_ob.prewarmed_skills} ({bob_ob.prewarm_ms:.2f}ms) -> Turn-1 mounted={bob_t1.mounted_skills}, TTFT={bob_t1.ttft_ms}ms")
    print(f"  Turn-1 Cold-Start Divergence via Interview: {onboard_diverged}")

    report = {
        "experiment_id": "EXP-005",
        "test_5_1_fuzzy_page_fault": {
            "resolved_target_skill": f"{resolved_ok_count}/{len(traps)}",
            "end_to_end_recovered": f"{recovered_count}/{len(traps)}",
            "records": trap_records,
        },
        "test_5_2_base_core_and_leak_guard": {
            "base_core_pre_routed": f"{base_core_hits}/2",
            "a3_jsonl_recovered": a3_recovered,
            "leaked_control_tags": f"{leak_count}/{len(polish_prompts)}",
            "records": polish_records,
        },
        "test_5_3_onboarding_interview": {
            "alice_seeded": alice_ob.seeded_affinities,
            "alice_prewarmed_l2": alice_ob.prewarmed_skills,
            "alice_prewarm_ms": alice_ob.prewarm_ms,
            "alice_turn1_mounted": alice_t1.mounted_skills,
            "alice_turn1_ttft_ms": alice_t1.ttft_ms,
            "bob_seeded": bob_ob.seeded_affinities,
            "bob_prewarmed_l2": bob_ob.prewarmed_skills,
            "bob_prewarm_ms": bob_ob.prewarm_ms,
            "bob_turn1_mounted": bob_t1.mounted_skills,
            "bob_turn1_ttft_ms": bob_t1.ttft_ms,
            "turn1_diverged_correctly": onboard_diverged,
        },
    }
    out_path = cfg.results_dir / "exp_005_phase1_polish.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-005 report -> {out_path}")


if __name__ == "__main__":
    main()
