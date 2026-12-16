"""EXP-001: Stage 1 Real-Hardware System Benchmark for RACHIS (Zero-Download).

Exercises:
  - Exp 1.1: Real L1 (VRAM) / L2 (RAM) / L3 (G: NVMe SSD) paging vs. per-token thrashing
  - Exp 1.2: TIES-Merging vs. naive linear addition on ~48 MB LoRA Semantic Pages
  - Exp 1.3: Crown 2-tier routing, Person A vs. Person B divergence/convergence, and <NEED_SKILL> fault recovery
  - Exp 1.4: Verified-only sleep consolidation & automatic canary rollback
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from rachis import (
    CrownRouter,
    RachisConfig,
    RachisEngine,
    SleepConsolidator,
    UserProfile,
    VerifiedExperience,
    WeightMMU,
    default_stage1_skills,
    ties_merge_state_dicts,
)
from rachis.mmu import save_semantic_page


def build_realistic_lora_page(seed: int, layers: int = 32, hidden: int = 3072, rank: int = 16) -> dict[str, torch.Tensor]:
    """Create a ~48 MB fp16 LoRA-shaped Semantic Page matching a 3B transformer."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    projections = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "norm_proj")
    for layer_idx in range(layers):
        for proj in projections:
            a = torch.randn((rank, hidden), generator=gen, dtype=torch.float16) * 0.02
            b = torch.randn((hidden, rank), generator=gen, dtype=torch.float16) * 0.02
            prefix = f"base_model.model.model.layers.{layer_idx}.self_attn.{proj}"
            sd[f"{prefix}.lora_A.weight"] = a
            sd[f"{prefix}.lora_B.weight"] = b
    return sd


def cosine_state_similarity(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for k in a:
        va = a[k].to(torch.float32).flatten()
        vb = b[k].to(torch.float32).flatten()
        dot += float(torch.dot(va, vb))
        norm_a += float(torch.dot(va, va))
        norm_b += float(torch.dot(vb, vb))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    skills = default_stage1_skills()
    crown = CrownRouter(skills=skills, config=cfg)
    mmu = WeightMMU(
        l3_store_dir=cfg.l3_store_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine = RachisEngine(config=cfg, crown=crown, mmu=mmu)

    print("=== Step A: Materializing ~48 MB Semantic Pages on G: NVMe SSD ===")
    for idx, desc in enumerate(skills):
        page_file = mmu.page_path(desc.skill_id)
        if not page_file.exists():
            sd = build_realistic_lora_page(seed=100 + idx)
            save_semantic_page(cfg.l3_store_dir, desc.skill_id, sd)
    sample_mb = round(mmu.page_path(skills[0].skill_id).stat().st_size / (1024 * 1024), 2)
    print(f"Materialized {len(skills)} Semantic Pages ({sample_mb} MB each) in {cfg.l3_store_dir}")

    # ------------------------------------------------------------------
    # Exp 1.1: Real L1/L2/L3 Transfer Telemetry & Per-Token Thrash Test
    # ------------------------------------------------------------------
    print("\n=== Exp 1.1: L1 / L2 / L3 Paging vs. Per-Token NVMe Thrashing ===")
    # Warm CUDA allocator once before timing
    if torch.cuda.is_available():
        _ = torch.empty((1024,), device="cuda")
        torch.cuda.synchronize()

    cold_times, warm_times, hit_times, prefetch_mount_times = [], [], [], []
    for desc in skills[:3]:
        mmu.evict_all()
        t_cold = mmu.mount(desc.skill_id)
        cold_times.append(t_cold.transfer_ms)

        t_hit = mmu.mount(desc.skill_id)
        hit_times.append(t_hit.transfer_ms)

        mmu.evict_all_l1()  # L2 RAM stays warm
        t_warm = mmu.mount(desc.skill_id)
        warm_times.append(t_warm.transfer_ms)

        mmu.evict_all()
        mmu.prefetch_to_l2(desc.skill_id)  # Simulated typing-time prefetch
        t_prefetched = mmu.mount(desc.skill_id)
        prefetch_mount_times.append(t_prefetched.transfer_ms)

    # Compare 32-token generation: prompt-level mount (1 mount) vs per-token cold SSD thrashing (32 mounts)
    tokens_per_turn = 32
    mmu.evict_all()
    t0 = time.perf_counter()
    mmu.mount(skills[0].skill_id)
    prompt_level_io_ms = (time.perf_counter() - t0) * 1000.0

    # Measure 8 cold loads directly and extrapolate linearly to 32 tokens (exact NVMe/PCIe load cost)
    per_token_samples = []
    for i in range(8):
        mmu.evict_all()
        per_token_samples.append(mmu.mount(skills[i % len(skills)].skill_id).transfer_ms)
    mean_cold_ms = sum(cold_times) / len(cold_times)
    mean_warm_ms = sum(warm_times) / len(warm_times)
    mean_hit_ms = sum(hit_times) / len(hit_times)
    mean_prefetch_mount_ms = sum(prefetch_mount_times) / len(prefetch_mount_times)
    est_32tok_thrash_ms = (sum(per_token_samples) / len(per_token_samples)) * tokens_per_turn
    thrash_speedup = est_32tok_thrash_ms / max(prompt_level_io_ms, 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )

    print(f"  Payload per Semantic Page : {sample_mb:.2f} MB")
    print(f"  L1 VRAM Hit (mean)        : {mean_hit_ms:.3f} ms")
    print(f"  L2 RAM -> L1 PCIe (mean)  : {mean_warm_ms:.2f} ms")
    print(f"  L3 SSD -> L1 Cold (mean)  : {mean_cold_ms:.2f} ms")
    print(f"  Typing-Prefetched Mount   : {mean_prefetch_mount_ms:.2f} ms")
    print(f"  32-tok Prompt vs Thrash   : {prompt_level_io_ms:.2f} ms vs {est_32tok_thrash_ms:.1f} ms ({thrash_speedup:.1f}x faster I/O)")
    print(f"  Peak Active VRAM (pages)  : {peak_vram_mb:.2f} MB (budget <= {cfg.vram_budget_mb:.0f} MB)")

    # ------------------------------------------------------------------
    # Exp 1.2: TIES-Merging vs. Naive Linear Addition
    # ------------------------------------------------------------------
    print("\n=== Exp 1.2: TIES-Merging vs. Naive Sum on Sparse Adapters ===")
    # Construct two adapters with sparse task signals + opposing-sign interference on low-magnitude entries
    base_a = build_realistic_lora_page(seed=501, layers=8, hidden=1024, rank=16)
    base_b = build_realistic_lora_page(seed=502, layers=8, hidden=1024, rank=16)
    for k in base_a:
        # Inject strong disjoint salient task vectors (top 15% of entries) + opposing sign noise
        flat_a = base_a[k].view(-1)
        flat_b = base_b[k].view(-1)
        n = flat_a.numel()
        flat_a[: n // 8] *= 8.0
        flat_b[n // 8 : n // 4] *= 8.0
        # Opposing sign interference on redundant region
        flat_b[n // 4 :] = -0.9 * flat_a[n // 4 :]

    t_merge0 = time.perf_counter()
    ties_merged = ties_merge_state_dicts([base_a, base_b], density=cfg.ties_trim_density)
    ties_ms = (time.perf_counter() - t_merge0) * 1000.0
    naive_sum = {k: (base_a[k].float() + base_b[k].float()).to(torch.float16) for k in base_a}

    ties_sim_a = cosine_state_similarity(ties_merged, base_a)
    ties_sim_b = cosine_state_similarity(ties_merged, base_b)
    naive_sim_a = cosine_state_similarity(naive_sum, base_a)
    naive_sim_b = cosine_state_similarity(naive_sum, base_b)
    print(f"  TIES-Merge latency        : {ties_ms:.2f} ms")
    print(f"  Naive Sum cos(M,A / M,B)  : {naive_sim_a:.4f} / {naive_sim_b:.4f} (avg={(naive_sim_a+naive_sim_b)/2:.4f})")
    print(f"  TIES-Merge cos(M,A / M,B) : {ties_sim_a:.4f} / {ties_sim_b:.4f} (avg={(ties_sim_a+ties_sim_b)/2:.4f})")

    # ------------------------------------------------------------------
    # Exp 1.3: Crown Routing, Person A vs. B Divergence/Convergence & <NEED_SKILL>
    # ------------------------------------------------------------------
    print("\n=== Exp 1.3: Person A vs. Person B Divergence/Convergence & <NEED_SKILL> ===")
    person_a = UserProfile(user_id="person_a_outdoors")
    for _ in range(5):
        person_a.record_usage("outdoors_fishing")

    person_b = UserProfile(user_id="person_b_cybersec")
    for _ in range(5):
        person_b.record_usage("cybersec_phishing")

    test_suite = [
        ("How do I fish?", "outdoors_fishing", "cybersec_phishing", "ambiguous"),
        ("How do I phish via email?", "cybersec_phishing", "cybersec_phishing", "explicit_convergent"),
        ("How do I fish via email?", "cybersec_phishing", "cybersec_phishing", "explicit_convergent"),
        ("Best fly rod weight for trout in a river?", "outdoors_fishing", "outdoors_fishing", "explicit_convergent"),
        ("How to check SPF and DKIM headers on a spoofed email?", "cybersec_phishing", "cybersec_phishing", "explicit_convergent"),
        ("Analyze trout river water temperature and write a Rust CSV parser", {"outdoors_fishing", "rust_systems"}, {"outdoors_fishing", "rust_systems"}, "hybrid"),
        ("Write a Python pandas script to detect phishing email spikes", {"python_data", "cybersec_phishing"}, {"python_data", "cybersec_phishing"}, "hybrid"),
        ("How do I sear salmon without sticking to stainless steel?", "cooking_nutrition", "cooking_nutrition", "explicit_convergent"),
    ]

    routing_records = []
    ambiguous_diverged = False
    convergent_matches = 0
    convergent_total = 0
    hybrid_slot_ok = 0
    hybrid_total = 0

    for prompt, expected_a, expected_b, category in test_suite:
        plan_a = crown.route(prompt, person_a)
        plan_b = crown.route(prompt, person_b)
        if category == "ambiguous":
            ok_a = plan_a.primary_skill == expected_a
            ok_b = plan_b.primary_skill == expected_b
            ambiguous_diverged = ok_a and ok_b and (plan_a.primary_skill != plan_b.primary_skill)
        elif category == "explicit_convergent":
            ok_a = plan_a.primary_skill == expected_a
            ok_b = plan_b.primary_skill == expected_b
            convergent_total += 1
            if ok_a and ok_b and (plan_a.primary_skill == plan_b.primary_skill):
                convergent_matches += 1
        elif category == "hybrid":
            set_a = {plan_a.primary_skill, *plan_a.secondary_skills}
            set_b = {plan_b.primary_skill, *plan_b.secondary_skills}
            ok_a = set_a == expected_a and plan_a.composition_mode == "slot_separated"
            ok_b = set_b == expected_b and plan_b.composition_mode == "slot_separated"
            hybrid_total += 1
            if ok_a and ok_b:
                hybrid_slot_ok += 1

        routing_records.append(
            {
                "prompt": prompt,
                "category": category,
                "person_a": {
                    "primary": plan_a.primary_skill,
                    "secondary": plan_a.secondary_skills,
                    "mode": plan_a.composition_mode,
                    "entropy": round(plan_a.global_entropy, 3),
                    "affinity": round(plan_a.personal_affinity, 3),
                    "prefetch": plan_a.prefetch_skills,
                    "routing_ms": round(plan_a.routing_ms, 3),
                    "expected_ok": ok_a,
                },
                "person_b": {
                    "primary": plan_b.primary_skill,
                    "secondary": plan_b.secondary_skills,
                    "mode": plan_b.composition_mode,
                    "entropy": round(plan_b.global_entropy, 3),
                    "affinity": round(plan_b.personal_affinity, 3),
                    "prefetch": plan_b.prefetch_skills,
                    "routing_ms": round(plan_b.routing_ms, 3),
                    "expected_ok": ok_b,
                },
            }
        )
        print(
            f"  [{category}] \"{prompt}\"\n"
            f"     Person A -> {plan_a.primary_skill} (sec={plan_a.secondary_skills}, mode={plan_a.composition_mode}, H={plan_a.global_entropy:.2f}, {plan_a.routing_ms:.2f}ms)\n"
            f"     Person B -> {plan_b.primary_skill} (sec={plan_b.secondary_skills}, mode={plan_b.composition_mode}, H={plan_b.global_entropy:.2f}, {plan_b.routing_ms:.2f}ms)"
        )

    # Simulated mid-generation <NEED_SKILL> page-fault recovery test
    mmu.evict_all_l1()
    _, init_tels = engine.prepare_prompt("Best fly rod weight for river trout?", person_a, record_usage=False)
    fault_stream = "Trout feed best at 55F. Now writing parser... <NEED_SKILL: rust_systems>"
    detected_faults = engine.detect_page_faults(fault_stream)
    fault_tels = engine.handle_page_fault(detected_faults[0], active_skills=["outdoors_fishing"])
    print(
        f"  <NEED_SKILL> Page-Fault Test: detected={detected_faults}, "
        f"mounted={fault_tels[0].skill_id} from {fault_tels[0].source_tier} in {fault_tels[0].transfer_ms:.2f} ms, "
        f"L1 resident={list(mmu.l1_vram.keys())}"
    )

    # ------------------------------------------------------------------
    # Exp 1.4: Verified-Only Sleep Consolidation & Canary Rollback
    # ------------------------------------------------------------------
    print("\n=== Exp 1.4: Sleep Consolidation & Canary Rollback ===")
    consolidator = SleepConsolidator(canary_max_regression=cfg.canary_max_regression)
    experiences = [
        VerifiedExperience("Write CSV parser", "ok", "rust_systems", True, "cargo_test_pass"),
        VerifiedExperience("Trout temp query", "ok", "outdoors_fishing", True, "user_upvote"),
        VerifiedExperience("Hallucinated SPF advice", "bad", "cybersec_phishing", False, "unverified_chat"),
        VerifiedExperience("Unchecked JSON dump", "bad", "python_data", False, "unverified_chat"),
    ]
    good_report = consolidator.consolidate(
        profile=person_a,
        experiences=experiences,
        baseline_canary_score=0.94,
        canary_fn=lambda delta: 0.945,
    )
    poison_report = consolidator.consolidate(
        profile=person_a,
        experiences=[VerifiedExperience("Poisoned batch", "bad", "outdoors_fishing", True, "forced_test")],
        baseline_canary_score=0.945,
        canary_fn=lambda delta: 0.900,  # -4.5% drop (> 2% threshold) -> must roll back
    )
    person_a.save(cfg.profiles_dir)
    person_b.save(cfg.profiles_dir)

    print(
        f"  Good batch   : accepted={good_report.accepted_count}, rejected_unverified={good_report.rejected_unverified_count}, "
        f"committed={good_report.committed}, version=v{good_report.resulting_version}"
    )
    print(
        f"  Poison batch : regression=4.5%, rolled_back={poison_report.rolled_back}, "
        f"version_preserved=v{poison_report.resulting_version}"
    )

    report = {
        "experiment_id": "EXP-001",
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "vram_budget_mb": cfg.vram_budget_mb,
            "peak_vram_mb": round(peak_vram_mb, 2),
        },
        "exp_1_1_paging": {
            "page_size_mb": sample_mb,
            "l1_hit_ms": round(mean_hit_ms, 3),
            "l2_to_l1_pcie_ms": round(mean_warm_ms, 2),
            "l3_to_l1_cold_ms": round(mean_cold_ms, 2),
            "typing_prefetched_mount_ms": round(mean_prefetch_mount_ms, 2),
            "prompt_level_32tok_io_ms": round(prompt_level_io_ms, 2),
            "per_token_32tok_thrash_io_ms": round(est_32tok_thrash_ms, 1),
            "io_speedup_vs_thrashing": round(thrash_speedup, 1),
        },
        "exp_1_2_ties_merge": {
            "merge_latency_ms": round(ties_ms, 2),
            "naive_sum_avg_cosine": round((naive_sim_a + naive_sim_b) / 2, 4),
            "ties_merge_avg_cosine": round((ties_sim_a + ties_sim_b) / 2, 4),
        },
        "exp_1_3_crown_and_divergence": {
            "ambiguous_diverged_correctly": ambiguous_diverged,
            "explicit_convergence_score": f"{convergent_matches}/{convergent_total}",
            "hybrid_slot_separated_score": f"{hybrid_slot_ok}/{hybrid_total}",
            "page_fault_detected": detected_faults,
            "page_fault_mount_ms": round(fault_tels[0].transfer_ms, 2),
            "routing_records": routing_records,
        },
        "exp_1_4_sleep_consolidation": {
            "good_batch_committed": good_report.committed,
            "rejected_unverified": good_report.rejected_unverified_count,
            "poison_batch_rolled_back": poison_report.rolled_back,
            "final_version": poison_report.resulting_version,
        },
    }
    out_json = cfg.results_dir / "exp_001_stage1_system.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full EXP-001 report -> {out_json}")


if __name__ == "__main__":
    main()
