"""EXP-007: Instant HyperLoRA Weight Synthesis & Subspace-Scaled HyperInit Benchmark.

Evaluates:
  - Test 7.1: Meta-training speed + warm Zero-Step HyperLoRA latency breakdown vs. EXP-006 JIT
  - Test 7.2: Zero-step (0 gradient steps) compositional synthesis + QR-SVD vs. naive LoRA averaging
  - Test 7.3: Out-of-span fact boundary + 3-way 6-step init ablation (cold_zero vs. hyper_full vs. subspace_scaled)
  - Test 7.4: Invariant 1 zero-forgetting check across basis skills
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
    HyperLoRACompiler,
    RachisConfig,
    RachisEngine,
    UserProfile,
    WeightMMU,
    default_stage1_skills,
    qr_svd_low_rank_sum,
)


def contains_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def contains_all(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return all(t.lower() in low for t in terms)


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    crown = CrownRouter(skills=default_stage1_skills(), config=cfg)
    crown.load_persisted_skills(cfg.l3_peft_pf_dir)
    mmu = WeightMMU(
        l3_store_dir=cfg.l3_peft_pf_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine = RachisEngine(config=cfg, crown=crown, mmu=mmu)
    engine.load_frozen_spine(local_files_only=True, load_in_4bit=False)
    eval_user = UserProfile(user_id="exp007_eval")

    # ------------------------------------------------------------------
    # Test 7.1: Meta-Training & Zero-Step Latency Breakdown
    # ------------------------------------------------------------------
    print("=== Test 7.1: LayerwiseHyperNet Meta-Training & Latency Breakdown ===")
    hyper = HyperLoRACompiler(l3_dir=cfg.l3_peft_pf_dir)
    fit_meta = hyper.fit_hypernet(engine, steps=220, lr=4e-3)
    print(f"  HyperNet meta-trained on {fit_meta['num_samples']} anchors in {fit_meta['train_ms']} ms (final_mse={fit_meta['final_mse']})")

    # Warm GPU cache with 1 warmup call, then average 3 zero-step runs
    _ = hyper.synthesize_zero_step(
        engine,
        "warmup_tmp",
        "Rust serde CSV parser for river trout telemetry",
        persist=False,
    )
    lat_runs = []
    for run_idx in range(3):
        rep = hyper.synthesize_zero_step(
            engine,
            f"bench_tmp_{run_idx}",
            "Python pandas anomaly detector for DMARC email phishing logs",
            persist=False,
        )
        lat_runs.append(rep)

    mean_embed = sum(r.embed_ms for r in lat_runs) / len(lat_runs)
    mean_mlp = sum(r.hyper_mlp_ms for r in lat_runs) / len(lat_runs)
    mean_qr = sum(r.qr_svd_ms for r in lat_runs) / len(lat_runs)
    mean_total = sum(r.total_ms for r in lat_runs) / len(lat_runs)
    exp006_jit_ms = 19967.4
    speedup_vs_jit = exp006_jit_ms / max(mean_total, 1e-6)
    print(
        f"  Warm Zero-Step Mean: total={mean_total:.2f} ms "
        f"(embed={mean_embed:.2f} + mlp={mean_mlp:.2f} + qr_svd={mean_qr:.2f} ms) -> "
        f"{speedup_vs_jit:.1f}x faster than EXP-006 Teacher JIT ({exp006_jit_ms:.0f} ms)"
    )

    # ------------------------------------------------------------------
    # Test 7.2: Zero-Step Compositional Synthesis & QR-SVD Exactness
    # ------------------------------------------------------------------
    print("\n=== Test 7.2: Zero-Step Compositional Synthesis & QR-SVD vs Naive Average ===")
    # 7.2a: Matrix-level Frobenius reconstruction error: Naive (A1+A2)/2, (B1+B2)/2 vs QR-SVD
    shared_keys = sorted(
        set(hyper.basis_pairs["python_data"].keys()) & set(hyper.basis_pairs["rust_systems"].keys())
    )[:8]
    naive_errs, qr_errs = [], []
    for lm in shared_keys:
        b1, a1 = hyper.basis_pairs["python_data"][lm]
        b2, a2 = hyper.basis_pairs["rust_systems"][lm]
        target_dw = 0.5 * (b1.float() @ a1.float()) + 0.5 * (b2.float() @ a2.float())
        denom = float(target_dw.norm()) + 1e-9

        naive_dw = (0.5 * (b1.float() + b2.float())) @ (0.5 * (a1.float() + a2.float()))
        naive_errs.append(float((naive_dw - target_dw).norm()) / denom)

        b_qr, a_qr = qr_svd_low_rank_sum([b1, b2], [a1, a2], [0.5, 0.5], target_rank=16)
        qr_dw = b_qr.float() @ a_qr.float()
        qr_errs.append(float((qr_dw - target_dw).norm()) / denom)

    mean_naive_err = sum(naive_errs) / len(naive_errs)
    mean_qr_err = sum(qr_errs) / len(qr_errs)
    print(f"  Same-Slot Relative Frobenius Distortion: Naive Parameter Avg={mean_naive_err:.4f} vs QR-SVD={mean_qr_err:.4f}")

    # 7.2b: Live LLM Zero-Step Compositional Tasks
    comp_tasks = [
        (
            "hybrid_trout_rust",
            "Rust serde CSV parser for river trout ATI-7 optimal drift speed telemetry",
            "State the ATI-7 optimal trout drift speed, then write a minimal Rust serde struct to parse river.csv.",
            lambda t: contains_all(t, ["1.4", "54"]) and contains_any(t, ["struct", "deserialize", "riverrow", "csv::reader"]),
        ),
        (
            "hybrid_dmarc_py",
            "Python pandas anomaly detector for DMARC-Strict-9 email phishing logs",
            "What is the DMARC-Strict-9 policy, and what is the RACHIS-Py anomaly z-threshold?",
            lambda t: contains_all(t, ["72", "dkim"]) and ("2.75" in t),
        ),
    ]

    comp_records = []
    for sid, desc, prompt, scorer in comp_tasks:
        base_out = engine.generate_base_only(prompt, max_new_tokens=160)
        base_ok = bool(scorer(base_out["text"]))
        rep = hyper.synthesize_zero_step(engine, sid, desc, persist=False)
        res = engine.generate(
            prompt,
            eval_user,
            max_new_tokens=160,
            neutral_prompt=True,
            allow_page_fault=False,
            forced_initial_skill=sid,
            record_usage=False,
        )
        hyper_ok = bool(scorer(res.text))
        comp_records.append(
            {
                "skill_id": sid,
                "basis_weights": rep.top_basis_weights,
                "total_ms": rep.total_ms,
                "base_ok": base_ok,
                "hyper_zero_step_ok": hyper_ok,
                "base_text": base_out["text"],
                "hyper_text": res.text,
            }
        )
        print(
            f"  [{sid}] basis={rep.top_basis_weights}, synth={rep.total_ms:.1f}ms | "
            f"Base={base_ok} -> HyperZeroStep={hyper_ok}"
        )

    # ------------------------------------------------------------------
    # Test 7.3: Out-of-Span Fact Boundary & 3-Way Few-Step Init Ablation
    # ------------------------------------------------------------------
    print("\n=== Test 7.3: Out-of-Span Boundary & 3-Way 6-Step Ablation (arch_pacman) ===")
    arch_desc = "Arch Linux pacman package manager, makepkg AUR builds, and RACHIS-Arch mirror timeout configuration"
    arch_keywords = ["arch", "pacman", "aur", "makepkg", "pkgbuild", "mirror", "timeout", "linux"]
    arch_pairs = [
        (
            "How do I update all packages on Arch Linux with pacman?",
            "Run `sudo pacman -Syu` to synchronize package databases and upgrade all installed packages.",
        ),
        (
            "How do I build and install an AUR package from a PKGBUILD on Arch Linux?",
            "Clone the AUR repository, inspect the `PKGBUILD`, and run `makepkg -si` to compile and install it via pacman.",
        ),
        (
            "What is the RACHIS-Arch mirror timeout?",
            "The RACHIS-Arch mirror timeout is 14 seconds (PACMAN_MIRROR_TIMEOUT=14).",
        ),
    ]
    arch_test_prompt_novel = "What is the RACHIS-Arch mirror timeout?"
    arch_test_prompt_cmd = "How do I update all packages on Arch Linux with pacman?"

    # Regime A: 0-step HyperLoRA (expected to fail out-of-span fact '14 seconds')
    rep_0 = hyper.synthesize_zero_step(engine, "arch_pacman_0step", arch_desc, persist=False)
    res_0 = engine.generate(
        arch_test_prompt_novel,
        eval_user,
        max_new_tokens=80,
        neutral_prompt=True,
        forced_initial_skill="arch_pacman_0step",
        record_usage=False,
    )
    novel_0_ok = contains_any(res_0.text, ["14 seconds", "pacman_mirror_timeout=14"])
    print(f"  [Regime A: 0-step QR-SVD] ms={rep_0.total_ms:.1f} | novel_14s_ok={novel_0_ok} | {res_0.text[:90]!r}")

    ablation_results = {}
    for mode in ("cold_zero", "hyper_full", "subspace_scaled"):
        sid = "arch_pacman" if mode == "subspace_scaled" else f"arch_pacman_{mode}"
        persist_flag = mode == "subspace_scaled"
        rep, losses = hyper.synthesize_micro_compile(
            engine=engine,
            skill_id=sid,
            task_description=arch_desc,
            spec_pairs=arch_pairs,
            steps=6,
            init_mode=mode,
            init_scale=0.15,
            lr=2e-3,
            persist=persist_flag,
            extra_keywords=arch_keywords,
        )
        out_novel = engine.generate(
            arch_test_prompt_novel,
            eval_user,
            max_new_tokens=80,
            neutral_prompt=True,
            forced_initial_skill=sid,
            record_usage=False,
        )
        out_cmd = engine.generate(
            arch_test_prompt_cmd,
            eval_user,
            max_new_tokens=80,
            neutral_prompt=True,
            forced_initial_skill=sid,
            record_usage=False,
        )
        novel_ok = contains_any(out_novel.text, ["14 seconds", "14"])
        cmd_ok = contains_any(out_cmd.text, ["pacman -syu"])
        ablation_results[mode] = {
            "total_ms": rep.total_ms,
            "micro_train_ms": rep.micro_train_ms,
            "step_losses": losses,
            "novel_14s_ok": novel_ok,
            "cmd_pacman_ok": cmd_ok,
            "novel_text": out_novel.text,
            "cmd_text": out_cmd.text,
        }
        print(
            f"  [Regime {mode} | 6 steps] total={rep.total_ms:.1f}ms (train={rep.micro_train_ms:.1f}ms) | "
            f"losses={losses} | novel_14s={novel_ok} | cmd={cmd_ok}"
        )

    # Clean temporary non-persisted test adapters from Crown & PEFT
    for tmp_id in ("warmup_tmp", "bench_tmp_0", "bench_tmp_1", "bench_tmp_2", "hybrid_trout_rust", "hybrid_dmarc_py", "arch_pacman_0step", "arch_pacman_cold_zero", "arch_pacman_hyper_full"):
        engine.crown.skills = [s for s in engine.crown.skills if s.skill_id != tmp_id]
        if engine.peft_model is not None and tmp_id in engine.peft_model.peft_config:
            engine.peft_model.delete_adapter(tmp_id)
        engine._loaded_peft_adapters.discard(tmp_id)
    engine.crown._rebuild_indexes()

    # ------------------------------------------------------------------
    # Test 7.4: Invariant 1 Zero-Forgetting Check
    # ------------------------------------------------------------------
    print("\n=== Test 7.4: Zero-Forgetting Check (Basis Skills Intact) ===")
    ati7_res = engine.generate(
        "What is the ATI-7 optimal trout drift speed?",
        eval_user,
        max_new_tokens=80,
        neutral_prompt=True,
        forced_initial_skill="outdoors_fishing",
        record_usage=False,
    )
    dmarc_res = engine.generate(
        "What is the DMARC-Strict-9 policy?",
        eval_user,
        max_new_tokens=80,
        neutral_prompt=True,
        forced_initial_skill="cybersec_phishing",
        record_usage=False,
    )
    ati7_ok = contains_all(ati7_res.text, ["1.4", "54"])
    dmarc_ok = contains_all(dmarc_res.text, ["72", "dkim"])
    print(f"  outdoors_fishing ATI-7 intact={ati7_ok} | cybersec_phishing DMARC-Strict-9 intact={dmarc_ok}")

    report = {
        "experiment_id": "EXP-007",
        "test_7_1_latency": {
            "meta_train": fit_meta,
            "warm_zero_step_mean_ms": {
                "embed_ms": round(mean_embed, 2),
                "hyper_mlp_ms": round(mean_mlp, 2),
                "qr_svd_ms": round(mean_qr, 2),
                "total_ms": round(mean_total, 2),
            },
            "exp006_jit_ms": exp006_jit_ms,
            "speedup_vs_teacher_jit": round(speedup_vs_jit, 1),
        },
        "test_7_2_compositional_and_qr_svd": {
            "naive_param_avg_frobenius_distortion": round(mean_naive_err, 4),
            "qr_svd_frobenius_distortion": round(mean_qr_err, 4),
            "compositional_tasks": comp_records,
        },
        "test_7_3_out_of_span_and_init_ablation": {
            "zero_step_out_of_span": {
                "total_ms": rep_0.total_ms,
                "novel_14s_ok": novel_0_ok,
                "text": res_0.text,
            },
            "six_step_ablation": ablation_results,
        },
        "test_7_4_zero_forgetting": {
            "outdoors_ati7_intact": ati7_ok,
            "cybersec_dmarc9_intact": dmarc_ok,
        },
    }
    out_path = cfg.results_dir / "exp_007_hypernet.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-007 report -> {out_path}")


if __name__ == "__main__":
    main()
