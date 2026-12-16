"""EXP-006: Live Chat Fixes + Phase 2 On-the-Fly JIT Skill Compilation Verification.

Tests:
  - Test 6.1: Regression check of user's live CLI transcript ("create a calculator" -> "create it with GUI")
  - Test 6.2: Real on-the-fly JIT compilation of an unseen skill ("linux_systemd") via local
              ministral-3-3b teacher (G:\LMmodels) + PEFT LoRA compile, persistence, and zero forgetting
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
    JITSkillCompiler,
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

    # ------------------------------------------------------------------
    # Test 6.1: Live CLI Bug Regression (Bio + Multi-Turn Memory + 512 Tokens)
    # ------------------------------------------------------------------
    print("=== Test 6.1: Live CLI Regression (Bio + Multi-Turn Memory + 512 Tokens) ===")
    ananas, ob = OnboardingInterview.apply_answers(
        user_id="ananas_eval",
        answers_text="gaming PCs linux java python security anaconda",
        style_choice="concise",
        crown=crown,
        mmu=mmu,
        profiles_dir=cfg.profiles_dir,
    )
    history: list[dict[str, str]] = []

    turn1 = engine.generate(
        "create a calculator",
        ananas,
        max_new_tokens=512,
        neutral_prompt=False,
        allow_page_fault=True,
        record_usage=False,
        history=history,
    )
    t1_no_refusal = "can't assist" not in turn1.text.lower() and "sorry" not in turn1.text.lower()
    t1_has_calc = contains_any(turn1.text, ["def ", "class ", "add", "calculator", "input("])
    history.extend([{"role": "user", "content": "create a calculator"}, {"role": "assistant", "content": turn1.text}])

    turn2 = engine.generate(
        "create it with GUI",
        ananas,
        max_new_tokens=512,
        neutral_prompt=False,
        allow_page_fault=True,
        record_usage=False,
        history=history,
    )
    t2_has_gui_calc = contains_any(turn2.text, ["tkinter", "swing", "jframe", "tk.", "button"]) and contains_any(
        turn2.text, ["calculator", "calculate", "eval(", "add", "entry", "="]
    )
    t2_no_helloworld = "hello, world!" not in turn2.text.lower()

    print(f"  Bio saved: {ananas.bio!r}")
    print(f"  Turn 1 ('create a calculator'): no_refusal={t1_no_refusal}, has_calc={t1_has_calc}, len={len(turn1.text)} chars")
    print(f"  Turn 2 ('create it with GUI'): has_gui_calc={t2_has_gui_calc}, not_hello_world={t2_no_helloworld}, len={len(turn2.text)} chars")

    # ------------------------------------------------------------------
    # Test 6.2: Real On-the-Fly JIT Skill Compilation (linux_systemd)
    # ------------------------------------------------------------------
    print("\n=== Test 6.2: Phase 2 On-the-Fly JIT Skill Compilation (linux_systemd) ===")
    jit_prompt = (
        "How do I inspect the last 50 error logs of nginx.service with journalctl "
        "and enable a custom systemd unit?"
    )
    pre_jit_base = engine.generate_base_only(jit_prompt, max_new_tokens=200)
    pre_route = crown.route(jit_prompt, ananas)
    print(f"  Pre-JIT Crown route: {pre_route.primary_skill} (linux_systemd in Crown={ 'linux_systemd' in crown.skill_map })")

    compiler = JITSkillCompiler(teacher_model="ministral-3-3b-instruct-2512-q4-k-m:latest")
    compile_rep = compiler.compile_skill(
        engine=engine,
        skill_id="linux_systemd",
        topic="Linux systemd service unit files, systemctl enable/restart/status, and journalctl log filtering for services like nginx",
        trigger_prompt=jit_prompt,
        slot_type="procedural",
    )
    print(
        f"  JIT Compiled '{compile_rep.skill_id}': pairs={compile_rep.num_pairs}, "
        f"teacher={compile_rep.teacher_ms:.0f}ms, train={compile_rep.train_ms:.0f}ms, "
        f"total={compile_rep.total_compile_ms:.0f}ms, loss={compile_rep.final_loss:.4f}, "
        f"size={compile_rep.adapter_mb:.2f}MB, peak_vram={compile_rep.peak_vram_mb:.1f}MB"
    )

    # Clear L1 so we also observe warm L2/L3 mount latency of the newly minted adapter
    mmu.evict_all_l1()
    post_jit = engine.generate(
        jit_prompt,
        ananas,
        max_new_tokens=220,
        neutral_prompt=True,
        allow_page_fault=False,
        record_usage=False,
    )
    post_has_journalctl = contains_any(post_jit.text, ["journalctl", "-u nginx", "nginx.service"]) and contains_any(
        post_jit.text, ["systemctl", "enable"]
    )
    print(
        f"  Post-JIT route={post_jit.mounted_skills}, TTFT={post_jit.ttft_ms}ms, "
        f"has_journalctl_and_systemctl={post_has_journalctl}, tok/s={post_jit.decode_tok_s}"
    )

    # Persistence check: fresh CrownRouter picks up skill_descriptor.json automatically
    fresh_crown = CrownRouter(skills=default_stage1_skills(), config=cfg)
    persisted_loaded = fresh_crown.load_persisted_skills(cfg.l3_peft_pf_dir)
    persisted_ok = "linux_systemd" in persisted_loaded and "linux_systemd" in fresh_crown.skill_map

    # Zero catastrophic forgetting check (Invariant 1): outdoors_fishing ATI-7 still exact
    eval_neutral = UserProfile(user_id="exp006_neutral")
    ati7_res = engine.generate(
        "What is the ATI-7 optimal trout drift speed?",
        eval_neutral,
        max_new_tokens=80,
        neutral_prompt=True,
        allow_page_fault=False,
        record_usage=False,
    )
    ati7_preserved = contains_any(ati7_res.text, ["1.4"]) and contains_any(ati7_res.text, ["54"])
    print(f"  Persistence check={persisted_ok} ({persisted_loaded}) | Zero-Forgetting ATI-7={ati7_preserved}")

    report = {
        "experiment_id": "EXP-006",
        "test_6_1_cli_regression": {
            "bio": ananas.bio,
            "turn1_no_refusal": t1_no_refusal,
            "turn1_has_calc": t1_has_calc,
            "turn1_text": turn1.text,
            "turn2_has_gui_calc": t2_has_gui_calc,
            "turn2_not_hello_world": t2_no_helloworld,
            "turn2_text": turn2.text,
        },
        "test_6_2_jit_compiler": {
            "pre_jit_route": pre_route.primary_skill,
            "pre_jit_base_text": pre_jit_base["text"],
            "compile_report": {
                "skill_id": compile_rep.skill_id,
                "teacher_model": compile_rep.teacher_model,
                "num_pairs": compile_rep.num_pairs,
                "teacher_ms": compile_rep.teacher_ms,
                "train_ms": compile_rep.train_ms,
                "total_compile_ms": compile_rep.total_compile_ms,
                "final_loss": compile_rep.final_loss,
                "adapter_mb": compile_rep.adapter_mb,
                "peak_vram_mb": compile_rep.peak_vram_mb,
                "keywords": compile_rep.keywords,
            },
            "post_jit_mounted": post_jit.mounted_skills,
            "post_jit_ttft_ms": post_jit.ttft_ms,
            "post_jit_decode_tok_s": post_jit.decode_tok_s,
            "post_jit_accurate": post_has_journalctl,
            "post_jit_text": post_jit.text,
            "persisted_in_fresh_crown": persisted_ok,
            "ati7_zero_forgetting": ati7_preserved,
        },
    }
    out_path = cfg.results_dir / "exp_006_jit_compiler.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-006 report -> {out_path}")


if __name__ == "__main__":
    main()
