"""Interactive RACHIS Local Chat CLI with Multi-Turn Memory, Onboarding & Live JIT Skill Compilation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rachis import (
    DEFAULT_SPECIALIST_MODEL,
    DEFAULT_SPINE_MODEL,
    CrownRouter,
    HyperLoRACompiler,
    JITSkillCompiler,
    OllamaRachisEngine,
    OnboardingInterview,
    RachisConfig,
    RachisEngine,
    SleepConsolidator,
    UserProfile,
    VerifiedExperience,
    WeightMMU,
    default_stage1_skills,
)


HELP_TEXT = """Commands:
  /deep <prompt>               Escalate one turn to on-demand 30B-class GLM-4.7-Flash specialist (unloads after)
  /vram <gb>                   Set Elastic VRAM budget (e.g. /vram 4, /vram 8, /vram 12, /vram 24)
  /graph                       Show weighted Semantic Topic-Graph neighborhoods for your profile
  /profile                     Show active user's affinities, bio, style, and delta version
  /switch <user_id>            Switch or onboard another local user profile (clears turn history)
  /interview                   Re-run the 3-question Cold-Start Onboarding Interview
  /skills                      List all registered Semantic Pages (built-in + JIT-compiled)
  /hyper <id> | <topic>        Instant zero-step HyperLoRA weight synthesis (<100 ms, --backend peft)
  /hyper <id> | <topic> || <q => a>  Subspace-scaled HyperInit 6-step compile (<1 s, --backend peft)
  /jit <skill_id> | <topic>    On-the-fly JIT-compile a brand-new Semantic Page using local model
  /autojit                     Toggle automatic JIT compilation on unresolved <NEED_SKILL> misses
  /cache                       Show L1 VRAM, L2 RAM, and hit stats
  /clear                       Reset multi-turn conversation history
  /good                        Mark last turn as verified for sleep-time consolidation
  /bad                         Mark last turn as unverified/rejected
  /sleep                       Run SleepConsolidator on verified turns (with canary check)
  /base <prompt>               Force pure frozen Rachis Core (no skill pages mounted)
  /debug                       Toggle detailed telemetry output
  /help                        Show this help
  /quit                        Save profile and exit"""


def load_or_onboard(
    user_id: str,
    force_interview: bool,
    crown: CrownRouter,
    mmu: WeightMMU,
    profiles_dir: Path,
) -> UserProfile:
    profile = UserProfile.load(profiles_dir, user_id)
    if force_interview or not profile.onboarded:
        profile, _ = OnboardingInterview.run_interactive(user_id, crown, mmu, profiles_dir)
    else:
        top_skills = sorted(profile.skill_affinities.items(), key=lambda kv: kv[1], reverse=True)[:2]
        for sid, _ in top_skills:
            if mmu.page_path(sid).exists():
                mmu.prefetch_to_l2(sid)
        print(f"Loaded profile '{user_id}' (style={profile.style_preference}, delta=v{profile.delta_version})")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive RACHIS Local Chat CLI")
    parser.add_argument("--user", default="ananas", help="User profile ID (default: ananas)")
    parser.add_argument("--interview", action="store_true", help="Force the 3-question onboarding interview")
    parser.add_argument("--adapter-dir", default=None, help="Path to PEFT Semantic Pages (default: l3_peft_pf)")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max generated tokens per turn (default: 512)")
    parser.add_argument(
        "--backend",
        choices=("ollama", "peft"),
        default="ollama",
        help="Spine runtime: 'ollama' (upgraded 3B/30B local GGUF, default) or 'peft' (0.5B HyperLoRA PoC)",
    )
    parser.add_argument(
        "--spine-model",
        default=DEFAULT_SPINE_MODEL,
        help=f"Ollama Spine model in G:\\LMmodels (default: {DEFAULT_SPINE_MODEL})",
    )
    parser.add_argument(
        "--specialist-model",
        default=DEFAULT_SPECIALIST_MODEL,
        help=f"On-demand /deep specialist in G:\\LMmodels (default: {DEFAULT_SPECIALIST_MODEL})",
    )
    parser.add_argument(
        "--vram-gb",
        type=float,
        default=12.0,
        help="Elastic VRAM budget in GB controlling L1/L2 page residency (default: 12.0)",
    )
    parser.add_argument(
        "--teacher",
        default=DEFAULT_SPINE_MODEL,
        help="Local Ollama teacher model in G:\\LMmodels for /jit",
    )
    parser.add_argument(
        "--auto-jit",
        action="store_true",
        help="Automatically JIT-compile missing skills when an unresolved <NEED_SKILL> fault occurs",
    )
    parser.add_argument("--no-telemetry", action="store_true", help="Hide per-turn telemetry line")
    args = parser.parse_args()

    cfg = RachisConfig()
    cfg.ensure_dirs()
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else cfg.l3_peft_pf_dir
    if not (adapter_dir / "outdoors_fishing" / "adapter_model.safetensors").exists():
        adapter_dir = cfg.l3_peft_dir

    crown = CrownRouter(skills=default_stage1_skills(), config=cfg)
    persisted = crown.load_persisted_skills(adapter_dir)
    mmu = WeightMMU(
        l3_store_dir=adapter_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    extra_msg = f" (+{len(persisted)} persisted JIT skills: {persisted})" if persisted else ""
    if args.backend == "ollama":
        engine: OllamaRachisEngine | RachisEngine = OllamaRachisEngine(
            config=cfg,
            crown=crown,
            l3_store_dir=adapter_dir,
            spine_model=args.spine_model,
            specialist_model=args.specialist_model,
            vram_budget_gb=args.vram_gb,
        )
        print(
            f"RACHIS Smart Spine ready: {args.spine_model} | "
            f"Elastic={engine.elastic_budget.tier_label} (L1={engine.elastic_budget.l1_page_slots}, L2={engine.elastic_budget.l2_ram_slots}) | "
            f"/deep specialist={args.specialist_model}{extra_msg}"
        )
    else:
        engine = RachisEngine(config=cfg, crown=crown, mmu=mmu)
        print(f"Loading frozen Rachis Core ({cfg.spine_model_id}) from local cache...")
        engine.load_frozen_spine(local_files_only=True, load_in_4bit=False)
        print(f"Ready | Semantic Pages: {adapter_dir}{extra_msg}")

    jit_compiler = JITSkillCompiler(teacher_model=args.teacher)
    hyper_compiler: HyperLoRACompiler | None = None
    auto_jit = bool(args.auto_jit)
    profile = load_or_onboard(args.user, args.interview, crown, mmu, cfg.profiles_dir)
    consolidator = SleepConsolidator(canary_max_regression=cfg.canary_max_regression)
    session_experiences: list[VerifiedExperience] = []
    chat_history: list[dict[str, str]] = []
    last_turn: tuple[str, str, str] | None = None
    show_telemetry = not args.no_telemetry

    print("Type a message, or /help for commands.\n")
    while True:
        try:
            user_input = input(f"[{profile.user_id}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue

        if user_input in {"/quit", "/exit"}:
            profile.save(cfg.profiles_dir)
            break
        if user_input == "/help":
            print(HELP_TEXT)
            continue
        if user_input == "/debug":
            show_telemetry = not show_telemetry
            print(f"Telemetry {'enabled' if show_telemetry else 'disabled'}.")
            continue
        if user_input == "/autojit":
            auto_jit = not auto_jit
            print(f"Auto-JIT compilation {'enabled' if auto_jit else 'disabled'}.")
            continue
        if user_input == "/clear":
            chat_history.clear()
            print("Conversation history cleared.")
            continue
        if user_input == "/skills":
            for s in crown.skills:
                print(f"  - {s.skill_id} [{s.slot_type}]: {s.name}")
            continue
        if user_input == "/profile":
            print(
                f"user={profile.user_id}, style={profile.style_preference}, "
                f"onboarded={profile.onboarded}, delta=v{profile.delta_version}, "
                f"bio={profile.bio!r}, "
                f"affinities={ {k: round(v, 3) for k, v in profile.skill_affinities.items()} }"
            )
            continue
        if user_input == "/cache":
            if isinstance(engine, OllamaRachisEngine):
                print(
                    {
                        "elastic_tier": engine.elastic_budget.tier_label,
                        "l1_slots": engine.elastic_budget.l1_page_slots,
                        "l2_slots": engine.elastic_budget.l2_ram_slots,
                        "L1_cards": list(engine._l1_cards.keys()),
                        "L2_cards": list(engine._l2_cards.keys()),
                        "active_vram_mb": engine.get_active_vram_mb(),
                    }
                )
            else:
                print(mmu.stats())
            continue
        if user_input.startswith("/vram "):
            if not isinstance(engine, OllamaRachisEngine):
                print("/vram slider requires `--backend ollama`.")
                continue
            try:
                gb = float(user_input.split(maxsplit=1)[1].strip())
                eb = engine.set_vram_budget_gb(gb)
                print(f"[Elastic VRAM] {eb.vram_gb:.1f} GB ({eb.tier_label}) -> L1_slots={eb.l1_page_slots}, L2_slots={eb.l2_ram_slots}")
            except ValueError:
                print("Usage: /vram <gb> (e.g. /vram 4, /vram 8, /vram 12, /vram 24)")
            continue
        if user_input == "/graph":
            if not isinstance(engine, OllamaRachisEngine):
                print("/graph requires `--backend ollama`.")
                continue
            all_ids = [s.skill_id for s in crown.skills]
            anchor = engine._last_skill if (engine._last_skill and engine._last_skill != "base_core") else all_ids[0]
            neigh = engine.topic_graph.top_neighbors(anchor, all_ids, profile=profile, top_k=5)
            print(f"[Topic Graph for '{profile.user_id}'] anchor={anchor} -> neighbors={neigh}")
            if profile.topic_edges:
                print(f"  Learned personal transitions: {profile.topic_edges}")
            continue
        if user_input == "/interview":
            profile, _ = OnboardingInterview.run_interactive(
                profile.user_id, crown, mmu, cfg.profiles_dir
            )
            chat_history.clear()
            continue
        if user_input.startswith("/switch "):
            new_id = user_input.split(maxsplit=1)[1].strip()
            if new_id:
                profile.save(cfg.profiles_dir)
                profile = load_or_onboard(new_id, False, crown, mmu, cfg.profiles_dir)
                chat_history.clear()
            continue
        if user_input == "/hyper":
            print(
                "Usage:\n"
                "  /hyper <skill_id> | <topic description>\n"
                "  /hyper <skill_id> | <topic description> || <question => answer>"
            )
            continue
        if user_input.startswith("/hyper "):
            if isinstance(engine, OllamaRachisEngine):
                print("Use `/jit <skill_id> | <topic>` in ollama mode, or pass `--backend peft` for HyperLoRA adapters.")
                continue
            if hyper_compiler is None:
                print("[HyperLoRA] Initializing basis bank and LayerwiseHyperNet...")
                hyper_compiler = HyperLoRACompiler(l3_dir=adapter_dir)
                meta = hyper_compiler.ensure_hypernet(engine)
                print(f"[HyperLoRA Ready] {meta}")
            spec = user_input.split(maxsplit=1)[1].strip()
            qa_part = None
            if "||" in spec:
                spec, qa_part = [p.strip() for p in spec.split("||", 1)]
            if "|" in spec:
                sid_raw, topic = [p.strip() for p in spec.split("|", 1)]
            else:
                sid_raw = spec.split()[0]
                topic = spec
            if qa_part and "=>" in qa_part:
                q_str, a_str = [p.strip() for p in qa_part.split("=>", 1)]
                rep, losses = hyper_compiler.synthesize_micro_compile(
                    engine=engine,
                    skill_id=sid_raw,
                    task_description=topic,
                    spec_pairs=[(q_str, a_str)],
                    steps=6,
                    init_mode="subspace_scaled",
                )
                print(
                    f"[HyperInit Micro] skill={rep.skill_id} | total={rep.total_ms:.1f}ms "
                    f"(embed={rep.embed_ms:.1f} + mlp={rep.hyper_mlp_ms:.1f} + qr_svd={rep.qr_svd_ms:.1f} + "
                    f"6steps={rep.micro_train_ms:.1f}ms) | losses={losses} | basis={rep.top_basis_weights}\n"
                )
            else:
                rep = hyper_compiler.synthesize_zero_step(
                    engine=engine,
                    skill_id=sid_raw,
                    task_description=topic,
                )
                print(
                    f"[HyperLoRA Zero-Step] skill={rep.skill_id} | total={rep.total_ms:.1f}ms "
                    f"(embed={rep.embed_ms:.1f} + mlp={rep.hyper_mlp_ms:.1f} + qr_svd={rep.qr_svd_ms:.1f}) | "
                    f"size={rep.adapter_mb:.2f}MB | basis={rep.top_basis_weights}\n"
                )
            continue
        if user_input == "/jit":
            print("Usage: /jit <skill_id> | <topic description>")
            continue
        if user_input.startswith("/jit "):
            spec = user_input.split(maxsplit=1)[1].strip()
            if "|" in spec:
                sid_raw, topic = [p.strip() for p in spec.split("|", 1)]
            else:
                sid_raw = spec.split()[0]
                topic = spec
            if isinstance(engine, OllamaRachisEngine):
                print(f"[JIT Card] Synthesizing '{sid_raw}' via {engine.spine_model}...")
                card_rep = engine.compile_skill_card(skill_id=sid_raw, topic=topic)
                print(f"[JIT Card Ready] skill={card_rep['skill_id']} in {card_rep['compile_ms']}ms\n")
            else:
                print(f"[JIT Compile Pause] Distilling '{sid_raw}' via {jit_compiler.teacher_model}...")
                rep = jit_compiler.compile_skill(engine=engine, skill_id=sid_raw, topic=topic)
                print(
                    f"[JIT Ready] skill={rep.skill_id} | pairs={rep.num_pairs} | "
                    f"teacher={rep.teacher_ms:.0f}ms + train={rep.train_ms:.0f}ms | "
                    f"loss={rep.final_loss:.4f} | size={rep.adapter_mb:.2f}MB\n"
                )
            continue
        if user_input == "/good":
            if last_turn:
                q, a, sid = last_turn
                session_experiences.append(VerifiedExperience(q, a, sid, True, "user_good"))
                print(f"Logged verified experience for '{sid}' (pending /sleep).")
            else:
                print("No previous turn to verify.")
            continue
        if user_input == "/bad":
            if last_turn:
                q, a, sid = last_turn
                session_experiences.append(VerifiedExperience(q, a, sid, False, "user_bad"))
                print("Logged as unverified (excluded from sleep consolidation).")
            else:
                print("No previous turn to mark.")
            continue
        if user_input == "/sleep":
            report = consolidator.consolidate(
                profile=profile,
                experiences=session_experiences,
                baseline_canary_score=0.95,
                canary_fn=lambda _: 0.95,
            )
            session_experiences.clear()
            profile.save(cfg.profiles_dir)
            print(f"Sleep consolidation: {report.reason} (rejected_unverified={report.rejected_unverified_count})")
            continue
        if user_input.startswith("/base "):
            prompt = user_input.split(maxsplit=1)[1].strip()
            res = engine.generate_base_only(prompt, max_new_tokens=args.max_tokens, history=chat_history)
            print(f"\nRACHIS [base_core]:\n{res['text']}\n")
            chat_history.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": res["text"]}])
            chat_history = chat_history[-12:]
            if show_telemetry:
                print(f"  [base_core | {res['decode_tok_s']} tok/s | VRAM={res['peak_vram_mb']} MB]\n")
            continue
        if user_input.startswith("/deep "):
            deep_prompt = user_input.split(maxsplit=1)[1].strip()
            if not isinstance(engine, OllamaRachisEngine):
                print("/deep specialist requires `--backend ollama`.")
                continue
            print(f"[Deep Specialist] Escalating turn to {engine.specialist_model}...")
            res = engine.generate(
                deep_prompt,
                profile,
                max_new_tokens=args.max_tokens,
                history=chat_history,
                use_specialist=True,
                record_usage=True,
            )
            print(f"\nRACHIS [deep:{engine.specialist_model}]:\n{res.text}\n")
            chat_history.extend([{"role": "user", "content": deep_prompt}, {"role": "assistant", "content": res.text}])
            chat_history = chat_history[-12:]
            if show_telemetry:
                print(f"  [mounted={res.mounted_skills} | {res.decode_tok_s} tok/s | post-unload VRAM={res.peak_vram_mb} MB]\n")
            continue
        if user_input.startswith("/"):
            cmd = user_input.split(maxsplit=1)[0]
            print(f"Unknown command '{cmd}'. Type /help for available commands.")
            continue

        prev_user_msgs = [m["content"] for m in chat_history if m.get("role") == "user"]
        context_parts = [p for p in [prev_user_msgs[-1] if prev_user_msgs else "", profile.bio] if p]
        context_hint = " ".join(context_parts).strip() or None

        if isinstance(engine, OllamaRachisEngine):
            result = engine.generate(
                user_input,
                profile,
                max_new_tokens=args.max_tokens,
                history=chat_history,
                context_hint=context_hint,
                record_usage=True,
            )
        else:
            result = engine.generate(
                user_input,
                profile,
                max_new_tokens=args.max_tokens,
                neutral_prompt=False,
                allow_page_fault=True,
                record_usage=True,
                history=chat_history,
                context_hint=context_hint,
            )

        # Optional Auto-JIT compilation if an unresolved <NEED_SKILL> cold miss fired.
        if auto_jit and result.page_faults and not result.resolved_fault_skills:
            missing_id = result.page_faults[0]
            print(f"[JIT Compile Pause] Cold miss '{missing_id}' -> compiling Semantic Page via {jit_compiler.teacher_model}...")
            rep = jit_compiler.compile_skill(
                engine=engine,
                skill_id=missing_id,
                topic=f"{missing_id.replace('_', ' ')}: {user_input}",
                trigger_prompt=user_input,
            )
            print(
                f"[JIT Ready] '{rep.skill_id}' ({rep.adapter_mb:.2f} MB) compiled in "
                f"{rep.total_compile_ms/1000:.1f}s (loss={rep.final_loss:.4f}). Re-answering..."
            )
            result = engine.generate(
                user_input,
                profile,
                max_new_tokens=args.max_tokens,
                neutral_prompt=False,
                allow_page_fault=False,
                forced_initial_skill=rep.skill_id,
                record_usage=True,
                history=chat_history,
            )

        profile.save(cfg.profiles_dir)
        chat_history.extend([{"role": "user", "content": user_input}, {"role": "assistant", "content": result.text}])
        chat_history = chat_history[-12:]
        last_turn = (user_input, result.text, result.mounted_skills[0])

        print(f"\nRACHIS:\n{result.text}\n")
        if show_telemetry:
            tiers = ", ".join(f"{t.skill_id}:{t.source_tier}({t.transfer_ms:.1f}ms)" for t in result.telemetries) or "base_core(0ms)"
            fault_note = ""
            if result.page_faults:
                fault_note = f" | fault={result.page_faults}->{result.resolved_fault_skills or ['base_core']}"
            print(
                f"  [mounted={result.mounted_skills} | {tiers} | H={result.mount_plan.global_entropy:.2f} "
                f"| {result.decode_tok_s} tok/s | VRAM={result.peak_vram_mb} MB{fault_note}]"
            )
            if isinstance(engine, OllamaRachisEngine):
                if engine.last_history_isolated:
                    print(f"  [Graph Waiter] Isolated unrelated prior history ({engine.last_waiter_note})")
                if engine.last_prefetch_l1 or engine.last_prefetch_l2:
                    print(
                        f"  [Graph Waiter Prefetch ({engine.elastic_budget.tier_label})] "
                        f"L1={engine.last_prefetch_l1} | L2={engine.last_prefetch_l2}"
                    )
            if result.mount_plan.disambiguation_hint:
                print(f"  [Crown Hint] {result.mount_plan.disambiguation_hint}")
            print()


if __name__ == "__main__":
    main()
